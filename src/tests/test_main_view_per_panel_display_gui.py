"""Per-panel display bands and contrast stretch in the main view (#517).

The main view holds a 1x2 grid with the same dataset in both panels.  A band
chooser or stretch builder change made with "Apply to every pane showing this
dataset" unticked changes only the panel it was opened from; ticked, it changes
the dataset's shared display (the Context pane, the Zoom pane and every
main-view panel without its own setting).
"""

from unittest.mock import patch

import numpy as np
import pytest

import tests.context  # noqa: F401 -- adds src/ to sys.path

import wiser.gui.rasterview as rvmod
import wiser.gui.render_progress as rpmod
from PySide6.QtWidgets import QDialog
from test_utils.test_model import WiserTestModel
from wiser.gui import rasterpane as rasterpane_module
from wiser.gui.band_chooser import BandChooserDialog

LEFT = (0, 0)
RIGHT = (0, 1)

NEW_BANDS = (10, 5, 2)
OTHER_BANDS = (7, 8, 9)
THIRD_BANDS = (1, 2, 3)


@pytest.fixture
def model(monkeypatch):
    # Strips of 4 rows on the 40-pixel-wide cube, so a render has many steps.
    monkeypatch.setattr(rvmod, "RENDER_STRIP_BYTES", 4 * 40 * 4)
    # The render-progress dialog never shows on its own.
    monkeypatch.setattr(rpmod, "MINIMUM_DURATION_MS", 10**9)
    m = WiserTestModel()
    cube = np.random.default_rng(5).random((12, 30, 40), dtype=np.float32) * 100.0
    m.ds = m.load_dataset(cube)
    m.set_main_view_layout((1, 2))
    m.set_main_view_rv(LEFT, m.ds.get_id())
    m.set_main_view_rv(RIGHT, m.ds.get_id())
    m.run()
    m.original = tuple(m.get_main_view_rv(LEFT).get_display_bands())
    assert m.original not in (NEW_BANDS, OTHER_BANDS, THIRD_BANDS)
    yield m
    m.close_app()


def _panes(m):
    return {
        "left": m.get_main_view_rv(LEFT),
        "right": m.get_main_view_rv(RIGHT),
        "context": m.get_context_pane_rasterview(),
        "zoom": m.get_zoom_pane_rasterview(),
    }


def _bands(m):
    return {name: tuple(rv.get_display_bands()) for name, rv in _panes(m).items()}


def _choose_bands(m, pos, bands, apply_everywhere, colormap=None):
    """
    Open the band chooser for main-view panel ``pos``, pick ``bands`` (and, for
    one band, ``colormap``) with the scope checkbox set to ``apply_everywhere``,
    and accept.  Returns the checkbox's ``(enabled, checked)`` state on opening.
    """
    opened = []

    class ScriptedDialog(BandChooserDialog):
        def exec_(self):
            chk = self._ui.chk_apply_globally
            opened.append((chk.isEnabled(), chk.isChecked()))
            if len(bands) == 3:
                self._ui.rbtn_rgb.setChecked(True)
                self._set_rgb_bands(bands)
            else:
                self._ui.rbtn_grayscale.setChecked(True)
                self._set_grayscale_bands(bands)
                self._ui.chk_use_colormap.setChecked(colormap is not None)
                if colormap is not None:
                    self._ui.cbox_colormap_name.setCurrentText(colormap)
            chk.setChecked(apply_everywhere)
            return QDialog.Accepted

    with patch.object(rasterpane_module, "BandChooserDialog", ScriptedDialog):
        m.main_view._on_band_chooser(rasterview_pos=pos)
    m.run()
    assert len(opened) == 1
    return opened[0]


# --- (a) display bands --------------------------------------------------------


def test_unticked_band_change_changes_only_that_panel(model):
    _choose_bands(model, RIGHT, NEW_BANDS, apply_everywhere=False)

    o = model.original
    assert _bands(model) == {"left": o, "right": NEW_BANDS, "context": o, "zoom": o}
    assert tuple(model.main_view.get_display_bands()[model.ds.get_id()]) == o


def test_ticked_band_change_changes_the_shared_display(model):
    _choose_bands(model, RIGHT, NEW_BANDS, apply_everywhere=True)

    assert set(_bands(model).values()) == {NEW_BANDS}


def test_band_chooser_opens_with_the_panels_scope(model):
    assert _choose_bands(model, RIGHT, NEW_BANDS, apply_everywhere=False) == (True, True)
    assert _choose_bands(model, RIGHT, OTHER_BANDS, apply_everywhere=False) == (True, False)
    assert _choose_bands(model, LEFT, OTHER_BANDS, apply_everywhere=True) == (True, True)


def test_band_chooser_opens_with_the_panels_scope_in_1x1(model):
    model.set_main_view_layout((1, 1))
    model.run()
    assert _choose_bands(model, LEFT, NEW_BANDS, apply_everywhere=False) == (True, True)
    assert _choose_bands(model, LEFT, OTHER_BANDS, apply_everywhere=False) == (True, False)

    o = model.original
    assert tuple(model.get_main_view_rv(LEFT).get_display_bands()) == OTHER_BANDS
    assert tuple(model.get_context_pane_rasterview().get_display_bands()) == o
    assert tuple(model.get_zoom_pane_rasterview().get_display_bands()) == o


def test_shared_change_leaves_a_panel_with_its_own_bands(model):
    _choose_bands(model, RIGHT, NEW_BANDS, apply_everywhere=False)
    _choose_bands(model, LEFT, OTHER_BANDS, apply_everywhere=True)

    b = OTHER_BANDS
    assert _bands(model) == {"left": b, "right": NEW_BANDS, "context": b, "zoom": b}


def test_ticked_change_from_a_panel_with_its_own_bands_rejoins_it(model):
    _choose_bands(model, RIGHT, NEW_BANDS, apply_everywhere=False)
    _choose_bands(model, RIGHT, OTHER_BANDS, apply_everywhere=True)
    assert set(_bands(model).values()) == {OTHER_BANDS}

    # Joined again, so a shared change from the other panel reaches it.
    _choose_bands(model, LEFT, THIRD_BANDS, apply_everywhere=True)
    assert set(_bands(model).values()) == {THIRD_BANDS}


def test_unticked_colormap_changes_only_that_panel(model):
    _choose_bands(model, RIGHT, (4,), apply_everywhere=False, colormap="viridis")

    panes = _panes(model)
    assert tuple(panes["right"].get_display_bands()) == (4,)
    assert panes["right"].get_colormap() == "viridis"
    for name in ("left", "context", "zoom"):
        assert tuple(panes[name].get_display_bands()) == model.original, name
        assert panes[name].get_colormap() is None, name


def test_layout_change_drops_the_removed_panels_bands(model):
    _choose_bands(model, RIGHT, NEW_BANDS, apply_everywhere=False)
    model.set_main_view_layout((1, 1))
    model.set_main_view_layout((1, 2))
    model.set_main_view_rv(RIGHT, model.ds.get_id())
    model.run()

    assert tuple(model.get_main_view_rv(RIGHT).get_display_bands()) == model.original


def test_closing_the_dataset_drops_the_panels_bands(model):
    _choose_bands(model, RIGHT, NEW_BANDS, apply_everywhere=False)
    model.close_dataset(model.ds.get_id())
    model.run()

    assert model.main_view._panel_display_overrides == {}
