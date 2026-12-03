"""Per-panel display bands and contrast stretch in the main view (#517).

The main view holds a 1x2 grid with the same dataset in both panels.  A band
chooser or stretch builder change made with "Apply to every pane showing this
dataset" unticked changes only the panel it was opened from; ticked, it changes
the dataset's shared display (the Context pane, the Zoom pane and every
main-view panel without its own setting).
"""

import json
import shutil
import zipfile
from pathlib import Path
from unittest import mock
from unittest.mock import patch

import numpy as np
import pytest

import tests.context  # noqa: F401 -- adds src/ to sys.path

import wiser.gui.rasterview as rvmod
import wiser.gui.render_progress as rpmod
import wiser.gui.stretch_builder as sbmod
import wiser.raster.utils as rutils
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QMessageBox
from test_utils.test_model import WiserTestModel
from wiser.gui import rasterpane as rasterpane_module
from wiser.gui.band_chooser import BandChooserDialog
from wiser.gui.render_progress import RenderProgress
from wiser.project.persisters.stretches import stretch_to_pyrep
from wiser.project.save_plan import resolver_for_excluded
from wiser.raster.stretch import StretchLinear, StretchType

_DATASETS = Path(__file__).resolve().parent / ".." / "test_utils" / "test_datasets"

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


def _choose_bands(m, pos, bands, apply_everywhere, colormap=None, result=QDialog.Accepted):
    """
    Open the band chooser for main-view panel ``pos``, pick ``bands`` (and, for
    one band, ``colormap``) with the scope checkbox set to ``apply_everywhere``,
    and close it with ``result``.  Returns the checkbox's ``(enabled, checked)``
    state on opening.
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
            return result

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


@pytest.mark.parametrize("apply_everywhere", [True, False])
def test_rejected_band_chooser_changes_nothing(model, apply_everywhere):
    _choose_bands(model, LEFT, NEW_BANDS, apply_everywhere=False)
    before = (_bands(model), dict(model.main_view._panel_display_overrides))

    _choose_bands(model, RIGHT, OTHER_BANDS, apply_everywhere=apply_everywhere, result=QDialog.Rejected)

    assert (_bands(model), model.main_view._panel_display_overrides) == before


def test_layout_change_drops_the_removed_panels_bands(model):
    _choose_bands(model, RIGHT, NEW_BANDS, apply_everywhere=False)
    model.set_main_view_layout((1, 1))
    model.set_main_view_layout((1, 2))
    model.set_main_view_rv(RIGHT, model.ds.get_id())
    model.run()

    assert tuple(model.get_main_view_rv(RIGHT).get_display_bands()) == model.original


def test_closing_the_dataset_drops_the_panels_bands_and_stretches(model):
    _choose_bands(model, RIGHT, NEW_BANDS, apply_everywhere=False)
    builder, _ = _stretch_from(model, RIGHT, "button_linear_2_5", apply_everywhere=False)
    builder.accept()
    assert model.main_view._panel_display_overrides and model.main_view._panel_stretch_overrides

    model.close_dataset(model.ds.get_id())
    model.run()

    assert model.main_view._panel_display_overrides == {}
    assert model.main_view._panel_stretch_overrides == {}


# --- (b) stretch builder --------------------------------------------------------


def _show_builder(m, pos, stretches=None, apply_globally=True):
    builder = m.main_view.get_stretch_builder()
    rv = m.get_main_view_rv(pos)
    if stretches is None:
        stretches = rv.get_stretches()
    builder.show(m.ds, rv.get_display_bands(), stretches, apply_globally=apply_globally)
    return builder


def test_builder_scope_option_follows_show(model):
    builder = _show_builder(model, RIGHT)
    chk = builder._cb_apply_globally
    assert chk.isChecked()
    assert "every pane" in chk.text().replace("&", "")
    assert "own stretch keep it" in chk.toolTip()

    _show_builder(model, RIGHT, apply_globally=False)
    assert not chk.isChecked()


def test_builder_emits_its_scope(model):
    builder = model.get_stretch_builder(RIGHT)
    emitted = []
    builder.stretch_changed.connect(lambda *args: emitted.append(args))

    builder._cb_apply_globally.setChecked(False)
    builder._stretch_config._ui.button_linear_2_5.click()
    assert emitted and emitted[-1][3] is False

    builder._cb_apply_globally.setChecked(True)
    builder._stretch_config._ui.button_linear_5_0.click()
    assert emitted[-1][3] is True


def test_builder_reject_emits_nothing(model):
    panel = [StretchLinear(0.1, 0.9) for _ in model.original]
    builder = _show_builder(model, RIGHT, stretches=panel, apply_globally=False)
    emitted = []
    builder.stretch_changed.connect(lambda *args: emitted.append(args))
    builder.rejected.disconnect(model.main_view._on_builder_rejected)

    builder.reject()

    assert emitted == []


def test_builder_reload_stretches_emits_nothing(model):
    builder = _show_builder(model, RIGHT)
    emitted = []
    builder.stretch_changed.connect(lambda *args: emitted.append(args))

    builder.reload_stretches([StretchLinear(0.2, 0.7) for _ in range(3)])

    assert emitted == []
    assert builder._stretch_config.get_stretch_type() == StretchType.LINEAR_STRETCH
    for built in builder.get_stretches():
        # The sliders hold the bounds to their 0.005 step.
        assert np.isclose(built.lower(), 0.2, atol=0.01) and np.isclose(built.upper(), 0.7, atol=0.01)


def _stretch_from(m, pos, click, apply_everywhere=None):
    """
    Open the stretch builder from main-view panel ``pos`` the way the panel's
    toolbar does, set the scope checkbox (left as opened when ``None``), and
    click the ``click`` control of the stretch configuration.  Returns the
    builder and the checkbox state on opening.  The builder stays open:
    ``WiserTestModel.run`` would close (and so accept) it.
    """
    builder = m.get_stretch_builder(pos)
    opened = builder._cb_apply_globally.isChecked()
    if apply_everywhere is not None:
        builder._cb_apply_globally.setChecked(apply_everywhere)
    getattr(builder._stretch_config._ui, click).click()
    return builder, opened


def _stretches(m):
    return {name: list(rv.get_stretches()) for name, rv in _panes(m).items()}


def _shared(m, pos=LEFT):
    bands = m.get_main_view_rv(pos).get_display_bands()
    return m.app_state.get_stretches(m.ds.get_id(), bands)


def test_unticked_stretch_changes_only_that_panel(model):
    _stretch_from(model, RIGHT, "button_linear_2_5", apply_everywhere=False)

    stretches = _stretches(model)
    assert all(isinstance(s, StretchLinear) for s in stretches["right"])
    for name in ("left", "context", "zoom"):
        assert stretches[name] == [None, None, None], name
    assert model.app_state.get_all_stretches() == {}


def test_ticked_stretch_changes_the_shared_display(model):
    _stretch_from(model, RIGHT, "button_linear_2_5", apply_everywhere=True)

    shared = _shared(model)
    assert all(isinstance(s, StretchLinear) for s in shared)
    for name, stretches in _stretches(model).items():
        assert all(a is b for a, b in zip(stretches, shared)), name


def test_stretch_builder_opens_with_the_panels_scope(model):
    assert _stretch_from(model, RIGHT, "button_linear_2_5", apply_everywhere=False)[1] is True
    assert _stretch_from(model, RIGHT, "button_linear_5_0")[1] is False
    assert _stretch_from(model, LEFT, "button_linear_5_0")[1] is True


def test_stretch_builder_opens_with_the_panels_scope_in_1x1(model):
    model.set_main_view_layout((1, 1))
    model.run()
    assert _stretch_from(model, LEFT, "button_linear_2_5", apply_everywhere=False)[1] is True
    assert _stretch_from(model, LEFT, "button_linear_5_0")[1] is False

    assert model.app_state.get_all_stretches() == {}
    assert model.get_context_pane_rasterview().get_stretches() == [None, None, None]


def test_shared_stretch_leaves_a_panel_with_its_own_stretch(model):
    _stretch_from(model, RIGHT, "button_linear_2_5", apply_everywhere=False)
    own = list(model.get_main_view_rv(RIGHT).get_stretches())
    _stretch_from(model, LEFT, "rb_stretch_equalize", apply_everywhere=True)

    stretches = _stretches(model)
    assert all(a is b for a, b in zip(stretches["right"], own))
    shared = _shared(model)
    for name in ("left", "context", "zoom"):
        assert all(a is b for a, b in zip(stretches[name], shared)), name


def test_ticked_stretch_from_a_panel_with_its_own_rejoins_it(model):
    _stretch_from(model, RIGHT, "button_linear_2_5", apply_everywhere=False)
    _stretch_from(model, RIGHT, "rb_stretch_equalize", apply_everywhere=True)

    shared = _shared(model)
    for name, stretches in _stretches(model).items():
        assert all(a is b for a, b in zip(stretches, shared)), name
    assert _stretch_from(model, RIGHT, "button_linear_5_0")[1] is True


def _display_state(m):
    return {
        "panes": {
            name: (list(rv.get_stretches()), rv.get_image_data().copy()) for name, rv in _panes(m).items()
        },
        "shared": dict(m.app_state.get_all_stretches()),
        "own": dict(m.main_view._panel_stretch_overrides),
    }


def _assert_same_display(m, before):
    after = _display_state(m)
    assert after["shared"].keys() == before["shared"].keys()
    assert all(after["shared"][k] is v for k, v in before["shared"].items())
    assert after["own"].keys() == before["own"].keys()
    assert all(after["own"][k] is v for k, v in before["own"].items())
    for name, (stretches, image) in before["panes"].items():
        a_stretches, a_image = after["panes"][name]
        assert all(a is b for a, b in zip(a_stretches, stretches)), name
        assert np.array_equal(a_image, image), name


def _count_renders(monkeypatch, m):
    """Count each pane's renders from here on; returns ``{pane name: count}``."""
    renders = dict.fromkeys(_panes(m), 0)
    for name, rv in _panes(m).items():
        render = rv.update_display_image

        def counted(*args, _name=name, _render=render, **kwargs):
            renders[_name] += 1
            return _render(*args, **kwargs)

        monkeypatch.setattr(rv, "update_display_image", counted)
    return renders


@pytest.mark.parametrize("via", ["cancel", "escape"])
@pytest.mark.parametrize("own_at_open", [False, True])
@pytest.mark.parametrize("apply_everywhere", [True, False])
def test_builder_cancel_restores_every_pane(model, monkeypatch, via, own_at_open, apply_everywhere):
    # A shared stretch, and optionally the right panel's own, before the session.
    builder, _ = _stretch_from(model, LEFT, "button_linear_5_0", apply_everywhere=True)
    builder.accept()
    if own_at_open:
        builder, _ = _stretch_from(model, RIGHT, "button_linear_2_5", apply_everywhere=False)
        builder.accept()
    model.run()
    before = _display_state(model)

    builder, opened = _stretch_from(model, RIGHT, "rb_stretch_equalize", apply_everywhere=apply_everywhere)
    assert opened is (not own_at_open)
    builder._stretch_config._ui.rb_cond_sqrt.click()
    assert _display_state(model)["panes"]["right"][0] != before["panes"]["right"][0]
    assert builder.isVisible()
    renders = _count_renders(monkeypatch, model)

    if via == "cancel":
        builder.findChild(QDialogButtonBox).button(QDialogButtonBox.Cancel).click()
    else:
        QTest.keyClick(builder, Qt.Key_Escape)

    assert not builder.isVisible() and builder.result() == QDialog.Rejected
    # Each pane the session changed is rendered once, the others not at all.
    assert renders == {name: int(apply_everywhere or name == "right") for name in renders}
    model.run()
    _assert_same_display(model, before)


def _cancel_at_step(monkeypatch, n):
    """Cancel each render progress at its ``n``-th step; returns the progresses seen."""
    seen = []
    original = RenderProgress.step

    def step(self):
        if not seen or seen[-1][0] is not self:
            seen.append([self, 0])
        seen[-1][1] += 1
        if seen[-1][1] == n:
            self._dialog.cancel()
        original(self)

    monkeypatch.setattr(RenderProgress, "step", step)
    return seen


@pytest.mark.parametrize("apply_everywhere", [False, True])
def test_render_cancel_keeps_the_panels_own_stretch(model, monkeypatch, apply_everywhere):
    builder, _ = _stretch_from(model, RIGHT, "button_linear_2_5", apply_everywhere=False)
    before = _display_state(model)
    right = model.get_main_view_rv(RIGHT)
    pixmap = right.get_unscaled_pixmap()
    own = list(right.get_stretches())

    emitted = []
    builder.stretch_changed.connect(lambda *args: emitted.append(args))
    seen = _cancel_at_step(monkeypatch, 3)
    builder._cb_apply_globally.setChecked(apply_everywhere)
    builder._stretch_config._ui.rb_stretch_equalize.click()

    assert len(seen) == 1 and seen[0][0].was_cancelled()
    # Only the equalize request itself; the reload after the cancel emits nothing.
    assert len(emitted) == 1
    assert right.get_unscaled_pixmap() is pixmap
    _assert_same_display(model, before)
    # The builder shows the panel's stretch again.
    assert builder._stretch_config.get_stretch_type() == StretchType.LINEAR_STRETCH
    for built, expected in zip(builder.get_stretches(), own):
        assert np.isclose(built.lower(), expected.lower(), atol=1e-6)
        assert np.isclose(built.upper(), expected.upper(), atol=1e-6)


def test_cancelled_shared_change_reloads_the_builder_from_its_panel(model, monkeypatch):
    # A shared linear stretch, and the right panel's own equalize stretch.
    builder, _ = _stretch_from(model, LEFT, "button_linear_5_0", apply_everywhere=True)
    builder, _ = _stretch_from(model, RIGHT, "rb_stretch_equalize", apply_everywhere=False)
    own = list(model.get_main_view_rv(RIGHT).get_stretches())
    before = _display_state(model)
    emitted = []
    builder.stretch_changed.connect(lambda *args: emitted.append(args))

    # A shared change from outside the builder (as a project load makes), cancelled.
    seen = _cancel_at_step(monkeypatch, 1)
    bands = tuple(model.get_main_view_rv(RIGHT).get_display_bands())
    assert builder.isVisible()
    model.app_state.set_stretches(model.ds.get_id(), bands, [StretchLinear(0.3, 0.6) for _ in bands])

    assert seen and seen[0][0].was_cancelled()
    _assert_same_display(model, before)
    assert emitted == []
    # The builder still shows the right panel's own stretch.
    assert builder._stretch_config.get_stretch_type() == StretchType.EQUALIZE_STRETCH
    for built, expected in zip(builder.get_stretches(), own):
        assert built == expected


def test_layout_change_drops_the_removed_panels_stretch(model):
    builder, _ = _stretch_from(model, RIGHT, "button_linear_2_5", apply_everywhere=False)
    assert builder.isVisible()
    model.set_main_view_layout((1, 1))

    assert not builder.isVisible() and builder.result() == QDialog.Accepted
    assert model.main_view._panel_stretch_overrides == {}


def test_layout_change_keeps_the_builder_open_on_a_surviving_panel(model):
    builder, _ = _stretch_from(model, RIGHT, "button_linear_2_5", apply_everywhere=False)
    builder.accept()
    builder, _ = _stretch_from(model, LEFT, "rb_stretch_equalize", apply_everywhere=False)
    left_own = {k: v for k, v in model.main_view._panel_stretch_overrides.items() if k[0] == LEFT}
    assert left_own and len(model.main_view._panel_stretch_overrides) == 2 * len(left_own)

    model.set_main_view_layout((1, 1))

    assert builder.isVisible()
    assert model.main_view._panel_stretch_overrides == left_own
    assert list(model.get_main_view_rv(LEFT).get_stretches()) == list(left_own.values())


@pytest.mark.parametrize("numba", [False, True])
@pytest.mark.parametrize("apply_everywhere", [True, False])
def test_band_change_keeping_an_equalized_band(model, monkeypatch, numba, apply_everywhere):
    """
    NEW_BANDS keeps the original blue band and its equalize stretch, so the view
    decides from the old and new stretch whether to redraw that channel.  The
    numba equalize stretch cannot be compared by value.
    """
    if numba:
        for mod in (sbmod, rvmod, rutils):
            monkeypatch.setattr(mod, "ARRAY_NUMBA_THRESHOLD", 0)
    assert model.original[2] == NEW_BANDS[2]
    _stretch_from(model, RIGHT, "rb_stretch_equalize", apply_everywhere=apply_everywhere)

    _choose_bands(model, RIGHT, NEW_BANDS, apply_everywhere=apply_everywhere)

    right = model.get_main_view_rv(RIGHT)
    assert tuple(right.get_display_bands()) == NEW_BANDS
    blue = right.get_stretches()[2]
    assert (type(blue).__name__ == "StretchHistEqualizeUsingNumba") is numba
    assert np.array_equal(right.get_image_data(), _expected_image(right))


def _expected_image(rv):
    """The image ``rv`` shows, rendered from scratch from its bands and stretches."""
    ds = rv.get_raster_data()
    channels = []
    for band, stretch in zip(rv.get_display_bands(), rv.get_stretches()):
        arr = ds.get_band_data_normalized(band)
        data = arr.data if isinstance(arr, np.ma.masked_array) else arr
        channels.append(rvmod.make_channel_image(data, stretch, None))
    return rvmod.make_rgb_image(*channels)


# --- (c) projects -----------------------------------------------------------------


@pytest.fixture
def file_model(tmp_path):
    """A 1x2 main view of a file-backed copy of an ENVI fixture, so it can be saved."""
    for suffix in ("", ".hdr"):
        shutil.copy(_DATASETS / f"jpl_15_40_30{suffix}", tmp_path / f"scene{suffix}")
    m = WiserTestModel()
    m.ds = m.load_dataset(str(tmp_path / "scene"))
    m.set_main_view_layout((1, 2))
    m.set_main_view_rv(LEFT, m.ds.get_id())
    m.set_main_view_rv(RIGHT, m.ds.get_id())
    m.run()
    yield m
    m.close_app()


def _wait_for_runner(m, runner):
    assert runner is not None
    for _ in range(3000):
        if getattr(runner, "_done", False):
            break
        QTest.qWait(20)
    m.app.processEvents()
    assert runner._done


def _save_project_as(m, path):
    dialog = mock.MagicMock()
    dialog.exec.return_value = QDialog.Accepted
    dialog.get_resolver.return_value = resolver_for_excluded(m.app_state, ())
    dialog.get_excluded.return_value = set()
    dialog.get_self_contained.return_value = False
    with (
        mock.patch("wiser.gui.app.SaveProjectDialog", return_value=dialog),
        mock.patch("wiser.gui.app.QFileDialog.getSaveFileName", return_value=(str(path), "")),
    ):
        _wait_for_runner(m, m.main_window.on_save_project_as())


def _open_project(m, path):
    with (
        mock.patch("wiser.gui.app.QMessageBox.question", return_value=QMessageBox.Yes),
        mock.patch("wiser.gui.app.QFileDialog.getOpenFileName", return_value=(str(path), "")),
        mock.patch("wiser.gui.app.QMessageBox.warning") as warned,
    ):
        _wait_for_runner(m, m.main_window.on_open_project())
    assert not warned.called


def test_project_saves_only_the_shared_stretches_and_reopens_shared(file_model, tmp_path):
    m = file_model
    builder, _ = _stretch_from(m, LEFT, "button_linear_5_0", apply_everywhere=True)
    builder, _ = _stretch_from(m, RIGHT, "rb_stretch_equalize", apply_everywhere=False)
    builder.accept()
    _choose_bands(m, RIGHT, NEW_BANDS, apply_everywhere=False)
    bands = tuple(m.get_main_view_rv(LEFT).get_display_bands())
    shared = m.app_state.get_stretches(m.ds.get_id(), bands)

    project = tmp_path / "session.wiserproj"
    _save_project_as(m, project)

    with zipfile.ZipFile(project) as bundle:
        entries = json.loads(bundle.read("manifest.json"))["stretches"]
    saved = {e["band_index"]: e["stretch"] for e in entries}
    assert saved == {b: stretch_to_pyrep(s) for b, s in zip(bands, shared)}

    _open_project(m, project)
    m.run()

    assert m.main_view._panel_display_overrides == {}
    assert m.main_view._panel_stretch_overrides == {}
    (ds,) = m.app_state.get_datasets()
    restored = m.app_state.get_stretches(ds.get_id(), bands)
    assert [stretch_to_pyrep(s) for s in restored] == [saved[b] for b in bands]
    for name, rv in _panes(m).items():
        if rv.get_raster_data() is None:
            continue
        assert tuple(rv.get_display_bands()) == bands, name
        assert [stretch_to_pyrep(s) for s in rv.get_stretches()] == [saved[b] for b in bands], name
