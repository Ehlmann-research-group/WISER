"""Tests for moving the selected pixel with the arrow keys.

With an image widget focused, each plain arrow key moves the selected pixel one
raster pixel, clamped to the image, as a click on the neighbouring pixel would:
the pixel cursor, the Zoom pane, the active spectrum and linked views follow.
"""

import numpy as np
import pytest

import tests.context  # noqa: F401 -- adds src/ to sys.path

from PySide6.QtCore import QEvent, QPoint, Qt
from PySide6.QtGui import QAction, QKeyEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from test_utils.test_model import WiserTestModel
from wiser.gui.rasterpane import _ARROW_KEY_REPEAT_SETTLE_MS
from wiser.raster.selection import SelectionType

ROWS, COLS = 100, 120


def _array():
    return np.random.default_rng(0).random((3, ROWS, COLS)).astype(np.float32)


@pytest.fixture
def model():
    m = WiserTestModel()
    m.main_window.resize(640, 480)
    m.run()
    yield m
    m.close_app()


def _press(widget, key, modifier=Qt.NoModifier):
    QTest.keyClick(widget, key, modifier)


def _auto_repeat_press(widget, key):
    QApplication.sendEvent(widget, QKeyEvent(QEvent.KeyPress, key, Qt.NoModifier, "", True))


def _record_clicks(pane):
    clicks = []
    pane.click_pixel.connect(lambda pos, coord: clicks.append(coord.toTuple()))
    return clicks


def _main_pixel(model, rv_pos=(0, 0)):
    coord = model.main_view._pixel_highlight_coord(model.get_main_view_rv(rv_pos))
    return None if coord is None else coord.toTuple()


def _zoom_pixel(model):
    coord = model.zoom_pane._pixel_highlight_coord(model.get_zoom_pane_rasterview())
    return None if coord is None else coord.toTuple()


def _spectrum_point(model):
    return tuple(model.get_active_spectrum().get_point())


@pytest.mark.parametrize(
    "key, expected",
    [
        (Qt.Key_Left, (9, 20)),
        (Qt.Key_Right, (11, 20)),
        (Qt.Key_Up, (10, 19)),
        (Qt.Key_Down, (10, 21)),
    ],
)
def test_arrow_key_moves_selected_pixel_and_spectrum(model, key, expected):
    model.load_dataset(_array())
    model.click_raster_coord_main_view_rv((0, 0), (10, 20))

    _press(model.get_main_view_rv()._image_widget, key)

    assert _main_pixel(model) == expected
    assert _zoom_pixel(model) == expected
    assert _spectrum_point(model) == expected


def test_arrow_keys_step_repeatedly(model):
    model.load_dataset(_array())
    model.click_raster_coord_main_view_rv((0, 0), (10, 20))
    widget = model.get_main_view_rv()._image_widget

    for key in [Qt.Key_Right, Qt.Key_Right, Qt.Key_Down, Qt.Key_Right]:
        _press(widget, key)

    assert _main_pixel(model) == (13, 21)
    assert _spectrum_point(model) == (13, 21)


@pytest.mark.parametrize(
    "start, keys",
    [
        ((0, 0), [Qt.Key_Left, Qt.Key_Up]),
        ((COLS - 1, ROWS - 1), [Qt.Key_Right, Qt.Key_Down]),
    ],
)
def test_arrow_keys_clamp_at_image_edges(model, start, keys):
    model.load_dataset(_array())
    model.click_raster_coord_main_view_rv((0, 0), start)
    spectrum = model.get_active_spectrum()

    for key in keys:
        _press(model.get_main_view_rv()._image_widget, key)

    assert _main_pixel(model) == start
    assert model.get_active_spectrum() is spectrum


def test_arrow_key_in_zoom_pane_moves_pixel_and_zoom_view_follows(model):
    model.load_dataset(_array())
    model.click_zoom_pane_display_toggle()
    model.set_zoom_pane_zoom_level(8)
    model.click_raster_coord_main_view_rv((0, 0), (10, 20))
    zoom_rv = model.get_zoom_pane_rasterview()
    visible = zoom_rv.get_visible_region()
    steps = visible.right() - 10 + 1

    for _ in range(steps):
        _press(zoom_rv._image_widget, Qt.Key_Right)

    expected = (10 + steps, 20)
    assert _zoom_pixel(model) == expected
    assert _main_pixel(model) == expected
    assert _spectrum_point(model) == expected
    assert zoom_rv.get_visible_region().contains(QPoint(*expected))


def test_main_view_follows_pixel_moved_out_of_view(model):
    model.load_dataset(_array())
    model.select_main_view_zoom_option(8)
    rv = model.get_main_view_rv()
    visible = rv.get_visible_region()
    edge = (visible.right(), visible.top() + 1)
    model.click_raster_coord_main_view_rv((0, 0), edge)

    _press(rv._image_widget, Qt.Key_Right)

    expected = (edge[0] + 1, edge[1])
    assert _main_pixel(model) == expected
    assert rv.get_visible_region().contains(QPoint(*expected))


def test_linked_views_follow_arrow_key(model):
    a = model.load_dataset(_array())
    b = model.load_dataset(_array())
    model.set_main_view_layout((1, 2))
    model.set_main_view_rv((0, 0), a.get_id())
    model.set_main_view_rv((0, 1), b.get_id())
    assert model.click_link_button()
    model.click_raster_coord_main_view_rv((0, 0), (10, 20))

    _press(model.get_main_view_rv((0, 1))._image_widget, Qt.Key_Right)

    assert _main_pixel(model, (0, 0)) == (11, 20)
    assert _main_pixel(model, (0, 1)) == (11, 20)
    assert _zoom_pixel(model) == (11, 20)
    assert model.get_active_spectrum().get_dataset() is b
    assert _spectrum_point(model) == (11, 20)


@pytest.mark.parametrize("target", ["zoom_text_field", "pane_toolbar", "pane"])
def test_arrow_key_in_another_widget_does_nothing(model, target):
    # Keys go to the focused widget and, when it ignores them, to its parents.
    # Only the image widget handles the arrow keys, so a key sent to a text
    # field or to the raster pane's own toolbar, whose parent chain runs
    # through the raster pane, leaves the selected pixel where it is.
    model.load_dataset(_array())
    model.click_raster_coord_main_view_rv((0, 0), (10, 20))
    widget = {
        "zoom_text_field": model.main_view._cbox_zoom.lineEdit(),
        "pane_toolbar": model.main_view.get_toolbar(),
        "pane": model.main_view,
    }[target]

    _press(widget, Qt.Key_Right)

    assert _main_pixel(model) == (10, 20)
    assert _spectrum_point(model) == (10, 20)


@pytest.mark.parametrize("modifier", [Qt.ShiftModifier, Qt.ControlModifier, Qt.AltModifier])
def test_arrow_key_with_modifier_does_nothing(model, modifier):
    model.load_dataset(_array())
    model.click_raster_coord_main_view_rv((0, 0), (10, 20))

    _press(model.get_main_view_rv()._image_widget, Qt.Key_Right, modifier)

    assert _main_pixel(model) == (10, 20)


def test_arrow_key_with_keypad_modifier_moves_pixel(model):
    # macOS reports the arrow keys with the keypad modifier.
    model.load_dataset(_array())
    model.click_raster_coord_main_view_rv((0, 0), (10, 20))

    _press(model.get_main_view_rv()._image_widget, Qt.Key_Right, Qt.KeypadModifier)

    assert _main_pixel(model) == (11, 20)


def test_arrow_key_while_drawing_a_selection_does_nothing(model):
    model.load_dataset(_array())
    model.click_raster_coord_main_view_rv((0, 0), (10, 20))
    act = QAction()
    act.setData(SelectionType.RECTANGLE)
    model.main_view._on_add_selection_to_roi(act)

    _press(model.get_main_view_rv()._image_widget, Qt.Key_Right)

    assert _main_pixel(model) == (10, 20)


def test_arrow_key_in_unlinked_panel_of_another_dataset_does_nothing(model):
    a = model.load_dataset(_array())
    b = model.load_dataset(_array())
    model.set_main_view_layout((1, 2))
    model.set_main_view_rv((0, 0), a.get_id())
    model.set_main_view_rv((0, 1), b.get_id())
    model.click_raster_coord_main_view_rv((0, 0), (10, 20))

    _press(model.get_main_view_rv((0, 1))._image_widget, Qt.Key_Right)

    assert _main_pixel(model, (0, 0)) == (10, 20)
    assert model.get_active_spectrum().get_dataset() is a
    assert _spectrum_point(model) == (10, 20)


def test_arrow_key_without_selected_pixel_does_nothing(model):
    model.load_dataset(_array())

    _press(model.get_main_view_rv()._image_widget, Qt.Key_Right)

    assert model.main_view._pixel_highlight is None
    assert model.get_active_spectrum() is None


def test_arrow_key_in_context_pane_does_nothing(model):
    model.load_dataset(_array())
    model.click_raster_coord_main_view_rv((0, 0), (10, 20))

    _press(model.context_pane.get_rasterview()._image_widget, Qt.Key_Right)

    assert _main_pixel(model) == (10, 20)
    assert _spectrum_point(model) == (10, 20)


def test_single_arrow_key_press_updates_spectrum_immediately(model):
    model.load_dataset(_array())
    model.click_raster_coord_main_view_rv((0, 0), (10, 20))
    clicks = _record_clicks(model.main_view)

    _press(model.get_main_view_rv()._image_widget, Qt.Key_Right)

    assert clicks == [(11, 20)]
    assert _spectrum_point(model) == (11, 20)
    assert not model.main_view._arrow_key_settle_timer.isActive()


def test_held_arrow_key_reads_spectrum_once_for_final_pixel(model):
    model.load_dataset(_array())
    model.click_raster_coord_main_view_rv((0, 0), (10, 20))
    clicks = _record_clicks(model.main_view)
    widget = model.get_main_view_rv()._image_widget

    for _ in range(5):
        _auto_repeat_press(widget, Qt.Key_Right)

    assert _main_pixel(model) == (15, 20)
    assert clicks == []
    assert _spectrum_point(model) == (10, 20)

    QTest.qWait(3 * _ARROW_KEY_REPEAT_SETTLE_MS)

    assert clicks == [(15, 20)]
    assert _main_pixel(model) == (15, 20)
    assert _zoom_pixel(model) == (15, 20)
    assert _spectrum_point(model) == (15, 20)


def test_arrow_key_press_after_held_key_updates_immediately(model):
    model.load_dataset(_array())
    model.click_raster_coord_main_view_rv((0, 0), (10, 20))
    clicks = _record_clicks(model.main_view)
    widget = model.get_main_view_rv()._image_widget

    for _ in range(3):
        _auto_repeat_press(widget, Qt.Key_Right)
    _press(widget, Qt.Key_Down)

    assert clicks == [(13, 21)]
    assert _spectrum_point(model) == (13, 21)

    QTest.qWait(3 * _ARROW_KEY_REPEAT_SETTLE_MS)

    assert clicks == [(13, 21)]


def test_click_after_held_arrow_key_is_not_overridden(model):
    model.load_dataset(_array())
    model.click_raster_coord_main_view_rv((0, 0), (10, 20))
    widget = model.get_main_view_rv()._image_widget

    for _ in range(3):
        _auto_repeat_press(widget, Qt.Key_Right)
    model.click_raster_coord_main_view_rv((0, 0), (40, 50))
    QTest.qWait(3 * _ARROW_KEY_REPEAT_SETTLE_MS)

    assert _main_pixel(model) == (40, 50)
    assert _spectrum_point(model) == (40, 50)
