"""Tests for the row-and-column pixel reticle.

The ROW_COLUMN pixel cursor shades the selected pixel's full row and column
across the image with a semi-transparent fill in the cursor colour, each one
raster pixel wide at any zoom, and at least one screen pixel.  It also shades
the row and column of the pixel under the mouse, more faintly.
"""

from contextlib import contextmanager

import numpy as np
import pytest

import tests.context  # noqa: F401 -- adds src/ to sys.path

from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, QRectF, Qt
from PySide6.QtGui import QImage, QMouseEvent

from test_utils.test_model import WiserTestModel
from wiser.gui.app_config import ApplicationConfig
from wiser.gui.app_config_dialog import AppConfigDialog
from wiser.gui.geo_reference_pane import GeoReferencerPane
from wiser.gui.rasterpane import ROW_COLUMN_FILL_ALPHA, ROW_COLUMN_HOVER_ALPHA
from wiser.gui.similarity_transform_pane import SimilarityTransformPane
from wiser.raster.selection import SinglePixelSelection

ROWS, COLS = 30, 40
PIXEL = (8, 4)
ZOOMS = [0.25, 0.5, 0.75, 1, 4, 16]


def _array():
    ramp = np.linspace(0.1, 0.9, ROWS * COLS, dtype=np.float32).reshape(ROWS, COLS)
    return np.repeat(ramp[np.newaxis], 3, axis=0)


@pytest.fixture
def model():
    m = WiserTestModel()
    m.main_window.resize(640, 480)
    m.run()
    yield m
    m.close_app()


def _show_row_column(model, zoom):
    ds = model.load_dataset(_array())
    model.app_state.set_config("raster.pixel_cursor_type", "ROW_COLUMN")
    model.select_main_view_zoom_option(zoom)
    model.main_view.set_pixel_highlight(SinglePixelSelection(QPoint(*PIXEL), ds))
    return model.get_main_view_rv()


class _RecordingPainter:
    def __init__(self):
        self.fills = []

    def setPen(self, pen):
        pass

    def drawLine(self, *args):
        raise AssertionError("the row and column reticle draws no lines")

    def fillRect(self, rect, color):
        self.fills.append((QRectF(rect), color))


@pytest.mark.parametrize("zoom", ZOOMS)
def test_fill_rectangles_cover_the_selected_row_and_column(model, monkeypatch, zoom):
    rv = _show_row_column(model, zoom)
    widget = rv._image_widget
    painter = _RecordingPainter()

    @contextmanager
    def recording_painter(w):
        yield painter

    monkeypatch.setattr("wiser.gui.rasterpane.get_painter", recording_painter)
    model.main_view._draw_pixel_highlight(rv, widget, None)

    extent = max(zoom, 1)
    x, y = PIXEL
    assert (widget.width(), widget.height()) == (int(COLS * zoom), int(ROWS * zoom))
    assert [rect for rect, _ in painter.fills] == [
        QRectF(0, y * zoom, widget.width(), extent),
        QRectF(x * zoom, 0, extent, widget.height()),
    ]
    for _, color in painter.fills:
        assert color.name() == "#ff0000"
        assert color.alphaF() == pytest.approx(ROW_COLUMN_FILL_ALPHA, abs=1 / 255)


def _pixels(image):
    """Returns a QImage as an array of 32-bit pixels, one row per scan line."""
    image = image.convertToFormat(QImage.Format_RGB32)
    rows = np.frombuffer(image.constBits(), dtype=np.uint32).reshape(image.height(), -1)
    return rows[:, : image.width()].copy()


@pytest.mark.parametrize("zoom", ZOOMS)
@pytest.mark.parametrize("pixel", [PIXEL, (5, 7)])
def test_rendered_shading_covers_exactly_the_row_and_column(model, zoom, pixel):
    rv = _show_row_column(model, zoom)
    model.main_view.set_pixel_highlight(SinglePixelSelection(QPoint(*pixel), rv.get_raster_data()))
    widget = rv._image_widget
    shaded = _pixels(widget.grab().toImage())
    model.main_view.set_pixel_highlight(None)
    changed = shaded != _pixels(widget.grab().toImage())

    band_rows = np.flatnonzero(changed.all(axis=1))
    band_cols = np.flatnonzero(changed.all(axis=0))
    extent = int(max(zoom, 1))
    for band, coord in ((band_rows, pixel[1]), (band_cols, pixel[0])):
        # One contiguous band, one raster pixel (or one screen pixel) wide, at
        # the pixel's screen position.
        assert len(band) == extent
        assert band[-1] - band[0] == extent - 1
        assert abs(band[0] - coord * zoom) < 1
    expected = np.zeros_like(changed)
    expected[band_rows, :] = True
    expected[:, band_cols] = True
    assert (changed == expected).all()


def test_other_reticles_draw_no_fill(model, monkeypatch):
    rv = _show_row_column(model, 4)
    painter = _RecordingPainter()
    painter.drawLine = lambda *args: None
    painter.drawRect = lambda *args: None

    @contextmanager
    def recording_painter(w):
        yield painter

    monkeypatch.setattr("wiser.gui.rasterpane.get_painter", recording_painter)
    for reticle in ["SMALL_CROSS", "LARGE_CROSS", "SMALL_CROSS_BOX"]:
        model.app_state.set_config("raster.pixel_cursor_type", reticle)
        model.main_view._draw_pixel_highlight(rv, rv._image_widget, None)

    assert painter.fills == []


class _StubAppState:
    def __init__(self):
        self._config = ApplicationConfig()

    def get_config(self, option, default=None, as_type=None):
        return self._config.get(option, default, as_type)

    def set_config(self, option, value):
        self._config.set(option, value)


def test_preferences_offer_and_save_row_and_column(model):
    state = _StubAppState()
    dialog = AppConfigDialog(state)
    combo = dialog._ui.cbox_pixel_cursor_type
    index = combo.findData("ROW_COLUMN")
    assert index != -1
    assert combo.itemText(index) == "Row and column"

    combo.setCurrentIndex(index)
    dialog.accept()
    assert state.get_config("raster.pixel_cursor_type") == "ROW_COLUMN"

    reopened = AppConfigDialog(state)
    assert reopened._ui.cbox_pixel_cursor_type.currentData() == "ROW_COLUMN"


def _move_mouse(rv, raster_xy):
    """Sends a button-less mouse move over the centre of raster pixel ``raster_xy``."""
    scale = rv.get_scale()
    pos = QPointF((raster_xy[0] + 0.5) * scale, (raster_xy[1] + 0.5) * scale)
    event = QMouseEvent(QEvent.MouseMove, pos, pos, Qt.NoButton, Qt.NoButton, Qt.NoModifier)
    rv._image_widget.mouseMoveEvent(event)


def _leave(rv):
    rv._image_widget.leaveEvent(QEvent(QEvent.Leave))


def _hover(model):
    hover = model.main_view._hover_pixel
    return None if hover is None else (hover[0], hover[1].toTuple())


def test_hover_follows_the_mouse_and_clears_on_leave(model):
    rv = _show_row_column(model, 4)
    model.click_raster_coord_main_view_rv((0, 0), PIXEL)
    spectrum = model.get_active_spectrum()

    _move_mouse(rv, (20, 10))
    assert _hover(model) == (rv, (20, 10))
    _move_mouse(rv, (21, 12))
    assert _hover(model) == (rv, (21, 12))

    assert model.main_view._pixel_highlight.get_pixel().toTuple() == PIXEL
    assert model.get_active_spectrum() is spectrum

    _leave(rv)
    assert model.main_view._hover_pixel is None


def test_hover_repaints_only_the_old_and_new_rows_and_columns(model, monkeypatch):
    rv = _show_row_column(model, 4)
    widget = rv._image_widget
    _move_mouse(rv, (20, 10))
    updates = []
    monkeypatch.setattr(widget, "update", lambda *args: updates.append(args))

    _move_mouse(rv, (20, 10))
    assert updates == []

    _move_mouse(rv, (21, 12))
    s, w, h = 4, widget.width(), widget.height()
    assert updates == [
        (QRect(0, 10 * s, w, s),),
        (QRect(20 * s, 0, s, h),),
        (QRect(0, 12 * s, w, s),),
        (QRect(21 * s, 0, s, h),),
    ]


@pytest.mark.parametrize("reticle", ["SMALL_CROSS", "LARGE_CROSS", "SMALL_CROSS_BOX"])
def test_other_reticles_track_no_hover(model, reticle):
    rv = _show_row_column(model, 4)
    model.app_state.set_config("raster.pixel_cursor_type", reticle)

    _move_mouse(rv, (20, 10))

    assert model.main_view._hover_pixel is None


def test_context_pane_tracks_no_hover(model):
    _show_row_column(model, 4)
    rv = model.context_pane.get_rasterview()

    _move_mouse(rv, (20, 10))

    assert model.context_pane._hover_pixel is None


def test_hover_and_selection_fill_with_different_opacities(model, monkeypatch):
    rv = _show_row_column(model, 4)
    widget = rv._image_widget
    _move_mouse(rv, (20, 10))
    painter = _RecordingPainter()

    @contextmanager
    def recording_painter(w):
        yield painter

    monkeypatch.setattr("wiser.gui.rasterpane.get_painter", recording_painter)
    model.main_view._draw_hover_highlight(rv, widget)
    hover_fills = painter.fills
    painter.fills = []
    model.main_view._draw_pixel_highlight(rv, widget, None)
    selected_fills = painter.fills

    assert [rect for rect, _ in hover_fills] == [
        QRectF(0, 10 * 4, widget.width(), 4),
        QRectF(20 * 4, 0, 4, widget.height()),
    ]
    assert ROW_COLUMN_HOVER_ALPHA < ROW_COLUMN_FILL_ALPHA
    for _, color in hover_fills:
        assert color.alphaF() == pytest.approx(ROW_COLUMN_HOVER_ALPHA, abs=1 / 255)
    for _, color in selected_fills:
        assert color.alphaF() == pytest.approx(ROW_COLUMN_FILL_ALPHA, abs=1 / 255)


def test_rendered_hover_shading_is_fainter_than_the_selection(model):
    rv = _show_row_column(model, 4)
    widget = rv._image_widget
    _move_mouse(rv, (20, 10))
    shaded = widget.grab().toImage()
    model.main_view.set_pixel_highlight(None)
    _leave(rv)
    plain = widget.grab().toImage()

    def change(sx, sy):
        a, b = shaded.pixelColor(sx, sy), plain.pixelColor(sx, sy)
        return abs(a.red() - b.red()) + abs(a.green() - b.green()) + abs(a.blue() - b.blue())

    # A screen pixel in the hovered row only, and one in the selected row only.
    hover_only = (30 * 4 + 1, 10 * 4 + 1)
    selected_only = (30 * 4 + 1, PIXEL[1] * 4 + 1)
    assert 0 < change(*hover_only) < change(*selected_only)


def test_hover_on_a_removed_panel_is_dropped(model):
    ds = model.load_dataset(_array())
    model.app_state.set_config("raster.pixel_cursor_type", "ROW_COLUMN")
    model.set_main_view_layout((1, 2))
    model.set_main_view_rv((0, 1), ds.get_id())
    _move_mouse(model.get_main_view_rv((0, 1)), (20, 10))

    model.set_main_view_layout((1, 1))
    assert model.main_view._hover_pixel is None

    rv = model.get_main_view_rv((0, 0))
    _move_mouse(rv, (5, 5))
    assert _hover(model) == (rv, (5, 5))


def test_hover_follows_the_image_scrolling_under_a_still_pointer(model, monkeypatch):
    rv = _show_row_column(model, 16)
    widget = rv._image_widget
    hbar = rv._scroll_area.horizontalScrollBar()
    hbar.setValue(0)
    _move_mouse(rv, (20, 10))
    pointer = widget.mapToGlobal(QPoint(20 * 16 + 8, 10 * 16 + 8))

    class _Cursor:
        @staticmethod
        def pos():
            return pointer

    monkeypatch.setattr("wiser.gui.rasterpane.QCursor", _Cursor)
    assert hbar.maximum() >= 3 * 16
    hbar.setValue(3 * 16)

    # The widget moved 3 raster pixels left under the pointer.
    assert _hover(model) == (rv, (23, 10))


def test_zoom_pane_hover_follows_the_mouse(model):
    _show_row_column(model, 1)
    model.click_zoom_pane_display_toggle()
    model.click_raster_coord_main_view_rv((0, 0), PIXEL)
    zoom_rv = model.zoom_pane.get_rasterview()
    visible = zoom_rv.get_visible_region()
    target = (visible.left() + 1, visible.top() + 1)

    _move_mouse(zoom_rv, target)
    assert model.zoom_pane._hover_pixel[0] is zoom_rv
    assert model.zoom_pane._hover_pixel[1].toTuple() == target

    _leave(zoom_rv)
    assert model.zoom_pane._hover_pixel is None


def test_georeferencer_panes_track_no_hover(model):
    ds = model.load_dataset(_array())
    model.app_state.set_config("raster.pixel_cursor_type", "ROW_COLUMN")
    pane = SimilarityTransformPane(model.app_state, translation=True)
    pane.show_dataset(ds)
    rv = pane.get_rasterview()

    _move_mouse(rv, (5, 5))

    assert pane._hover_pixel is None
    assert GeoReferencerPane._shows_hover_highlight is False
