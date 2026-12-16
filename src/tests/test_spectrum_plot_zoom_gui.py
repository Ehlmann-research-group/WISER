"""
Box zoom on the spectrum plot: dragging a box with "Zoom to box" on, stepping
back through the zoom history, resetting the zoom, and how the zoom interacts
with redraws, the selected point and the Configure dialog's axis ranges.
"""

import unittest
import warnings
from unittest import mock

import tests.context

from test_utils.test_model import WiserTestModel

import numpy as np
from astropy import units as u

from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QContextMenuEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMenu

import pytest

from wiser.gui.spectrum_plot import ZOOM_BOX_MIN_PIXELS, SpectrumPlotGeneric, generate_ticks
from wiser.gui.spectrum_plot_config import SpectrumPlotConfigDialog
from wiser.raster.spectrum import NumPyArraySpectrum

pytestmark = [
    pytest.mark.smoke,
]

NUM_BANDS = 10


class TestSpectrumPlotZoom(unittest.TestCase):
    def setUp(self):
        self.test_model = WiserTestModel()
        self.plot = self.test_model.spectrum_plot

        # Band b at pixel (x, y) is 0.1 * b + x, so the spectrum at column x
        # is a line from x to x + 0.9 over band indices 0 to 9.
        bands = np.arange(NUM_BANDS, dtype=float)[:, np.newaxis, np.newaxis]
        cols = np.arange(4, dtype=float)[np.newaxis, np.newaxis, :]
        self.test_model.load_dataset(0.1 * bands + cols + np.zeros((NUM_BANDS, 4, 4)))
        self.test_model.click_raster_coord_main_view_rv((0, 0), (0, 0))

    def tearDown(self):
        self.test_model.close_app()
        del self.test_model

    def _limits(self):
        axes = self.plot._axes
        return (tuple(axes.get_xlim()), tuple(axes.get_ylim()))

    def _qt_point(self, x: float, y: float) -> QPoint:
        """The canvas widget position of data point (x, y)."""
        canvas = self.plot._figure_canvas
        dx, dy = self.plot._axes.transData.transform((x, y))
        height = self.plot._figure.bbox.height
        return QPoint(
            round(dx / canvas.device_pixel_ratio),
            round((height - dy) / canvas.device_pixel_ratio),
        )

    def _drag(self, start, end):
        """Drag with the left mouse button between two data points."""
        canvas = self.plot._figure_canvas
        QTest.mousePress(canvas, Qt.LeftButton, Qt.NoModifier, self._qt_point(*start))
        QTest.mouseMove(canvas, self._qt_point(*end))
        QTest.mouseRelease(canvas, Qt.LeftButton, Qt.NoModifier, self._qt_point(*end))

    def _zoom_drag(self, start, end):
        self.plot._act_zoom_box.setChecked(True)
        self._drag(start, end)

    def _assert_limits(self, limits, expected):
        # One screen pixel of rounding in the drag positions, in data units
        x_tol = (expected[0][1] - expected[0][0]) / 20
        y_tol = (expected[1][1] - expected[1][0]) / 20
        for actual, wanted, tol in zip(
            (*limits[0], *limits[1]), (*expected[0], *expected[1]), (x_tol, x_tol, y_tol, y_tol)
        ):
            self.assertAlmostEqual(actual, wanted, delta=tol)

    def test_drag_box_zooms_to_box(self):
        self._zoom_drag((2.0, 0.2), (5.0, 0.5))

        self._assert_limits(self._limits(), ((2.0, 5.0), (0.2, 0.5)))
        self.assertTrue(self.plot.is_zoomed())
        self.assertTrue(self.plot._act_zoom_back.isEnabled())
        self.assertTrue(self.plot._act_zoom_reset.isEnabled())

    def test_drag_direction_does_not_matter(self):
        self._zoom_drag((5.0, 0.5), (2.0, 0.2))

        self._assert_limits(self._limits(), ((2.0, 5.0), (0.2, 0.5)))

    def test_flat_drag_zooms_x_only(self):
        _, full_y = self._limits()

        self._zoom_drag((2.0, 0.4), (5.0, 0.4))

        x_view, y_view = self._limits()
        self._assert_limits((x_view, full_y), ((2.0, 5.0), full_y))
        self.assertEqual(y_view, full_y)

        # The y axis keeps following the data: pixel (3, 0) spans 3.0 to 3.9
        self.test_model.click_raster_coord_main_view_rv((0, 0), (3, 0))
        x_after, y_after = self._limits()
        self.assertEqual(x_after, x_view)
        self.assertLess(y_after[0], 3.0)
        self.assertGreater(y_after[1], 3.9)

    def test_tall_drag_after_x_zoom_keeps_x_zoom(self):
        self._zoom_drag((2.0, 0.4), (5.0, 0.4))
        x_view, _ = self._limits()

        self._zoom_drag((3.0, 0.3), (3.0, 0.6))

        x_after, y_after = self._limits()
        self.assertEqual(x_after, x_view)
        self._assert_limits((x_after, y_after), (x_view, (0.3, 0.6)))

    def test_release_outside_axes_clamps_to_axes_edge(self):
        full_x, _ = self._limits()

        self._zoom_drag((2.0, 0.2), (100.0, 0.5))

        x_view, y_view = self._limits()
        self._assert_limits((x_view, y_view), ((2.0, full_x[1]), (0.2, 0.5)))
        self.assertLessEqual(x_view[1], full_x[1])

    def test_turning_zoom_mode_off_abandons_drag(self):
        self.plot._act_zoom_box.setChecked(True)
        canvas = self.plot._figure_canvas
        QTest.mousePress(canvas, Qt.LeftButton, Qt.NoModifier, self._qt_point(2.0, 0.2))
        self.assertIsNotNone(self.plot._zoom_press)

        self.plot._act_zoom_box.setChecked(False)
        self.assertIsNone(self.plot._zoom_press)

        self._drag((2.0, 0.2), (5.0, 0.5))
        self.assertFalse(self.plot.is_zoomed())
        self.assertIsNotNone(self.plot._click)

    def test_manual_ticks_follow_zoomed_view(self):
        self.plot.set_x_autoticks(False)
        with warnings.catch_warnings():
            # 0.05 over the full range exceeds TICK_THRESHOLD, so no ticks are drawn
            warnings.simplefilter("ignore")
            self.plot.set_x_major_tick_interval(0.05)

        self._zoom_drag((2.0, 0.2), (5.0, 0.5))

        x_view, _ = self._limits()
        np.testing.assert_allclose(self.plot._axes.get_xticks(), generate_ticks(x_view[0], x_view[1], 0.05))

    def test_drag_without_zoom_mode_does_not_zoom(self):
        full = self._limits()

        self._drag((2.0, 0.2), (5.0, 0.5))

        self.assertFalse(self.plot.is_zoomed())
        self.assertEqual(self._limits(), full)
        self.assertIsNotNone(self.plot._click)

    def test_zoom_back_steps_through_history(self):
        full = self._limits()
        self._zoom_drag((1.0, 0.1), (8.0, 0.8))
        first = self._limits()
        self._zoom_drag((2.0, 0.2), (4.0, 0.4))
        self._assert_limits(self._limits(), ((2.0, 4.0), (0.2, 0.4)))

        self.plot.zoom_back()
        self.assertEqual(self._limits(), first)

        self.plot.zoom_back()
        self.assertEqual(self._limits(), full)
        self.assertFalse(self.plot.is_zoomed())
        self.assertFalse(self.plot._act_zoom_back.isEnabled())
        self.assertFalse(self.plot._act_zoom_reset.isEnabled())

    def test_zoom_back_when_not_zoomed_raises(self):
        with self.assertRaises(ValueError):
            self.plot.zoom_back()

    def test_reset_zoom_returns_to_full_extent(self):
        full = self._limits()
        self._zoom_drag((1.0, 0.1), (8.0, 0.8))
        self._zoom_drag((2.0, 0.2), (4.0, 0.4))

        self.plot.reset_zoom()

        self.assertEqual(self._limits(), full)
        self.assertFalse(self.plot.is_zoomed())

    def test_new_pixel_keeps_zoom(self):
        self._zoom_drag((2.0, 0.2), (5.0, 0.5))
        zoomed = self._limits()
        old_spectrum = self.test_model.get_active_spectrum()

        self.test_model.click_raster_coord_main_view_rv((0, 0), (3, 0))

        self.assertIsNot(self.test_model.get_active_spectrum(), old_spectrum)
        self.assertEqual(self._limits(), zoomed)

        # Resetting shows the full extent of the new pixel's spectrum, 3.0 to 3.9
        self.plot.reset_zoom()
        _, y_view = self._limits()
        self.assertLess(y_view[0], 3.0)
        self.assertGreater(y_view[1], 3.9)
        self.assertGreater(y_view[0], 0.9)

    def test_zoom_keeps_selected_point_and_spectra(self):
        self.test_model.collect_active_spectrum()
        self.test_model.click_raster_coord_main_view_rv((0, 0), (1, 0))
        self.test_model.click_spectrum_plot(3.0, 1.3)
        click = self.plot._click
        selected = (click.get_spectrum(), click.get_band_index())
        active = self.test_model.get_active_spectrum()
        collected = list(self.test_model.get_collected_spectra())

        self._zoom_drag((2.0, 0.2), (5.0, 0.5))
        self.plot.zoom_back()
        self._zoom_drag((2.0, 0.2), (5.0, 0.5))
        self.plot.reset_zoom()

        self.assertIs(self.plot._click, click)
        self.assertEqual((click.get_spectrum(), click.get_band_index()), selected)
        self.assertIs(self.test_model.get_active_spectrum(), active)
        self.assertEqual(self.test_model.get_collected_spectra(), collected)

    def test_click_in_zoom_mode_selects_point(self):
        self.plot._act_zoom_box.setChecked(True)
        point = self._qt_point(4.0, 0.4)
        canvas = self.plot._figure_canvas

        QTest.mousePress(canvas, Qt.LeftButton, Qt.NoModifier, point)
        QTest.mouseRelease(canvas, Qt.LeftButton, Qt.NoModifier, point)

        self.assertFalse(self.plot.is_zoomed())
        self.assertIsNotNone(self.plot._click)
        self.assertEqual(self.plot._click.get_band_index(), 4)

    def _finish_drag_at_ratio(self, ratio: float, device_px: float):
        """
        Box-zoom drag of device_px device pixels along both axes from data point
        (4.0, 0.4), on a canvas whose device pixel ratio is ratio.
        """
        x0, y0 = self.plot._axes.transData.transform((4.0, 0.4))
        with mock.patch.object(
            type(self.plot._figure_canvas),
            "device_pixel_ratio",
            new_callable=mock.PropertyMock,
            return_value=ratio,
        ):
            self.plot._zoom_press = (x0, y0)
            self.plot._finish_zoom_box(x0 + device_px, y0 + device_px)

    def test_short_drag_on_hidpi_canvas_is_a_click(self):
        # 6 device pixels at ratio 2 are 3 logical pixels: under ZOOM_BOX_MIN_PIXELS.
        self._finish_drag_at_ratio(2.0, 6)

        self.assertFalse(self.plot.is_zoomed())
        self.assertIsNotNone(self.plot._click)

    def test_drag_on_hidpi_canvas_at_threshold_zooms(self):
        self._finish_drag_at_ratio(2.0, 2 * ZOOM_BOX_MIN_PIXELS)

        self.assertTrue(self.plot.is_zoomed())

    def test_x_domain_change_resets_zoom(self):
        self._zoom_drag((2.0, 0.2), (5.0, 0.5))

        wavelengths = [w * u.nanometer for w in np.linspace(400.0, 2500.0, NUM_BANDS)]
        spectrum = NumPyArraySpectrum(np.linspace(0.0, 1.0, NUM_BANDS), name="wl", wavelengths=wavelengths)
        self.test_model.set_active_spectrum(spectrum)

        self.assertFalse(self.plot.is_zoomed())
        x_view, _ = self._limits()
        self.assertLess(x_view[0], 400.0)
        self.assertGreater(x_view[1], 2500.0)

    def test_manual_range_is_reset_target(self):
        self.plot.set_x_autorange(False)
        self.plot.set_x_range((1.0, 9.0))
        self._zoom_drag((2.0, 0.2), (5.0, 0.5))

        self.test_model.click_raster_coord_main_view_rv((0, 0), (2, 0))
        self._assert_limits(self._limits(), ((2.0, 5.0), (0.2, 0.5)))
        self.assertEqual(self.plot.get_x_range(), (1.0, 9.0))

        self.plot.reset_zoom()
        self.assertEqual(self._limits()[0], (1.0, 9.0))

    def test_configure_dialog_without_range_edits_keeps_zoom(self):
        self._zoom_drag((2.0, 0.2), (5.0, 0.5))
        zoomed = self._limits()

        dialog = SpectrumPlotConfigDialog(self.plot, parent=self.plot)
        dialog._ui.sbox_title_font_size.setValue(dialog._ui.sbox_title_font_size.value() + 1)
        dialog.accept()

        self.assertTrue(self.plot.is_zoomed())
        self.assertEqual(self._limits(), zoomed)

    def test_configure_dialog_range_edit_resets_zoom(self):
        self._zoom_drag((2.0, 0.2), (5.0, 0.5))

        dialog = SpectrumPlotConfigDialog(self.plot, parent=self.plot)
        dialog._ui.gbox_xaxis_range.setChecked(True)
        dialog._ui.ledit_xaxis_minval.setText("1")
        dialog._ui.ledit_xaxis_maxval.setText("8")
        dialog.accept()

        self.assertFalse(self.plot.is_zoomed())
        self.assertEqual(self._limits()[0], (1.0, 8.0))

    def _context_menu_items(self, plot):
        shown = []
        with mock.patch.object(QMenu, "exec_", lambda menu, pos: shown.append(menu)):
            plot._on_plot_context_menu(QContextMenuEvent(QContextMenuEvent.Mouse, QPoint(0, 0)))
        return [act.text() for act in shown[0].actions()]

    def test_context_menu_offers_zoom_items_only_when_zoomed(self):
        self.assertNotIn("Zoom back", self._context_menu_items(self.plot))

        self._zoom_drag((2.0, 0.2), (5.0, 0.5))
        items = self._context_menu_items(self.plot)
        self.assertIn("Zoom back", items)
        self.assertIn("Reset zoom", items)

    def test_generic_plot_has_zoom(self):
        plot = SpectrumPlotGeneric(self.test_model.app_state)
        plot.add_collected_spectrum(NumPyArraySpectrum(np.linspace(0.0, 1.0, NUM_BANDS), name="s"))
        self.assertNotIn("Zoom back", self._context_menu_items(plot))
        self.assertFalse(plot._act_zoom_back.isEnabled())

        plot._zoom_stack.append(((2.0, 5.0), None))
        plot._update_zoom_actions()
        plot._draw_spectra()

        self.assertEqual(tuple(plot._axes.get_xlim()), (2.0, 5.0))
        self.assertIn("Zoom back", self._context_menu_items(plot))
        plot.reset_zoom()
        self.assertNotEqual(tuple(plot._axes.get_xlim()), (2.0, 5.0))
        plot.close()
