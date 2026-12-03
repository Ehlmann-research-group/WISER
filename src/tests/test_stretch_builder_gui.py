"""
Unit tests for verifying the functionality of the Stretch Builder GUI in WISER.

This module tests the visual and numerical correctness of applying different image
stretches and conditioners (e.g., histogram equalization, log scaling) using the
WISER GUI and internal raster processing utilities.

Tested features include:
- GUI interactions in the Stretch Builder
- Histogram calculation and stretch normalization
- Image rendering with various stretch strategies
- Dataset switching behavior and state persistence
"""
import gc
import sys
import unittest
import weakref
from unittest import mock

import numpy as np

import tests.context
# import context

from test_utils.test_model import WiserTestModel

from wiser.gui import stretch_builder

from wiser.gui.rasterview import (
    make_channel_image_numba,
    make_rgb_image_numba,
    make_grayscale_image,
)

from wiser.raster.utils import normalize_ndarray_numba
from wiser.raster.stretch import (
    StretchLinearUsingNumba,
    StretchHistEqualize,
    StretchHistEqualizeUsingNumba,
    StretchSquareRootUsingNumba,
    StretchLog2UsingNumba,
)

from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *
from PySide6.QtTest import QTest

import pytest

pytestmark = [
    pytest.mark.smoke,
]


class TestStretchBuilderGUI(unittest.TestCase):
    """
    Test suite for validating the behavior of the Stretch Builder GUI in WISER.

    This class uses WiserTestModel to simulate user interactions and verify the
    correctness of GUI-related state changes, image rendering, and data normalization
    resulting from stretch operations.
    """

    def setUp(self):
        self.test_model = WiserTestModel()

    def tearDown(self):
        self.test_model.close_app()
        del self.test_model

    def test_open_stretch_builder_gui(self):
        """
        Test that stretch and conditioner application updates the raster view image data.

        Applies histogram equalization followed by a logarithmic conditioner and verifies
        that the resulting image matches the expected output.
        """
        np_impl = np.array(
            [
                [
                    [0.0, 0.0, 0.0, 0.0],
                    [0.25, 0.25, 0.25, 0.25],
                    [0.5, 0.5, 0.5, 0.5],
                    [0.75, 0.75, 0.75, 0.75],
                    [1.0, 1.0, 1.0, 1.0],
                ],
                [
                    [0.0, 0.0, 0.0, 0.0],
                    [0.25, 0.25, 0.25, 0.25],
                    [0.5, 0.5, 0.5, 0.5],
                    [0.75, 0.75, 0.75, 0.75],
                    [1.0, 1.0, 1.0, 1.0],
                ],
                [
                    [0.0, 0.0, 0.0, 0.0],
                    [0.25, 0.25, 0.25, 0.25],
                    [0.5, 0.5, 0.5, 0.5],
                    [0.75, 0.75, 0.75, 0.75],
                    [1.0, 1.0, 1.0, 1.0],
                ],
            ]
        )
        expected = np.array(
            [
                [4280427042, 4280427042, 4280427042, 4280427042],
                [4283190348, 4283190348, 4283190348, 4283190348],
                [4286545791, 4286545791, 4286545791, 4286545791],
                [4290493371, 4290493371, 4290493371, 4290493371],
                [4294967295, 4294967295, 4294967295, 4294967295],
            ]
        )

        self.test_model.load_dataset(np_impl)

        self.test_model.click_stretch_hist_equalize()
        self.test_model.click_log_conditioner()

        result_arr = self.test_model.get_main_view_rv_image_data()

        self.assertTrue(np.array_equal(result_arr, expected))

    def test_stretch_builder_histogram_gui(self):
        """
        Test that histogram bins and edges computed in the GUI match numpy expectations.

        Compares the raw histograms extracted from the Stretch Builder with numpy-generated
        histograms to verify GUI-side correctness.
        """
        np_impl = np.array(
            [
                [
                    [0.0, 0.0, 0.0, 0.0],
                    [0.25, 0.25, 0.25, 0.25],
                    [0.5, 0.5, 0.5, 0.5],
                    [0.75, 0.75, 0.75, 0.75],
                    [1.0, 1.0, 1.0, 1.0],
                ],
                [
                    [0.0, 0.0, 0.0, 0.0],
                    [0.25, 0.25, 0.25, 0.25],
                    [0.5, 0.5, 0.5, 0.5],
                    [0.75, 0.75, 0.75, 0.75],
                    [1.0, 1.0, 1.0, 1.0],
                ],
                [
                    [0.0, 0.0, 0.0, 0.0],
                    [0.25, 0.25, 0.25, 0.25],
                    [0.5, 0.5, 0.5, 0.5],
                    [0.75, 0.75, 0.75, 0.75],
                    [1.0, 1.0, 1.0, 1.0],
                ],
            ]
        )

        histogram_bins_expected, histogram_edges_expected = np.histogram(
            np_impl[0], bins=512, range=(0.0, 1.0)
        )

        self.test_model.load_dataset(np_impl)

        self.test_model.click_stretch_hist_equalize()
        self.test_model.click_log_conditioner()

        (
            hist_bins_raw_0,
            hist_edges_raw_0,
        ) = self.test_model.get_channel_stretch_raw_hist_info(0)
        (
            hist_bins_raw_1,
            hist_edges_raw_1,
        ) = self.test_model.get_channel_stretch_raw_hist_info(1)
        (
            hist_bins_raw_2,
            hist_edges_raw_2,
        ) = self.test_model.get_channel_stretch_raw_hist_info(2)

        self.assertTrue(np.allclose(hist_bins_raw_0, histogram_bins_expected))
        self.assertTrue(np.allclose(hist_edges_raw_0, histogram_edges_expected))

        self.assertTrue(np.allclose(hist_bins_raw_1, histogram_bins_expected))
        self.assertTrue(np.allclose(hist_edges_raw_1, histogram_edges_expected))

        self.assertTrue(np.allclose(hist_bins_raw_2, histogram_bins_expected))
        self.assertTrue(np.allclose(hist_edges_raw_2, histogram_edges_expected))

    def test_apply_min_max_bounds(self):
        """
        Test normalization behavior when applying explicit min and max bounds.

        Verifies that pixels outside the bounds are set to NaN and those inside are scaled
        between 0 and 1 as expected.
        """
        np_impl = np.array(
            [
                [
                    [0.0, 0.0, 0.0, 0.0],
                    [0.25, 0.25, 0.25, 0.25],
                    [0.5, 0.5, 0.5, 0.5],
                    [0.75, 0.75, 0.75, 0.75],
                    [1.0, 1.0, 1.0, 1.0],
                ],
                [
                    [0.0, 0.0, 0.0, 0.0],
                    [0.25, 0.25, 0.25, 0.25],
                    [0.5, 0.5, 0.5, 0.5],
                    [0.75, 0.75, 0.75, 0.75],
                    [1.0, 1.0, 1.0, 1.0],
                ],
                [
                    [0.0, 0.0, 0.0, 0.0],
                    [0.25, 0.25, 0.25, 0.25],
                    [0.5, 0.5, 0.5, 0.5],
                    [0.75, 0.75, 0.75, 0.75],
                    [1.0, 1.0, 1.0, 1.0],
                ],
            ]
        )

        expected_norm_data = np.array(
            [
                [np.nan, np.nan, np.nan, np.nan],
                [0.0, 0.0, 0.0, 0.0],
                [0.5, 0.5, 0.5, 0.5],
                [1.0, 1.0, 1.0, 1.0],
                [np.nan, np.nan, np.nan, np.nan],
            ]
        )

        self.test_model.load_dataset(np_impl)

        channel_index = 0

        self.test_model.set_channel_stretch_min_max(i=channel_index, stretch_min=0.25, stretch_max=0.75)

        norm_data = self.test_model.get_channel_stretch_norm_data(i=channel_index)

        close = np.allclose(norm_data, expected_norm_data)

        self.assertTrue(close)

    def test_grayscale_min_max_bounds_survive_reopening(self):
        """Min/max bounds applied to a grayscale band are restored when the builder is shown again."""
        cube = np.linspace(0.0, 1.0, 3 * 5 * 4).reshape(3, 5, 4)
        ds = self.test_model.load_dataset(cube)
        self.test_model.main_window._on_display_bands_change(ds.get_id(), (1,), None, True)

        channel = self.test_model.get_stretch_builder()._channel_widgets[0]
        full = channel.get_min_max_bounds()
        self.test_model.set_channel_stretch_min_max(i=0, stretch_min=0.4, stretch_max=0.6)
        applied = channel.get_min_max_bounds()
        self.assertNotEqual(applied, full)

        self.test_model.get_stretch_builder()

        self.assertEqual(channel.get_min_max_bounds(), applied)

    def test_apply_min_max_bounds_while_linked(self):
        """Test normalization with min/max bounds when link state is enabled.

        Ensures that bounds applied to one channel are propagated to others,
        and normalized values are consistent across channels.
        """
        np_impl = np.array(
            [
                [
                    [0.0, 0.0, 0.0, 0.0],
                    [0.25, 0.25, 0.25, 0.25],
                    [0.5, 0.5, 0.5, 0.5],
                    [0.75, 0.75, 0.75, 0.75],
                    [1.0, 1.0, 1.0, 1.0],
                ],
                [
                    [0.0, 0.0, 0.0, 0.0],
                    [0.25, 0.25, 0.25, 0.25],
                    [0.5, 0.5, 0.5, 0.5],
                    [0.75, 0.75, 0.75, 0.75],
                    [1.0, 1.0, 1.0, 1.0],
                ],
                [
                    [0.0, 0.0, 0.0, 0.0],
                    [0.25, 0.25, 0.25, 0.25],
                    [0.5, 0.5, 0.5, 0.5],
                    [0.75, 0.75, 0.75, 0.75],
                    [1.0, 1.0, 1.0, 1.0],
                ],
            ]
        )

        expected_norm_data = np.array(
            [
                [np.nan, np.nan, np.nan, np.nan],
                [0.0, 0.0, 0.0, 0.0],
                [0.5, 0.5, 0.5, 0.5],
                [1.0, 1.0, 1.0, 1.0],
                [np.nan, np.nan, np.nan, np.nan],
            ]
        )

        self.test_model.load_dataset(np_impl)

        self.test_model.set_stretch_builder_min_max_link_state(True)
        self.test_model.set_channel_stretch_min_max(i=0, stretch_min=0.25, stretch_max=0.75)

        # Each call to get_channel_stretch_norm_data causes the stretch builder to reopen.
        # This helps us test caching.
        norm_data0 = self.test_model.get_channel_stretch_norm_data(i=0)
        norm_data1 = self.test_model.get_channel_stretch_norm_data(i=1)
        norm_data2 = self.test_model.get_channel_stretch_norm_data(i=2)

        close = np.allclose(norm_data0, expected_norm_data)
        self.assertTrue(close)

        close = np.allclose(norm_data1, expected_norm_data)
        self.assertTrue(close)

        close = np.allclose(norm_data2, expected_norm_data)
        self.assertTrue(close)

    def test_save_link_state(self):
        """
        Test persistence of slider and min/max linking states across datasets.

        Verifies that Stretch Builder retains dataset-specific settings when switching
        between datasets and reopening the GUI.
        """
        # Create first array
        rows, cols, channels = 50, 50, 3
        # Create a vertical gradient from 0 to 1: shape (50,1)
        row_values = np.linspace(0, 1, rows).reshape(rows, 1)
        # Tile the values horizontally to get a 50x50 array
        impl = np.tile(row_values, (1, cols))
        # Repeat the 2D array across 3 channels to get a 3x50x50 array
        np_impl = np.repeat(impl[np.newaxis, :, :], channels, axis=0)

        # Create second array
        rows, cols, channels = 50, 50, 3
        # Create 49 linearly spaced values from 0 to 0.75 and then append a 0
        row_values = np.concatenate((np.linspace(0, 0.75, rows - 5), np.array([0, 0, 0, 0, 0]))).reshape(
            rows, 1
        )
        impl2 = np.tile(row_values, (1, cols))
        np_impl2 = np.repeat(impl2[np.newaxis, :, :], channels, axis=0)

        ds1 = self.test_model.load_dataset(np_impl)

        ds2 = self.test_model.load_dataset(np_impl2)

        # Set dataset2's link state
        self.test_model.set_stretch_builder_min_max_link_state(True)

        self.test_model.close_stretch_builder()

        # Set dataset 1's link state
        self.test_model.set_main_view_rv((0, 0), ds1.get_id())

        self.test_model.set_stretch_builder_slider_link_state(True)

        self.test_model.close_stretch_builder()

        # Now we make sure the stretch builder saved the state for ds2
        self.test_model.set_main_view_rv((0, 0), ds2.get_id())

        link_slider_state = self.test_model.get_stretch_builder_slider_link_state()
        link_min_max_state = self.test_model.get_stretch_builder_min_max_link_state()

        self.assertTrue(not link_slider_state)
        self.assertTrue(link_min_max_state)

        # Now we make sure the stretch builder saved the state for ds1
        self.test_model.set_main_view_rv((0, 0), ds1.get_id())

        link_slider_state = self.test_model.get_stretch_builder_slider_link_state()
        link_min_max_state = self.test_model.get_stretch_builder_min_max_link_state()

        self.assertTrue(link_slider_state)
        self.assertTrue(not link_min_max_state)

    def test_stretch_low_high_ledit(self):
        """Test behavior of setting stretch low/high values using line edits.

        Ensures all raster views (main, zoom, context) render identically after setting
        low/high bounds via text fields.
        """
        np_impl = np.array(
            [
                [
                    [0.0, 0.0, 0.0, 0.0],
                    [0.25, 0.25, 0.25, 0.25],
                    [0.5, 0.5, 0.5, 0.5],
                    [0.75, 0.75, 0.75, 0.75],
                    [1.0, 1.0, 1.0, 1.0],
                ],
                [
                    [0.0, 0.0, 0.0, 0.0],
                    [0.25, 0.25, 0.25, 0.25],
                    [0.5, 0.5, 0.5, 0.5],
                    [0.75, 0.75, 0.75, 0.75],
                    [1.0, 1.0, 1.0, 1.0],
                ],
                [
                    [0.0, 0.0, 0.0, 0.0],
                    [0.25, 0.25, 0.25, 0.25],
                    [0.5, 0.5, 0.5, 0.5],
                    [0.75, 0.75, 0.75, 0.75],
                    [1.0, 1.0, 1.0, 1.0],
                ],
            ]
        )

        expected_norm_data = np.array(
            [
                [4278190080, 4278190080, 4278190080, 4278190080],
                [4282335039, 4282335039, 4282335039, 4282335039],
                [4286545791, 4286545791, 4286545791, 4286545791],
                [4290756543, 4290756543, 4290756543, 4290756543],
                [4294967295, 4294967295, 4294967295, 4294967295],
            ]
        )

        self.test_model.load_dataset(np_impl)

        self.test_model.set_stretch_builder_min_max_link_state(True)
        self.test_model.set_stretch_low_ledit(0, 0.25)
        self.test_model.set_stretch_high_ledit(0, 0.75)

        main_view_rv_img_data = self.test_model.get_main_view_rv_image_data()
        zoom_pane_rv_img_data = self.test_model.get_zoom_pane_image_data()
        context_pane_rv_img_data = self.test_model.get_context_pane_image_data()

        close = np.allclose(main_view_rv_img_data, expected_norm_data)
        self.assertTrue(close)

        close = np.allclose(zoom_pane_rv_img_data, expected_norm_data)
        self.assertTrue(close)

        close = np.allclose(context_pane_rv_img_data, expected_norm_data)
        self.assertTrue(close)

    def _load_rgb_with_red_band(self, band0, ignore_value=None):
        """Loads a random RGB, whose red band is band0 unless that is None,
        with the data ignore value ignore_value, and shows it in the main view.
        The green and blue bands do not depend on band0."""
        arr = np.random.default_rng(0).normal(0, 1, (3, 40, 40)).astype(np.float32)
        if band0 is not None:
            arr[0] = band0
        dataset = self.test_model.load_dataset(arr)
        dataset.set_data_ignore_value(ignore_value)
        self.test_model.set_main_view_rv((0, 0), dataset.get_id())

    @staticmethod
    def _green_blue(image):
        image = np.asarray(image)
        return np.stack([(image >> 8) & 0xFF, image & 0xFF])

    def _run_linear_round_trip(self, band0, ignore_value=None):
        """Full -> 2.5% linear -> reopen the builder -> full, on an RGB whose
        red band is band0.  Returns the images, whether the red channel's
        stretch controls were enabled under the linear stretch, and the
        exceptions raised from Qt slots on the way."""
        raised = []
        hook = sys.excepthook
        sys.excepthook = lambda *exc: raised.append(exc[1])
        try:
            self._load_rgb_with_red_band(band0, ignore_value)
            self.test_model.click_stretch_full_linear()
            full = self.test_model.get_main_view_rv_image_data().copy()
            self.test_model.click_stretch_linear_2_5()
            stretches = self.test_model.get_stretch_builder().get_stretches()
            linear = self.test_model.get_main_view_rv_image_data().copy()
            channel = self.test_model.get_channel_stretch(0)
            controls_enabled = channel._ui.slider_stretch_low.isEnabled()
            self.test_model.click_stretch_full_linear()
            back = self.test_model.get_main_view_rv_image_data().copy()
        finally:
            sys.excepthook = hook
        return full, linear, back, stretches, channel, controls_enabled, raised

    def _assert_rangeless_red_band_is_left_unstretched(self, band0, ignore_value=None):
        full, linear, back, stretches, channel, enabled, raised = self._run_linear_round_trip(
            band0, ignore_value
        )

        self.assertEqual(raised, [])
        self.assertEqual((stretches[0].lower(), stretches[0].upper()), (0.0, 1.0))
        self.assertFalse(enabled)
        self.assertFalse(channel._ui.lineedit_stretch_high.isEnabled())
        np.testing.assert_array_equal((np.asarray(linear) >> 16) & 0xFF, (np.asarray(full) >> 16) & 0xFF)
        self.assertFalse(np.array_equal(linear, full))
        np.testing.assert_array_equal(back, full)

        # Green and blue are stretched as they are beside a red band with a range.
        _, reference, *_ = self._run_linear_round_trip(None)
        np.testing.assert_array_equal(self._green_blue(linear), self._green_blue(reference))

    def test_linear_stretch_with_constant_band(self):
        self._assert_rangeless_red_band_is_left_unstretched(3.0)

    def test_linear_stretch_with_all_nan_band(self):
        self._assert_rangeless_red_band_is_left_unstretched(np.nan)

    def test_linear_stretch_with_all_inf_band(self):
        self._assert_rangeless_red_band_is_left_unstretched(np.inf)

    def test_linear_stretch_with_all_data_ignore_band(self):
        """A band that is all data ignore value is fully masked, so it has no
        stretch range either."""
        self._assert_rangeless_red_band_is_left_unstretched(-9999.0, ignore_value=-9999.0)

    def test_bounds_controls_of_a_constant_band_are_disabled(self):
        """Apply Bounds and Reset Bounds on a band with no stretch range would
        set an empty [min, max]; the controls are disabled instead."""
        arr = np.random.default_rng(0).normal(0, 1, (3, 10, 10)).astype(np.float32)
        arr[0] = 3.0
        self.test_model.load_dataset(arr)
        self.test_model.click_stretch_linear()
        constant, ranged = self.test_model.get_channel_stretch(0), self.test_model.get_channel_stretch(1)

        raised = []
        hook = sys.excepthook
        sys.excepthook = lambda *exc: raised.append(exc[1])
        try:
            constant._ui.button_apply_bounds.click()
            constant._ui.button_reset_bounds.click()
        finally:
            sys.excepthook = hook

        self.assertEqual(raised, [])
        for widget in (
            constant._ui.button_apply_bounds,
            constant._ui.button_reset_bounds,
            constant._ui.lineedit_min_bound,
            constant._ui.lineedit_max_bound,
        ):
            self.assertFalse(widget.isEnabled())
        self.assertTrue(ranged._ui.button_apply_bounds.isEnabled())
        self.assertEqual(constant.get_min_max_bounds(), (3.0, 3.0))

    def _equalize_with_red_band(self, band0, ignore_value=None):
        """Full -> equalize on an RGB whose red band is band0.  Returns the two
        images, the red channel's stretch and the exceptions raised from Qt
        slots on the way."""
        raised = []
        hook = sys.excepthook
        sys.excepthook = lambda *exc: raised.append(exc[1])
        try:
            self._load_rgb_with_red_band(band0, ignore_value)
            self.test_model.click_stretch_full_linear()
            full = self.test_model.get_main_view_rv_image_data().copy()
            self.test_model.click_stretch_hist_equalize()
            equalized = self.test_model.get_main_view_rv_image_data().copy()
            stretch = self.test_model.get_stretch_builder().get_stretches()[0]
        finally:
            sys.excepthook = hook
        return full, equalized, stretch, raised

    def _assert_equalize_leaves_red_band_unstretched(self, band0, ignore_value=None):
        full, equalized, stretch, raised = self._equalize_with_red_band(band0, ignore_value)

        self.assertEqual(raised, [])
        # An equalize stretch, so reopening the builder still selects Equalize.
        self.assertIsInstance(stretch, (StretchHistEqualize, StretchHistEqualizeUsingNumba))
        probe = np.array([0.0, 0.25, 1.0], dtype=np.float32)
        stretch.apply(probe)
        np.testing.assert_array_equal(probe, [0.0, 0.25, 1.0])
        np.testing.assert_array_equal((np.asarray(equalized) >> 16) & 0xFF, (np.asarray(full) >> 16) & 0xFF)
        self.assertFalse(np.array_equal(equalized, full))

        _, reference, _, _ = self._equalize_with_red_band(None)
        np.testing.assert_array_equal(self._green_blue(equalized), self._green_blue(reference))

    def test_equalize_stretch_with_constant_band(self):
        self._assert_equalize_leaves_red_band_unstretched(3.0)

    def test_equalize_stretch_with_all_nan_band(self):
        self._assert_equalize_leaves_red_band_unstretched(np.nan)

    def test_equalize_stretch_with_all_inf_band(self):
        self._assert_equalize_leaves_red_band_unstretched(np.inf)

    def test_equalize_stretch_with_all_data_ignore_band(self):
        self._assert_equalize_leaves_red_band_unstretched(-9999.0, ignore_value=-9999.0)

    def test_linear_stretch_with_inf_dominated_band(self):
        """A band that is mostly +/-inf stretches over its finite values."""
        band0 = np.full((40, 40), np.inf, dtype=np.float32)
        band0[::2] = -np.inf
        band0[1:20:2] = np.linspace(2.0, 7.0, 400).reshape(10, 40)
        full, linear, back, stretches, channel, enabled, raised = self._run_linear_round_trip(band0)

        self.assertEqual(raised, [])
        self.assertEqual(channel.get_band_min_max(), (2.0, 7.0))
        self.assertTrue(enabled)
        self.assertGreater(stretches[0].lower(), 0.0)
        self.assertLess(stretches[0].upper(), 1.0)
        np.testing.assert_array_equal(back, full)

    def test_stretch_low_ledit_accepts_the_displayed_minimum_and_errors_once(self):
        """Issue #115: the bound fields show 6 decimals, so the band minimum
        0.0075532314... is shown as 0.007553, which is below it.  Entering the
        shown value selects the minimum; entering a value really below it
        reports the error once, not once per key press and release."""
        band_min = 0.0075532314367592335
        self.test_model.load_dataset(np.linspace(band_min, 0.5, 3 * 5 * 4).reshape(3, 5, 4))
        self.test_model.set_stretch_builder_min_max_link_state(True)
        self.test_model.click_stretch_linear()
        channel = self.test_model.get_channel_stretch(0)
        shown_min = channel._ui.lineedit_min_bound.text()
        self.assertLess(float(shown_min), band_min)

        errors = []
        with mock.patch.object(
            stretch_builder.QMessageBox, "critical", side_effect=lambda *a, **k: errors.append(a[2])
        ):
            self.test_model.set_stretch_low_ledit(0, 0.1)
            self.assertGreater(channel.get_stretch_low(), 0.0)
            self.test_model.set_stretch_low_ledit(0, shown_min)
            self.assertEqual(errors, [])
            self.assertEqual(channel.get_stretch_low(), 0.0)
            self.assertEqual(channel.get_band_stretch_bounds()[0], band_min)

            self.test_model.set_stretch_low_ledit(0, 0.007)
            self.assertEqual(errors, ["Stretch Low value can not be less than the minimum bound"])

    def test_apply_bounds_reports_an_invalid_bound_and_keeps_the_bounds(self):
        """Apply with Minimum >= Maximum, or a bound that is not a finite
        number, reports the error once and leaves the bounds as they were."""
        self.test_model.load_dataset(np.linspace(0.0, 1.0, 3 * 5 * 4).reshape(3, 5, 4))
        self.test_model.click_stretch_linear()
        channel = self.test_model.get_channel_stretch(0)
        bounds = channel.get_min_max_bounds()
        changed = []
        channel.min_max_changed.connect(lambda *args: changed.append(args))

        cases = [
            (("0.2", "0.1"), "Minimum value must be less than the Maximum value"),
            (("0.2", "0.2"), "Minimum value must be less than the Maximum value"),
            (("abc", "0.1"), "Minimum is not a finite number"),
            (("0.0", "nan"), "Maximum is not a finite number"),
        ]
        raised = []
        hook = sys.excepthook
        sys.excepthook = lambda *exc: raised.append(exc[1])
        try:
            for (min_text, max_text), message in cases:
                errors = []
                channel._ui.lineedit_min_bound.setText(min_text)
                channel._ui.lineedit_max_bound.setText(max_text)
                with mock.patch.object(
                    stretch_builder.QMessageBox, "critical", side_effect=lambda *a, **k: errors.append(a[2])
                ):
                    channel._ui.button_apply_bounds.click()
                self.assertEqual(errors, [message])
                self.assertEqual(channel.get_min_max_bounds(), bounds)
        finally:
            sys.excepthook = hook

        self.assertEqual(raised, [])
        self.assertEqual(changed, [])

    def test_stretch_ledits_apply_on_focus_out_once(self):
        """Issue #95: leaving a Stretch Low/High field by Tab or a click
        applies its value, and leaving it after Enter does not apply again."""
        self.test_model.load_dataset(np.linspace(0.0, 1.0, 3 * 5 * 4).reshape(3, 5, 4))
        self.test_model.click_stretch_linear()
        channel = self.test_model.get_channel_stretch(0)
        band_min, band_max = channel.get_band_min_max()
        applied = []
        channel.stretch_low_changed.connect(lambda _, value: applied.append(("low", value)))
        channel.stretch_high_changed.connect(lambda _, value: applied.append(("high", value)))

        def leave(ledit):
            QApplication.sendEvent(ledit, QFocusEvent(QEvent.FocusOut, Qt.TabFocusReason))

        def type_value(ledit, fraction):
            ledit.clear()
            QTest.keyClicks(ledit, f"{band_min + fraction * (band_max - band_min):.6f}")

        # The sliders have 200 steps, and a typed value lands on the nearest
        # one:  0.2534 and 0.7534 are 50.68 and 150.68 steps, so they round up
        # to steps 51 and 151 where truncating would give 50 and 150.
        type_value(channel._ui.lineedit_stretch_low, 0.2534)
        leave(channel._ui.lineedit_stretch_low)
        type_value(channel._ui.lineedit_stretch_high, 0.7534)
        leave(channel._ui.lineedit_stretch_high)
        self.assertEqual(channel.get_stretch_low(), 51 / 200)
        self.assertEqual(channel.get_stretch_high(), 151 / 200)

        type_value(channel._ui.lineedit_stretch_low, 0.5)
        QTest.keyClick(channel._ui.lineedit_stretch_low, Qt.Key_Enter)
        self.assertEqual(channel.get_stretch_low(), 0.5)
        count = len(applied)
        leave(channel._ui.lineedit_stretch_low)
        self.assertEqual(len(applied), count)

    def test_removed_dataset_is_released_by_the_stretch_builder(self):
        """A dataset the stretch builder was opened on is garbage-collected
        once it is removed, without opening the builder on another dataset."""
        dataset = self.test_model.load_dataset(np.random.default_rng(0).normal(0, 1, (3, 20, 20)))
        self.test_model.click_stretch_linear()
        self.test_model.close_stretch_builder()
        dataset_ref = weakref.ref(dataset)
        ds_id = dataset.get_id()
        del dataset

        self.test_model.app_state.remove_dataset(ds_id)
        self.test_model.run()
        gc.collect()

        self.assertIsNone(dataset_ref())

    def test_removed_dataset_is_released_by_hidden_channels(self):
        """After the builder moves from an RGB dataset to a grayscale one, its
        hidden green and blue channels release the RGB dataset when it is
        removed."""
        rgb = self.test_model.load_dataset(np.random.default_rng(0).normal(0, 1, (3, 20, 20)))
        self.test_model.click_stretch_linear()
        self.test_model.close_stretch_builder()
        gray = self.test_model.load_dataset(np.random.default_rng(1).normal(0, 1, (1, 20, 20)))
        self.test_model.set_main_view_rv((0, 0), gray.get_id())
        self.test_model.click_stretch_linear()
        self.test_model.close_stretch_builder()
        dataset_ref = weakref.ref(rgb)
        ds_id = rgb.get_id()
        del rgb

        self.test_model.app_state.remove_dataset(ds_id)
        self.test_model.run()
        gc.collect()

        self.assertIsNone(dataset_ref())
        self.assertEqual(self.test_model.get_channel_stretch(0).get_dataset_id(), gray.get_id())

    def test_removing_another_dataset_keeps_the_stretch_builder(self):
        """Removing a dataset the stretch builder is not showing leaves it open
        on the dataset it is showing."""
        shown = self.test_model.load_dataset(np.random.default_rng(0).normal(0, 1, (3, 20, 20)))
        other = self.test_model.load_dataset(np.random.default_rng(1).normal(0, 1, (3, 20, 20)))
        self.test_model.set_main_view_rv((0, 0), shown.get_id())
        builder = self.test_model.get_stretch_builder()

        self.test_model.app_state.remove_dataset(other.get_id())
        # Not test_model.run(): its QApplication.quit() closes every top-level
        # window, the builder included.
        self.test_model.app.processEvents()

        self.assertTrue(builder.isVisible())
        self.assertIs(builder._dataset, shown)
        self.assertEqual(self.test_model.get_channel_stretch(0).get_dataset_id(), shown.get_id())

    def test_stretch_low_high_slider(self):
        """Test behavior of setting stretch low/high values using sliders.

        Ensures all raster views (main, zoom, context) render identically after setting
        low/high bounds via slider interactions.
        """
        np_impl = np.array(
            [
                [
                    [0.0, 0.0, 0.0, 0.0],
                    [0.25, 0.25, 0.25, 0.25],
                    [0.5, 0.5, 0.5, 0.5],
                    [0.75, 0.75, 0.75, 0.75],
                    [1.0, 1.0, 1.0, 1.0],
                ],
                [
                    [0.0, 0.0, 0.0, 0.0],
                    [0.25, 0.25, 0.25, 0.25],
                    [0.5, 0.5, 0.5, 0.5],
                    [0.75, 0.75, 0.75, 0.75],
                    [1.0, 1.0, 1.0, 1.0],
                ],
                [
                    [0.0, 0.0, 0.0, 0.0],
                    [0.25, 0.25, 0.25, 0.25],
                    [0.5, 0.5, 0.5, 0.5],
                    [0.75, 0.75, 0.75, 0.75],
                    [1.0, 1.0, 1.0, 1.0],
                ],
            ]
        )

        expected_norm_data = np.array(
            [
                [4278190080, 4278190080, 4278190080, 4278190080],
                [4282335039, 4282335039, 4282335039, 4282335039],
                [4286545791, 4286545791, 4286545791, 4286545791],
                [4290756543, 4290756543, 4290756543, 4290756543],
                [4294967295, 4294967295, 4294967295, 4294967295],
            ]
        )

        self.test_model.load_dataset(np_impl)

        self.test_model.set_stretch_builder_min_max_link_state(True)
        self.test_model.set_stretch_low_slider(0, 0.25)
        self.test_model.set_stretch_high_slider(0, 0.75)

        main_view_rv_img_data = self.test_model.get_main_view_rv_image_data()
        zoom_pane_rv_img_data = self.test_model.get_zoom_pane_image_data()
        context_pane_rv_img_data = self.test_model.get_context_pane_image_data()

        close = np.allclose(main_view_rv_img_data, expected_norm_data)
        self.assertTrue(close)

        close = np.allclose(zoom_pane_rv_img_data, expected_norm_data)
        self.assertTrue(close)

        close = np.allclose(context_pane_rv_img_data, expected_norm_data)
        self.assertTrue(close)

    def test_normalize_array(self):
        """Test array normalization with different min and max values.

        Asserts that an array is scaled correctly to the [0, 1] range.
        """
        arr = np.array([[1, 2, 3], [1, 2, 3], [1, 2, 3]])
        minval = 1
        maxval = 3
        expected = np.array([[0.0, 0.5, 1.0], [0.0, 0.5, 1.0], [0.0, 0.5, 1.0]], dtype=np.float32)
        result = normalize_ndarray_numba(arr, minval, maxval)
        np.testing.assert_array_almost_equal(result, expected)

    def test_normalize_array_same_min_max(self):
        """Test normalization behavior when min and max are equal.

        Ensures the normalized output is a zero-filled array when no dynamic range is present.
        """
        arr = np.array([[3, 3, 3], [3, 3, 3], [3, 3, 3]])
        minval = 3
        maxval = 3
        expected = np.zeros_like(arr, dtype=np.float32)
        result = normalize_ndarray_numba(arr, minval, maxval)
        np.testing.assert_array_almost_equal(result, expected)

    def test_make_channel_img_none_none(self):
        """Test rendering of a channel image with no stretch or conditioner.

        Asserts that pixel intensities are linearly scaled to 8-bit without any modification.
        """
        arr = np.array(
            [
                [0.0, 0.25, 0.5, 0.75, 1.0],
                [0.0, 0.25, 0.5, 0.75, 1.0],
                [0.0, 0.25, 0.5, 0.75, 1.0],
            ]
        )
        expected = np.array([[0, 63, 127, 191, 255], [0, 63, 127, 191, 255], [0, 63, 127, 191, 255]])
        result = make_channel_image_numba(arr, stretch1=None, stretch2=None)
        np.testing.assert_array_almost_equal(result, expected)

    def test_make_channel_img_linear_none(self):
        """Test rendering with linear stretch only.

        Verifies that a linear stretch is applied before scaling the image to 8-bit.
        """
        arr = np.array(
            [
                [0.0, 0.25, 0.5, 0.75, 1.0],
                [0.0, 0.25, 0.5, 0.75, 1.0],
                [0.0, 0.25, 0.5, 0.75, 1.0],
            ]
        )
        expected = np.array(
            [[0, 0, 127, 255, 255], [0, 0, 127, 255, 255], [0, 0, 127, 255, 255]],
            dtype=np.uint8,
        )

        linear = StretchLinearUsingNumba(0.25, 0.75)
        result = make_channel_image_numba(arr, stretch1=linear, stretch2=None)
        np.testing.assert_array_almost_equal(result, expected)

    def test_make_channel_img_equalize_none(self):
        """Test rendering with histogram equalization only.

        Applies histogram equalization and verifies output scaling to 8-bit.
        """
        arr = np.array(
            [
                [0.0, 0.25, 0.5, 0.75, 1.0],
                [0.0, 0.25, 0.5, 0.75, 1.0],
                [0.0, 0.25, 0.5, 0.75, 1.0],
            ]
        )

        edges = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])

        bins = np.array([3, 3, 3, 3, 3])

        stretch1 = StretchHistEqualizeUsingNumba(bins, edges)

        expected = np.array(
            [
                [51, 114, 178, 242, 255],
                [51, 114, 178, 242, 255],
                [51, 114, 178, 242, 255],
            ],
            dtype=np.uint8,
        )

        result = make_channel_image_numba(arr, stretch1=stretch1, stretch2=None)
        np.testing.assert_array_almost_equal(result, expected)

    def test_make_channel_img_none_sqrt(self):
        """Test rendering with square root conditioner only.

        Verifies the output reflects a square root curve applied to linear data.
        """
        arr = np.array(
            [
                [0.0, 0.25, 0.5, 0.75, 1.0],
                [0.0, 0.25, 0.5, 0.75, 1.0],
                [0.0, 0.25, 0.5, 0.75, 1.0],
            ]
        )
        stretch2 = StretchSquareRootUsingNumba()
        expected = np.array(
            [[0, 127, 180, 220, 255], [0, 127, 180, 220, 255], [0, 127, 180, 220, 255]],
            dtype=np.uint8,
        )

        result = make_channel_image_numba(arr, stretch1=None, stretch2=stretch2)
        np.testing.assert_array_almost_equal(result, expected)

    def test_make_channel_img_linear_sqrt(self):
        """Test rendering with both linear stretch and square root conditioner.

        Ensures the combined transformation produces the expected 8-bit image.
        """
        arr = np.array(
            [
                [0.0, 0.25, 0.5, 0.75, 1.0],
                [0.0, 0.25, 0.5, 0.75, 1.0],
                [0.0, 0.25, 0.5, 0.75, 1.0],
            ]
        )
        stretch1 = StretchLinearUsingNumba(0.25, 0.75)
        stretch2 = StretchSquareRootUsingNumba()
        expected = np.array(
            [[0, 0, 180, 255, 255], [0, 0, 180, 255, 255], [0, 0, 180, 255, 255]],
            dtype=np.uint8,
        )

        result = make_channel_image_numba(arr, stretch1=stretch1, stretch2=stretch2)
        np.testing.assert_array_almost_equal(result, expected)

    def test_make_channel_img_equalize_sqrt(self):
        """Test rendering with histogram equalization and square root conditioner.

        Asserts the image is first equalized and then conditioned before conversion.
        """
        arr = np.array(
            [
                [0.0, 0.25, 0.5, 0.75, 1.0],
                [0.0, 0.25, 0.5, 0.75, 1.0],
                [0.0, 0.25, 0.5, 0.75, 1.0],
            ]
        )
        edges = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        bins = np.array([3, 3, 3, 3, 3])
        stretch1 = StretchHistEqualizeUsingNumba(bins, edges)
        stretch2 = StretchSquareRootUsingNumba()
        expected = np.array(
            [
                [114, 171, 213, 248, 255],
                [114, 171, 213, 248, 255],
                [114, 171, 213, 248, 255],
            ],
            dtype=np.uint8,
        )

        result = make_channel_image_numba(arr, stretch1=stretch1, stretch2=stretch2)
        np.testing.assert_array_almost_equal(result, expected)

    def test_make_channel_img_none_log(self):
        """Test rendering with log2 conditioner only.

        Verifies that logarithmic contrast enhancement is correctly applied.
        """
        arr = np.array(
            [
                [0.0, 0.25, 0.5, 0.75, 1.0],
                [0.0, 0.25, 0.5, 0.75, 1.0],
                [0.0, 0.25, 0.5, 0.75, 1.0],
            ]
        )
        stretch2 = StretchLog2UsingNumba()
        expected = np.array(
            [[0, 82, 149, 205, 255], [0, 82, 149, 205, 255], [0, 82, 149, 205, 255]],
            dtype=np.uint8,
        )

        result = make_channel_image_numba(arr, stretch1=None, stretch2=stretch2)
        np.testing.assert_array_almost_equal(result, expected)

    def test_make_channel_img_linear_log(self):
        """Test rendering with linear stretch and log2 conditioner.

        Ensures combined linear-logarithmic transformation produces the expected image.
        """
        arr = np.array(
            [
                [0.0, 0.25, 0.5, 0.75, 1.0],
                [0.0, 0.25, 0.5, 0.75, 1.0],
                [0.0, 0.25, 0.5, 0.75, 1.0],
            ]
        )
        stretch1 = StretchLinearUsingNumba(0.25, 0.75)
        stretch2 = StretchLog2UsingNumba()
        expected = np.array(
            [[0, 0, 149, 255, 255], [0, 0, 149, 255, 255], [0, 0, 149, 255, 255]],
            dtype=np.uint8,
        )

        result = make_channel_image_numba(arr, stretch1=stretch1, stretch2=stretch2)
        np.testing.assert_array_almost_equal(result, expected)

    def test_make_channel_img_equalize_log(self):
        """Test rendering with histogram equalization and log2 conditioner.

        Applies both transformations and checks final image pixel values.
        """
        arr = np.array(
            [
                [0.0, 0.25, 0.5, 0.75, 1.0],
                [0.0, 0.25, 0.5, 0.75, 1.0],
                [0.0, 0.25, 0.5, 0.75, 1.0],
            ]
        )
        edges = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        bins = np.array([3, 3, 3, 3, 3])
        stretch1 = StretchHistEqualizeUsingNumba(bins, edges)
        stretch2 = StretchLog2UsingNumba()
        expected = np.array(
            [
                [67, 136, 195, 245, 255],
                [67, 136, 195, 245, 255],
                [67, 136, 195, 245, 255],
            ],
            dtype=np.uint8,
        )

        result = make_channel_image_numba(arr, stretch1=stretch1, stretch2=stretch2)
        np.testing.assert_array_almost_equal(result, expected)

    def test_make_rgb_image(self):
        """Test RGB image composition from three input channels.

        Asserts that RGB pixel values are correctly packed into 32-bit integers.
        """
        ch1 = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        ch2 = np.array([[11, 12, 13], [14, 15, 16], [17, 18, 19]])
        ch3 = np.array([[21, 22, 23], [24, 25, 26], [27, 28, 29]])

        expected = np.array(
            [
                [4278258453, 4278324246, 4278390039],
                [4278455832, 4278521625, 4278587418],
                [4278653211, 4278719004, 4278784797],
            ]
        )

        result = make_rgb_image_numba(ch1, ch2, ch3)
        np.testing.assert_array_almost_equal(result, expected)

    def test_make_grayscale_image(self):
        """Test grayscale image generation with a colormap.

        Verifies that a colormap (e.g., cividis) is correctly applied to grayscale input.
        """
        ch1 = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.uint8)
        expected = np.array(
            [
                [4278199119, 4278199120, 4278199378],
                [4278199636, 4278199893, 4278199895],
                [4278200153, 4278200411, 4278200412],
            ]
        )
        result = make_grayscale_image(ch1, colormap="cividis")
        np.testing.assert_array_almost_equal(result, expected)


"""
Code to make sure tests work as desired. Feel free to change to your needs.
"""
if __name__ == "__main__":
    test_model = WiserTestModel(use_gui=True)
    # test = TestStretchBuilderGUI()
    # test.test_open_stretch_builder_gui()
    # test.test_stretch_builder_histogram_gui()

    np_impl = np.array(
        [
            [
                [0.0, 0.0, 0.0, 0.0],
                [0.25, 0.25, 0.25, 0.25],
                [0.5, 0.5, 0.5, 0.5],
                [0.75, 0.75, 0.75, 0.75],
                [1.0, 1.0, 1.0, 1.0],
            ],
            [
                [0.0, 0.0, 0.0, 0.0],
                [0.25, 0.25, 0.25, 0.25],
                [0.5, 0.5, 0.5, 0.5],
                [0.75, 0.75, 0.75, 0.75],
                [1.0, 1.0, 1.0, 1.0],
            ],
            [
                [0.0, 0.0, 0.0, 0.0],
                [0.25, 0.25, 0.25, 0.25],
                [0.5, 0.5, 0.5, 0.5],
                [0.75, 0.75, 0.75, 0.75],
                [1.0, 1.0, 1.0, 1.0],
            ],
        ]
    )

    expected_norm_data = np.array(
        [
            [np.nan, np.nan, np.nan, np.nan],
            [0.0, 0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5, 0.5],
            [1.0, 1.0, 1.0, 1.0],
            [np.nan, np.nan, np.nan, np.nan],
        ]
    )

    test_model.load_dataset(np_impl)

    test_model.set_stretch_builder_min_max_link_state(True)
    test_model.set_stretch_low_slider(0, 0.25)
    test_model.set_stretch_high_slider(0, 0.75)

    main_view_rv_img_data = test_model.get_main_view_rv_image_data()
    zoom_pane_rv_img_data = test_model.get_zoom_pane_image_data()
    context_pane_rv_img_data = test_model.get_context_pane_image_data()

    test_model.app.exec_()
