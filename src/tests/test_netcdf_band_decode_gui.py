"""GUI test for #343: displaying and stretching an EMIT netCDF decodes each band once.

A full EMIT granule spends seconds decompressing every band read, and the three
panes and the Stretch Builder each read the display bands again.  Opening the
dataset, opening the Stretch Builder and applying a 2.5% linear stretch must
decode each RGB band exactly once.
"""

import os
import unittest
from unittest import mock

import tests.context  # noqa: F401 -- adds src/ to sys.path

from PySide6.QtWidgets import QApplication

from wiser.raster.dataset_impl import NetCDF_GDALRasterDataImpl

from test_utils.test_model import WiserTestModel

EMIT_SUBSET = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "test_utils",
    "test_datasets",
    "EMIT_L2A_RFL_001_20260821T180123_2623312_016_subset_aid0000.nc",
)


class TestNetCDFBandDecodeCount(unittest.TestCase):
    def setUp(self):
        self.test_model = WiserTestModel()

    def tearDown(self):
        self.test_model.close_app()
        del self.test_model

    def test_display_and_stretch_decode_each_rgb_band_once(self):
        decoded = []
        read_ortho = NetCDF_GDALRasterDataImpl._read_ortho

        def counting(impl, x, y, dx, dy, band_list):
            decoded.append(tuple(band_list))
            return read_ortho(impl, x, y, dx, dy, band_list)

        with mock.patch.object(NetCDF_GDALRasterDataImpl, "_read_ortho", counting):
            dataset = self.test_model.raster_data_loader.load_from_file(
                path=EMIT_SUBSET, data_cache=self.test_model.data_cache, interactive=False
            )[0]
            self.test_model.app_state.add_dataset(dataset)
            QApplication.processEvents()
            self.test_model.get_stretch_builder()
            QApplication.processEvents()
            self.test_model.click_stretch_linear_2_5()
            QApplication.processEvents()

        bands = self.test_model.get_main_view_rv().get_display_bands()
        self.assertEqual(len(bands), 3)
        self.assertEqual(sorted(decoded), sorted((b,) for b in bands))


if __name__ == "__main__":
    unittest.main()
