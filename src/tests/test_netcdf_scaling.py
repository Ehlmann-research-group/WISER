"""Regression tests: netCDF ``scale_factor`` / ``add_offset`` must reach the reader.

A netCDF variable may store integer counts alongside the linear transform that
turns them into physical units.  PACE OCI L2 does exactly this: ``Rrs`` is
``int16`` with ``scale_factor = 2e-06`` and ``add_offset = 0.05``, so a stored
-10933 means 0.028134 sr^-1.  Reading the stored value and calling it
reflectance is wrong by four orders of magnitude, and wrong in a way nothing
reports.

The fill value is the trap.  It is stored in the same integer space, so scaling
it along with the data turns -32767 into -0.015534 -- a number that sits inside
the physical range of the variable and would be indistinguishable from a real
measurement.  The data-ignore value has to move with the data.

The dtype is the second trap.  Once reads return physical floats, the element
type the dataset advertises has to move with them:  the export paths ask for it
and cast the read array to it, so a dataset still claiming ``int16`` writes a
cube of zeros.
"""

import math
import os
import shutil
import tempfile
import unittest
from unittest import mock

import netCDF4 as nc
import numpy as np
from osgeo import gdal, osr

import tests.context  # noqa: F401 -- adds src/ to sys.path

from wiser.gui.similarity_transform_dialog import create_translated_dataset
from wiser.raster.dataset import RasterDataSet
from wiser.raster.dataset_impl import GDALRasterDataImpl, NetCDF_GDALRasterDataImpl
from wiser.raster.georef_warp import TRANSFORM_TYPES, build_warp_kwargs, warp_dataset_to_path
from wiser.raster.loader import RasterDataLoader

SCALE = 2.0e-06
OFFSET = 0.05
FILL = -32767

BANDS, ROWS, COLS = 3, 4, 5


class _PackedNetCDFFixture:
    """A synthetic netCDF carrying one packed variable and one unpacked one."""

    def setUp(self):
        self._tmp = tempfile.mkdtemp()
        self.path = os.path.join(self._tmp, "scaled.nc")

        # Stored counts ascending from 0, with one fill pixel in each band.
        self.raw = np.arange(BANDS * ROWS * COLS, dtype="i2").reshape(BANDS, ROWS, COLS)
        self.raw[:, 0, 0] = FILL

        with nc.Dataset(self.path, "w") as ds:
            ds.createDimension("bands", BANDS)
            ds.createDimension("y", ROWS)
            ds.createDimension("x", COLS)

            scaled = ds.createVariable("rrs", "i2", ("bands", "y", "x"), fill_value=np.int16(FILL))
            scaled.scale_factor = SCALE
            scaled.add_offset = OFFSET
            # set_auto_scale(False) so netCDF4 stores the counts verbatim rather
            # than applying the transform on write.
            scaled.set_auto_scale(False)
            scaled[:] = self.raw

            plain = ds.createVariable("plain", "f4", ("bands", "y", "x"), fill_value=False)
            plain[:] = np.full((BANDS, ROWS, COLS), 0.25, dtype="f4")

    def tearDown(self):
        shutil.rmtree(self._tmp, ignore_errors=True)

    def _open(self, variable):
        impls = NetCDF_GDALRasterDataImpl.try_load_file(
            self.path, subdataset_name=variable, interactive=False
        )
        return RasterDataSet(impls[0])

    def _expected(self, band):
        # GDAL presents netCDF rows bottom-up, so the array WISER returns is the
        # stored band flipped in y.
        stored = np.flipud(self.raw[band])
        return stored.astype(np.float32) * np.float32(SCALE) + np.float32(OFFSET)


class TestNetCDFScaling(_PackedNetCDFFixture, unittest.TestCase):
    def test_scaled_variable_returns_physical_values(self):
        ds = self._open("rrs")
        arr = ds.get_band_data(1, filter_data_ignore_value=False)

        self.assertEqual(arr.dtype, np.float32)
        np.testing.assert_allclose(np.asarray(arr), self._expected(1), rtol=1e-6)

    def test_cached_band_reads_back_identically(self):
        impl = self._open("rrs").get_impl()
        first = impl.get_band_data(1)
        second = impl.get_band_data(1)

        self.assertEqual(list(impl._band_cache), [1])
        np.testing.assert_array_equal(second, first)
        np.testing.assert_allclose(second, self._expected(1), rtol=1e-6)

    def test_data_ignore_value_is_reported_in_physical_units(self):
        ds = self._open("rrs")
        expected = float(np.float32(np.float32(FILL) * np.float32(SCALE)) + np.float32(OFFSET))

        self.assertAlmostEqual(ds.get_data_ignore_value(), expected, places=9)
        # The scaled fill lands inside the range of the real data, which is why
        # leaving it unscaled would let it pass as a measurement.
        self.assertGreater(ds.get_data_ignore_value(), -1.0)

    def test_fill_pixel_is_masked_and_real_pixels_are_not(self):
        ds = self._open("rrs")
        arr = ds.get_band_data(1)
        mask = np.ma.getmaskarray(arr)

        self.assertTrue(mask[ROWS - 1, 0])
        self.assertEqual(mask.sum(), 1)

    def test_multiple_band_read_is_scaled(self):
        # This path also used to call the wrong parent method and raise TypeError.
        ds = self._open("rrs")
        cube = ds.get_multiple_band_data([0, 2], filter_data_ignore_value=False)

        self.assertEqual(cube.shape, (2, ROWS, COLS))
        np.testing.assert_allclose(np.asarray(cube[0]), self._expected(0), rtol=1e-6)
        np.testing.assert_allclose(np.asarray(cube[1]), self._expected(2), rtol=1e-6)

    def test_whole_cube_read_is_scaled(self):
        ds = self._open("rrs")
        cube = ds.get_image_data(filter_data_ignore_value=False)

        self.assertEqual(cube.shape, (BANDS, ROWS, COLS))
        for band in range(BANDS):
            np.testing.assert_allclose(np.asarray(cube[band]), self._expected(band), rtol=1e-6)

    def test_cube_subset_read_is_scaled(self):
        ds = self._open("rrs")
        subset = ds.get_image_data_subset(1, 1, 0, 2, 2, 2, filter_data_ignore_value=False)

        for band in range(2):
            np.testing.assert_allclose(np.asarray(subset[band]), self._expected(band)[1:3, 1:3], rtol=1e-6)

    def test_spectrum_at_pixel_is_scaled(self):
        # get_all_bands_at is the spectral-profile path -- the read the spectrum
        # plot and every spectral tool go through.
        ds = self._open("rrs")
        spectrum = ds.get_all_bands_at(0, 0, filter_data_ignore_value=False)

        expected = [self._expected(band)[0, 0] for band in range(BANDS)]
        np.testing.assert_allclose(np.asarray(spectrum), expected, rtol=1e-6)

    def test_spectrum_at_fill_pixel_is_filtered(self):
        # The fill pixel is stored row 0, which GDAL presents as the last row.
        ds = self._open("rrs")
        spectrum = ds.get_all_bands_at(0, ROWS - 1)

        self.assertTrue(all(math.isnan(value) for value in np.asarray(spectrum)))

    def test_rect_read_is_scaled(self):
        ds = self._open("rrs")
        rect = ds.get_all_bands_at_rect(1, 1, 2, 2)

        for band in range(BANDS):
            np.testing.assert_allclose(np.asarray(rect[band]), self._expected(band)[1:3, 1:3], rtol=1e-6)

    def test_sampled_read_is_scaled(self):
        # Resampling makes exact values fragile, but the magnitude is the whole
        # point:  stored counts here run to ~1e4, physical values to ~0.05.
        ds = self._open("rrs")
        arr = ds.sample_band_data(1, 2, filter_data_ignore_value=False)

        self.assertEqual(np.asarray(arr).dtype, np.float32)
        self.assertLess(np.abs(np.asarray(arr)).max(), 1.0)

    def test_elem_type_follows_the_scaled_reads(self):
        # The stored type and the advertised type genuinely differ here, and the
        # advertised one has to describe what the reads return.
        ds = self._open("rrs")

        self.assertEqual(ds.get_impl().gdal_dataset.GetRasterBand(1).DataType, gdal.GDT_Int16)
        self.assertEqual(ds.get_elem_type(), np.dtype(np.float32))
        self.assertEqual(ds.get_band_data(1, filter_data_ignore_value=False).dtype, ds.get_elem_type())

    def test_scaled_dataset_reports_transformed_reads(self):
        self.assertTrue(self._open("rrs").get_impl().reads_are_transformed())
        self.assertFalse(self._open("plain").get_impl().reads_are_transformed())

    def test_unscaled_variable_is_untouched(self):
        ds = self._open("plain")
        arr = ds.get_band_data(0, filter_data_ignore_value=False)

        self.assertEqual(arr.dtype, np.float32)
        np.testing.assert_allclose(np.asarray(arr), 0.25)

    def test_unscaled_variable_reports_its_stored_elem_type(self):
        ds = self._open("plain")
        self.assertEqual(ds.get_elem_type(), np.dtype(np.float32))

    def test_envi_export_round_trips_physical_values(self):
        # The export path asks the dataset for its element type and casts the
        # read array to it.  While that type said int16, this wrote zeros.
        ds = self._open("rrs")
        out_path = os.path.join(self._tmp, "exported.img")

        RasterDataLoader().save_dataset_as(ds, out_path, format="ENVI", config=None)
        reloaded = RasterDataLoader().load_from_file(out_path, interactive=False)[0]

        self.assertEqual(reloaded.get_elem_type(), np.dtype(np.float32))
        np.testing.assert_allclose(
            np.asarray(reloaded.get_band_data(1, filter_data_ignore_value=False)),
            self._expected(1),
            rtol=1e-6,
        )


class TestNetCDFScalingConsumers(_PackedNetCDFFixture, unittest.TestCase):
    """The two call sites that reach past the read methods into ``gdal_dataset``.

    Each hands the backing GDAL dataset to GDAL along with the dataset's
    data-ignore value.  For a packed variable those two disagree -- the backing
    dataset holds counts while the ignore value is physical -- so both guard on
    ``reads_are_transformed()`` and take a per-band array path instead.  Nothing
    but these tests holds that guard in place.
    """

    def test_similarity_translation_writes_physical_values(self):
        ds = self._open("rrs")
        out_path = os.path.join(self._tmp, "translated.tif")

        create_translated_dataset(ds, (0.0, 1.0, 0.0, 0.0, 0.0, 1.0), out_path)

        written = gdal.Open(out_path)
        band = written.GetRasterBand(1)
        # CreateCopy on the backing dataset would write Int16 counts here, with
        # a physical nodata stamped on top of them.
        self.assertEqual(gdal.GetDataTypeName(band.DataType), "Float32")
        self.assertAlmostEqual(band.GetNoDataValue(), ds.get_data_ignore_value(), places=9)

        np.testing.assert_allclose(band.ReadAsArray(), self._expected(0), rtol=1e-6)
        written = None

    def test_warp_writes_physical_values(self):
        ds = self._open("rrs")
        srs = osr.SpatialReference()
        srs.ImportFromEPSG(32611)
        srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        gcps = [
            gdal.GCP(500000.0 + col * 10.0, 4000000.0 - row * 10.0, 0, col, row)
            for col, row in [(0.0, 0.0), (COLS, 0.0), (0.0, ROWS), (COLS, ROWS)]
        ]
        warp_kwargs, _ = build_warp_kwargs(gdal.GRA_NearestNeighbour, TRANSFORM_TYPES.POLY_1, srs)
        out_path = os.path.join(self._tmp, "warped.tif")

        warp_dataset_to_path(ds, gcps, warp_kwargs, srs, out_path)

        written = gdal.Open(out_path)
        band = written.GetRasterBand(1)
        # Translating the backing dataset gives an Int16 VRT, and GDAL rounds
        # the physical nodata to 0 against it:  zero-count pixels drop out as
        # fill while the real fill resamples in as data.
        self.assertEqual(gdal.GetDataTypeName(band.DataType), "Float32")
        self.assertAlmostEqual(band.GetNoDataValue(), ds.get_data_ignore_value(), places=9)

        values = band.ReadAsArray()
        real = values[values != np.float32(band.GetNoDataValue())]
        self.assertGreater(real.size, 0)
        # Every stored count scales into a narrow band around the offset; a
        # count that reached the output unscaled would be orders of magnitude out.
        np.testing.assert_allclose(real, OFFSET, atol=1e-3)
        written = None

    def test_warp_of_a_fitting_variable_takes_the_whole_array_path(self):
        """A packed variable that fits in RAM warps in one pass, not band by band.

        ``warp_dataset_to_path`` picks the whole-array path on ``ratio > 1.0``.
        That test used to be guarded by ``not isinstance(GDALRasterDataImpl)``,
        which held while every GDAL impl was caught by the branch above it --
        but a packed netCDF is a GDAL impl and is now excluded from that branch
        by ``reads_are_transformed()``, so it satisfied neither and fell through
        to the incremental path at every size.
        """
        ds = self._open("rrs")
        srs = osr.SpatialReference()
        srs.ImportFromEPSG(32611)
        srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        gcps = [
            gdal.GCP(500000.0 + col * 10.0, 4000000.0 - row * 10.0, 0, col, row)
            for col, row in [(0.0, 0.0), (COLS, 0.0), (0.0, ROWS), (COLS, ROWS)]
        ]
        warp_kwargs, _ = build_warp_kwargs(gdal.GRA_NearestNeighbour, TRANSFORM_TYPES.POLY_1, srs)
        out_path = os.path.join(self._tmp, "warped_one_pass.tif")

        with mock.patch.object(
            ds, "get_image_data", wraps=ds.get_image_data
        ) as whole_array, mock.patch.object(
            ds, "get_multiple_band_data", wraps=ds.get_multiple_band_data
        ) as per_band:
            warp_dataset_to_path(ds, gcps, warp_kwargs, srs, out_path)

        self.assertEqual(whole_array.call_count, 1)
        self.assertEqual(per_band.call_count, 0)


class TestNetCDFScalingContract(unittest.TestCase):
    """The open-time checks on a packed variable, driven without a real file."""

    class _Band:
        def __init__(self, scale, offset):
            self._scale, self._offset = scale, offset

        def GetScale(self):
            return self._scale

        def GetOffset(self):
            return self._offset

    class _Dataset:
        def __init__(self, bands):
            self._bands = bands
            self.RasterCount = len(bands)

        def GetRasterBand(self, number):
            return self._bands[number - 1]

    def _impl_with(self, bands, *, data_ignore=None, gdal_data_type=gdal.GDT_Int16):
        """Build an impl carrying only the attributes these methods read.

        Bypassing ``__init__`` keeps the checks testable without a file on disk,
        at the cost of having to name that dependency here:  a method that grows
        a reference to a fourth attribute needs a fourth line.
        """
        impl = NetCDF_GDALRasterDataImpl.__new__(NetCDF_GDALRasterDataImpl)
        impl.gdal_dataset = self._Dataset(bands)
        impl._subdataset_name = "rrs"
        impl._save_state = None
        impl.data_ignore = data_ignore
        impl.gdal_data_type = gdal_data_type
        return impl

    def test_uniform_scaling_is_returned(self):
        impl = self._impl_with([self._Band(SCALE, OFFSET)] * 3)
        self.assertEqual(impl._read_scaling(), (SCALE, OFFSET))

    def test_identity_scaling_reads_as_unscaled(self):
        impl = self._impl_with([self._Band(1.0, 0.0)] * 3)
        self.assertIsNone(impl._read_scaling())

    def test_absent_scaling_reads_as_unscaled(self):
        impl = self._impl_with([self._Band(None, None)] * 3)
        self.assertIsNone(impl._read_scaling())

    def test_disagreeing_bands_raise(self):
        impl = self._impl_with([self._Band(SCALE, OFFSET), self._Band(SCALE * 2, OFFSET)])
        with self.assertRaises(ValueError):
            impl._read_scaling()

    def test_partially_absent_scaling_raises(self):
        # The pairs are not mutually orderable here, so the diagnostic must not
        # try to sort them:  it would raise TypeError instead of ValueError.
        impl = self._impl_with([self._Band(SCALE, OFFSET), self._Band(None, None)])
        with self.assertRaises(ValueError):
            impl._read_scaling()

    def test_fill_that_stays_distinguishable_is_accepted(self):
        impl = self._impl_with([self._Band(SCALE, OFFSET)] * 3, data_ignore=float(FILL))
        impl._scaling = (SCALE, OFFSET)

        impl._validate_fill_separation()

    def test_fill_swallowed_by_the_masking_tolerance_raises(self):
        # scale 1e-4 under offset 100 puts the scaled fill at ~96.7, where the
        # relative tolerance spans about nine counts either side of it.
        impl = self._impl_with([self._Band(1e-4, 100.0)] * 3, data_ignore=float(FILL))
        impl._scaling = (1e-4, 100.0)

        with self.assertRaises(ValueError):
            impl._validate_fill_separation()

    def test_narrow_stored_types_unscale_to_float32(self):
        impl = self._impl_with([self._Band(SCALE, OFFSET)] * 3, gdal_data_type=gdal.GDT_Int16)
        self.assertEqual(impl._unscaled_dtype(), np.dtype(np.float32))

    def test_stored_floats_keep_their_own_width(self):
        # Scaling cannot recover precision the stored value never had, so
        # widening a float32 cube to float64 would cost memory for nothing.
        impl = self._impl_with([self._Band(SCALE, OFFSET)] * 3, gdal_data_type=gdal.GDT_Float32)
        self.assertEqual(impl._unscaled_dtype(), np.dtype(np.float32))

    def test_wide_stored_types_unscale_to_float64(self):
        # int32 counts above 2**24 are not exactly representable in float32, so
        # narrowing them would drop precision with nothing reporting it.
        impl = self._impl_with([self._Band(SCALE, OFFSET)] * 3, gdal_data_type=gdal.GDT_Int32)
        self.assertEqual(impl._unscaled_dtype(), np.dtype(np.float64))

    def test_packed_64_bit_counts_are_carried_only_below_2_53(self):
        # float64 is the widest this returns, and the docstring's exactness
        # claim stops at 2**53.  Above it no float would do better:  float64's
        # spacing there already exceeds one scale step.
        impl = self._impl_with([self._Band(SCALE, OFFSET)] * 3, gdal_data_type=gdal.GDT_Int64)
        self.assertEqual(impl._unscaled_dtype(), np.dtype(np.float64))

        impl._scaling = (1.0, 0.0)
        carried = impl._unscale(np.array([2**53 - 1, 2**53 + 1], dtype=np.int64))
        self.assertEqual(int(carried[0]), 2**53 - 1)
        self.assertNotEqual(int(carried[1]), 2**53 + 1)

    def test_scaled_fill_matches_the_scaled_data_exactly(self):
        # The masking compares data against the reported ignore value, so the
        # two have to come out of the same arithmetic.
        impl = self._impl_with([self._Band(SCALE, OFFSET)] * 3, data_ignore=float(FILL))
        impl._scaling = (SCALE, OFFSET)

        scaled_data = impl._unscale(np.array([FILL], dtype=np.int16))
        self.assertEqual(scaled_data[0], np.float32(impl.read_data_ignore_value()))


class TestSingleVariableNetCDFScaling(unittest.TestCase):
    """Issue #794: a file whose one data variable is packed has no subdatasets.

    GDAL reports no subdatasets for it, so it does not reach the subdataset
    path.  It must still read in physical units, and in the same row order as
    the same variable read as a subdataset of a multi-variable file.
    """

    def setUp(self):
        self._tmp = tempfile.mkdtemp()
        self.raw = np.arange(ROWS * COLS, dtype="i2").reshape(ROWS, COLS) * 1000 - 10000
        self.raw[0, 0] = FILL

    def tearDown(self):
        shutil.rmtree(self._tmp, ignore_errors=True)

    def _write(self, name, *, second_variable=False, scale_factor=SCALE, add_offset=OFFSET):
        path = os.path.join(self._tmp, name)
        with nc.Dataset(path, "w") as ds:
            ds.createDimension("y", ROWS)
            ds.createDimension("x", COLS)
            var = ds.createVariable("rrs", "i2", ("y", "x"), fill_value=np.int16(FILL))
            if scale_factor is not None:
                var.setncattr("scale_factor", scale_factor)
            if add_offset is not None:
                var.setncattr("add_offset", add_offset)
            var.set_auto_scale(False)
            var[:] = self.raw
            if second_variable:
                ds.createVariable("plain", "f4", ("y", "x"))[:] = 0.25
        return path

    def test_packed_single_variable_reads_like_the_subdataset_path(self):
        single = RasterDataLoader().load_from_file(self._write("single.nc"), interactive=False)[0]
        multi = RasterDataSet(
            NetCDF_GDALRasterDataImpl.try_load_file(
                self._write("multi.nc", second_variable=True), subdataset_name="rrs", interactive=False
            )[0]
        )

        arr = single.get_band_data(0)
        self.assertEqual(single.get_elem_type(), np.float32)
        self.assertAlmostEqual(single.get_data_ignore_value(), multi.get_data_ignore_value(), places=9)
        np.testing.assert_array_equal(np.ma.getdata(arr), np.ma.getdata(multi.get_band_data(0)))
        np.testing.assert_array_equal(np.ma.getmaskarray(arr), np.ma.getmaskarray(multi.get_band_data(0)))
        expected = np.flipud(self.raw).astype(np.float32) * np.float32(SCALE) + np.float32(OFFSET)
        valid = ~np.ma.getmaskarray(arr)
        np.testing.assert_allclose(np.ma.getdata(arr)[valid], expected[valid], rtol=1e-6)
        self.assertEqual(int(valid.sum()), ROWS * COLS - 1)

    def test_packing_that_cannot_be_applied_raises(self):
        for scale_factor in (np.array([SCALE, 2 * SCALE]), "2e-06"):
            path = self._write(f"bad_{len(np.atleast_1d(scale_factor))}.nc", scale_factor=scale_factor)
            with self.subTest(scale_factor=scale_factor):
                with self.assertRaisesRegex(ValueError, "scale_factor"):
                    NetCDF_GDALRasterDataImpl.try_load_file(path, interactive=False)

    def test_non_numeric_add_offset_raises(self):
        path = self._write("bad_offset.nc", add_offset="0.05")
        with self.assertRaisesRegex(ValueError, "add_offset '0.05'"):
            NetCDF_GDALRasterDataImpl.try_load_file(path, interactive=False)

    def test_add_offset_alone_is_applied(self):
        impl = NetCDF_GDALRasterDataImpl.try_load_file(
            self._write("offset.nc", scale_factor=None), interactive=False
        )[0]

        self.assertIsInstance(impl, NetCDF_GDALRasterDataImpl)
        arr = impl.get_band_data(0)
        expected = np.flipud(self.raw).astype(np.float32) + np.float32(OFFSET)
        valid = np.flipud(self.raw) != FILL
        np.testing.assert_allclose(np.ma.getdata(arr)[valid], expected[valid], rtol=1e-6)

    def test_unpacked_single_variable_reads_as_stored(self):
        impl = NetCDF_GDALRasterDataImpl.try_load_file(
            self._write("plain.nc", scale_factor=None, add_offset=None), interactive=False
        )[0]

        self.assertIs(type(impl), GDALRasterDataImpl)
        np.testing.assert_array_equal(impl.get_band_data(0), np.flipud(self.raw))

    def test_file_with_no_raster_variable_raises(self):
        # GDAL opens a file whose only variable is 1-D, with no raster bands.
        path = os.path.join(self._tmp, "series.nc")
        with nc.Dataset(path, "w") as ds:
            ds.createDimension("t", 5)
            ds.createVariable("time", "f8", ("t",))[:] = np.arange(5)

        with self.assertRaisesRegex(ValueError, "has no raster variable"):
            NetCDF_GDALRasterDataImpl.try_load_file(path, interactive=False)


if __name__ == "__main__":
    unittest.main()
