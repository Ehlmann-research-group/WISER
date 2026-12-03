import abc
import logging
import os
import pprint
import re
import threading
import pdr

# import cv2
from pdr.loaders.datawrap import ReadArray

from collections import OrderedDict
from enum import Enum, IntEnum
import math
from typing import Any, Dict, List, Optional, Tuple, Union, TYPE_CHECKING
from contextlib import contextmanager

from .utils import (
    extract_netcdf_bad_bands,
    make_spectral_value,
    get_spectral_unit,
    numpy_dtype_to_gdal_export_types,
    parse_unit_from_string,
    extract_netcdf_wavelengths,
    srs_from_wkt,
)
from .loaders import envi

import numpy as np
from astropy import units as u
from osgeo import gdal, gdalconst, gdal_array, osr
import netCDF4 as nc

from astropy.io import fits

from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *

import difflib

from wiser.gui.subdataset_file_opener_dialog import SubdatasetFileOpenerDialog
from wiser.raster.mosaic_ingestion import is_dataset_georeferenced
from wiser.utils.progress import ProgressCancelled, ProgressReporter

logger = logging.getLogger(__name__)


def data_quantity_label(name: Optional[str], units: Optional[str]) -> Optional[str]:
    """
    Combines a quantity name and its units into one label:  ``"name (units)"``
    when both are given, the one given otherwise, and ``None`` when neither is.
    Leading and trailing whitespace is stripped, and an empty string counts as
    not given.
    """
    name = name.strip() if name is not None else ""
    units = units.strip() if units is not None else ""
    if name and units:
        return f"{name} ({units})"
    return name or units or None


Number = Union[int, float]

CHUNK_WRITE_SIZE = 250000000

# A GDAL NetCDF subdataset descriptor, NETCDF:"<path>":<variable>; group 1 is the path.
NETCDF_SUBDATASET_DESCRIPTOR = re.compile(r'NETCDF:"(.+)":[^"]+')


class SaveState(Enum):
    IN_DISK_NOT_SAVED = 0
    IN_MEMORY_NOT_SAVED = 1
    IN_DISK_SAVED = 2
    IN_MEMORY_SAVED = 3
    UNKNOWN = 4


class Confidence(IntEnum):
    """
    How sure a format is that it can open a given file.

    Returned by :meth:`RasterDataImpl.identify`.  Ordered so that a larger value
    is a stronger claim.
    """

    NO = 0
    """Positively excluded -- do not attempt to open."""

    MAYBE = 1
    """Plausible, but no positive signal.  Used only if nothing is certain."""

    YES = 2
    """Positive content match.  Stops the format search immediately."""


class DriverNames(Enum):
    GTIFF = "GTiff"
    ENVI = "ENVI"
    NetCDF = "netCDF"
    JP2 = "JP2OpenJPEG"  # ['JP2OpenJPEG', 'JP2ECW', 'JP2KAK', 'JPEG2000']


class DataFormatNames(Enum):
    JP2 = "JP2"


emit_data_names = set(
    [
        "reflectance",
        "reflectance_uncertainty",
        "mask",
        "group_1_band_depth_unc",
        "group_1_fit",
        "group_2_band_depth_unc",
        "group_2_fit",
        "group_1_band_depth",
        "group_1_mineral_id",
        "group_2_band_depth",
        "group_2_mineral_id",
        "radiance",
        "obs",
        "Calcite",
        "Chlorite",
        "Dolomite",
        "Goethite",
        "Gypsum",
        "Hematite",
        "Illite+Muscovite",
        "Kaolinite",
        "Montmorillonite",
        "Vermiculite",
        "Calcite_uncert",
        "Chlorite_uncert",
        "Dolomite_uncert",
        "Goethite_uncert",
        "Gypsum_uncert",
        "Hematite_uncert",
        "Illite+Muscovite_uncert",
        "Kaolinite_uncert",
        "Montmorillonite_uncert",
        "Vermiculite_uncert",
    ]
)


class RasterDataImpl(abc.ABC):
    @classmethod
    def identify(cls, path: str) -> Confidence:
        """
        Cheaply decide whether this implementation can open ``path``.

        Called for every candidate format before any file is opened, so it must
        be fast and must not:

        * open a lasting handle or allocate significant memory,
        * show a dialog or otherwise block on the user,
        * raise for an unreadable or nonexistent file -- return
          :attr:`Confidence.NO` instead.

        The default is :attr:`Confidence.MAYBE`, which means "no opinion":  the
        format stays in the running but never wins over a format that is
        certain.  Override it to give a real answer.
        """
        return Confidence.MAYBE

    def get_format(self) -> str:
        """Returns a string describing the raster data format."""
        pass

    def get_filepaths(self) -> List[str]:
        """
        Returns the paths and filenames of all files associated with this raster
        dataset.  This will be an empty list (not None) if the data is in-memory
        only. If opening gdal subdatasets, this should return the subdataset path.
        """
        pass

    def get_width(self) -> int:
        """Returns the number of pixels per row in the raster data."""
        pass

    def get_height(self) -> int:
        """Returns the number of rows of data in the raster data."""
        pass

    def num_bands(self) -> int:
        """Returns the number of spectral bands in the raster data."""
        pass

    def get_elem_type(self) -> np.dtype:
        pass

    def get_image_data(self) -> np.ndarray:
        pass

    def get_image_data_subset(self, x: int, y: int, band: int, dx: int, dy: int, dband: int) -> np.ndarray:
        pass

    def get_band_data(self, band_index) -> np.ndarray:
        pass

    def get_multiple_band_data(self, band_list_orig: List[int]) -> np.ndarray:
        pass

    def sample_band_data(self, band_index, sample_factor: int):
        pass

    def get_all_bands_at(self, x, y) -> np.ndarray:
        pass

    def get_all_bands_at_rect(self, x: int, y: int, dx: int, dy: int) -> np.ndarray:
        pass

    def read_description(self) -> Optional[str]:
        return None

    def read_band_unit(self) -> Optional[u.Unit]:
        return None

    def read_band_info(self) -> List[Dict[str, Any]]:
        pass

    def read_data_quantity(self) -> Optional[str]:
        """
        Returns the quantity the stored values represent, with its units where
        the file states them (e.g. ``"Surface Reflectance (unitless)"``), as
        declared by the file's metadata.  ``None`` means the file declares no
        quantity; it is never inferred from the values or the file type.
        """
        return None

    def read_default_display_bands(
        self,
    ) -> Optional[Union[Tuple[int], Tuple[int, int, int]]]:
        return None

    def read_data_ignore_value(self) -> Optional[Number]:
        return None

    def reads_are_transformed(self) -> bool:
        """Whether the read methods return something other than what the file stores.

        ``False`` for every implementation that hands back stored values, which
        is all of them but the packed-netCDF case.  Consumers that reach past
        the read methods into a backing GDAL dataset -- ``georef_warp`` and
        ``similarity_transform_dialog`` both do, to let GDAL stream the raster
        rather than materializing a cube -- must check this first, because the
        data-ignore value this implementation reports goes with the read
        methods' units, not the backing dataset's.
        """
        return False

    def read_bad_bands(self) -> List[int]:
        return [1] * self.num_bands()

    def read_geo_transform(self) -> Tuple:
        # Default implementation returns an identity transform.
        return (0.0, 1.0, 0.0, 0.0, 0.0, 1.0)

    def get_wkt_spatial_reference(self):
        return None

    def read_spatial_ref(self) -> Optional[osr.SpatialReference]:
        return None

    def get_save_state(self) -> SaveState:
        return SaveState.UNKNOWN

    def set_save_state(self, save_state: SaveState):
        pass


class GDALRasterDataImpl(RasterDataImpl):
    GDAL_DRIVERS: List[str] = []
    """GDAL driver short-names this implementation opens with.  Subclasses
    declare the same list they pass to ``gdal.OpenEx(allowed_drivers=...)`` so
    that identification and opening can never disagree.  Empty means "any
    driver", which is only appropriate for the catch-all."""

    DATA_EXTENSIONS: Optional[Tuple[str, ...]] = None
    """Extensions of the file that actually holds the raster, in the order
    :meth:`get_load_filename` should try them.  ``""`` means "no extension".

    ``None`` (the default) means the format is a single self-describing file and
    imposes no extension restriction.  When set, it does double duty:  it drives
    sidecar resolution *and* it excludes -- :meth:`identify` returns
    :attr:`Confidence.NO` for a path whose own extension is neither a declared
    data extension nor a recognized sidecar.  That stops header-based formats
    from claiming unrelated files that merely share a basename."""

    SIDECAR_EXTENSIONS: Tuple[str, ...] = ()
    """Extensions of companion/header files a user may legitimately select
    (``.hdr`` for ENVI, ``.tfw`` for GeoTIFF).  :meth:`get_load_filename`
    rewrites these to the matching data file."""

    @classmethod
    def get_load_filename(cls, path: str) -> str:
        """
        Resolve a user-supplied path to the file that should actually be opened.

        The base implementation handles the common sidecar case:  if ``path`` is
        one of :attr:`SIDECAR_EXTENSIONS`, look for a file with the same stem and
        one of :attr:`DATA_EXTENSIONS`, in declared order, and return the first
        that exists.  Formats without sidecars inherit a pass-through.
        """
        if not cls.SIDECAR_EXTENSIONS or cls.DATA_EXTENSIONS is None:
            return path

        stem, ext = os.path.splitext(path)
        if ext.lower() not in cls.SIDECAR_EXTENSIONS:
            return path

        for data_ext in cls.DATA_EXTENSIONS:
            candidate = stem + data_ext
            if os.path.isfile(candidate):
                return candidate

        tried = ", ".join(repr(stem + e) for e in cls.DATA_EXTENSIONS)
        raise ValueError(f"Can't find the raster file corresponding to {path}.  Tried:  {tried}")

    @classmethod
    def get_gdal_drivers(cls) -> List[str]:
        """
        The GDAL drivers to identify and open with.

        Defaults to :attr:`GDAL_DRIVERS`.  Override when the usable set can only
        be determined at run time -- JPEG2000 support varies by GDAL build.
        """
        return cls.GDAL_DRIVERS

    @classmethod
    def identify(cls, path: str) -> Confidence:
        """
        Ask GDAL whether one of this format's drivers recognizes ``path``.

        Delegates to ``gdal.IdentifyDriverEx``, which runs the driver's own
        ``Identify()`` without opening the dataset, so WISER never has to
        duplicate GDAL's magic-byte checks.
        """
        drivers = cls.get_gdal_drivers()

        # The catch-all declares no drivers; it has no opinion and defers to
        # everything else, only running once all named formats have declined.
        if not drivers:
            return Confidence.MAYBE

        try:
            load_path = cls.get_load_filename(path)
        except (ValueError, OSError):
            # A sidecar with no matching data file is not this format.
            return Confidence.NO

        if cls.DATA_EXTENSIONS is not None:
            ext = os.path.splitext(load_path)[1].lower()
            if ext not in cls.DATA_EXTENSIONS:
                return Confidence.NO

        try:
            driver = gdal.IdentifyDriverEx(load_path, allowed_drivers=list(drivers))
        except Exception as e:
            logger.debug("identify(%s) failed for %s:  %s", path, cls.__name__, e)
            return Confidence.NO

        return Confidence.YES if driver is not None else Confidence.NO

    @classmethod
    def try_load_file(cls, path: str, **kwargs) -> ["GDALRasterDataImpl"]:
        # Turn on exceptions when calling into GDAL
        gdal.UseExceptions()

        gdal_dataset = gdal.OpenEx(path, nOpenFlags=gdalconst.OF_READONLY | gdalconst.OF_VERBOSE_ERROR)

        if gdal_dataset is None:
            raise ValueError(f"Unable to open PDS4 file: {path}")

        return [cls(gdal_dataset)]

    def __init__(self, gdal_dataset):
        super().__init__()
        self.gdal_dataset = gdal_dataset
        self.subdataset_key = None
        self.subdataset_name = None
        self.data_ignore: Optional[Union[float, int]] = None
        self._save_state = SaveState.UNKNOWN
        self._validate_dataset()

    def _validate_dataset(self):
        """
        Make sure the GDAL dataset has characteristics that WISER can actually
        handle.  GDAL datasets support different image sizes and element types
        for different bands, and we don't want to deal with that kind of thing.
        """
        # Note:  GDAL indexes bands from 1, not 0.
        x_size = None
        y_size = None
        self.gdal_data_type = None
        self.data_ignore = None
        for band_index in range(1, self.gdal_dataset.RasterCount + 1):
            band = self.gdal_dataset.GetRasterBand(band_index)

            if x_size is None:
                # First band:  record the width, height and data-type
                x_size = band.XSize
                y_size = band.YSize
                self.gdal_data_type = band.DataType
            else:
                # Subsequent bands:  should match the first band!
                if x_size != band.XSize or y_size != band.YSize or self.gdal_data_type != band.DataType:
                    raise ValueError(
                        "Cannot handle raster data with bands "
                        + "of different dimensions or types!  Band-1 values:  "
                        + f"{x_size} {y_size} {data_type}  Band-{band_index} "
                        + f"values:  {band.XSize} {band.YSize} {band.DataType}"
                    )

            data_ignore = band.GetNoDataValue()
            if self.data_ignore is None:
                self.data_ignore = data_ignore
            elif (
                data_ignore is not None
                and self.data_ignore != data_ignore
                and not (np.isnan(self.data_ignore) and np.isnan(data_ignore))
            ):
                raise ValueError(
                    "Cannot handle raster data with bands that "
                    + "have different data-ignore values per band."
                )

    def get_format(self) -> str:
        return self.gdal_dataset.GetDriver().ShortName

    def get_filepaths(self):
        """
        Returns the paths and filenames of all files associated with this raster
        dataset. This will be an empty list (not None) if the data is in-memory
        only. If this is a list, 0 index is the primary file path.
        """
        # TODO(donnie):  Sort the list?  Or does the driver return the filenames
        #     in a meaningful order?
        paths = self.gdal_dataset.GetFileList()
        if paths is None:
            paths = []

        return paths

    def reopen_dataset(self):
        """
        Opens and returns a new GDAL dataset equivalent to the current one,
        always creating a new dataset from the file path. This is needed to do
        asynchronous I/O.

        A separate handle per read is deliberate: concurrent readers must not
        share one GDAL handle. GDAL 3.10 advertises multithreaded reads from a
        single handle, which would make this reopen unnecessary, but testing it
        returned corrupted data. Do not remove the reopen without first
        re-verifying multithreaded reads against a known-good reference output.
        See issue #752.
        """
        file_paths = self.get_filepaths()
        if not file_paths:
            raise ValueError("Dataset is in-memory only, no file to reopen from.")

        file_path = (
            self.subdataset_name if self.subdataset_name is not None else file_paths[0]
        )  # Assuming the first file is the main dataset
        driver = self.gdal_dataset.GetDriver().ShortName

        # Open the dataset with the corresponding driver
        new_dataset = gdal.OpenEx(
            file_path,
            nOpenFlags=gdalconst.OF_READONLY | gdalconst.OF_VERBOSE_ERROR,
            allowed_drivers=[driver],
        )

        if new_dataset is None:
            raise ValueError(f"Unable to open dataset from {file_path} with driver {driver}")

        return new_dataset

    def get_width(self):
        """Returns the number of pixels per row in the raster data."""
        return self.gdal_dataset.RasterXSize

    def get_height(self):
        """Returns the number of rows of data in the raster data."""
        return self.gdal_dataset.RasterYSize

    def num_bands(self):
        """Returns the number of spectral bands in the raster data."""
        return self.gdal_dataset.RasterCount

    def get_elem_type(self) -> np.dtype:
        elem_type = gdal_array.GDALTypeCodeToNumericTypeCode(int(self.gdal_data_type))
        return np.dtype(elem_type)

    def get_image_data(self):
        """
        Returns a numpy 3D array of the entire image cube.

        The numpy array is configured such that the pixel (x, y) values of band
        b are at element array[b][x][y].

        If the data-set has a "data ignore value" and filter_data_ignore_value
        is also set to True, the array will be filtered such that any element
        with the "data ignore value" will be filtered to NaN.  Note that this
        filtering will impact performance.
        """
        new_dataset = self.reopen_dataset()

        # Read this github issue as for why we don't use a 'GetVirtualMem...' function here
        # https://github.com/Ehlmann-research-group/WISER/issues/227
        # If we ever do use GetVirtualMem again, make sure band_sequential=True
        np_array = new_dataset.ReadAsArray()

        return np_array

    def get_image_data_subset(
        self,
        x: int,
        y: int,
        band: int,
        dx: int,
        dy: int,
        dband: int,
        filter_data_ignore_value=True,
    ):
        """
        Gets image subset from x to x+dx, y to y+dy, and band to band+dband.
        The array returned can be dimension 2 or 3. If it is dimension two you
        will want to add a dimension to its front.
        """
        new_dataset: gdal.Dataset = self.reopen_dataset()
        band_list = [band + 1 for band in range(band, band + dband)]
        np_array = new_dataset.ReadAsArray(xoff=x, xsize=dx, yoff=y, ysize=dy, band_list=band_list)
        return np_array

    def get_band_data(self, band_index, filter_data_ignore_value=True):
        """
        Returns a numpy 2D array of the specified band's data.  The first band
        is at index 0.

        The numpy array is configured such that the pixel (x, y) values are at
        element array[x][y].

        If the data-set has a "data ignore value" and filter_data_ignore_value
        is also set to True, the array will be filtered such that any element
        with the "data ignore value" will be filtered to NaN.  Note that this
        filtering will impact performance.
        """
        # Note that GDAL indexes bands from 1, not 0.
        new_dataset = self.reopen_dataset()
        band = new_dataset.GetRasterBand(band_index + 1)
        # Read this github issue as for why we don't use a 'GetVirtualMem...' function here
        # https://github.com/Ehlmann-research-group/WISER/issues/227
        np_array = band.ReadAsArray()

        return np_array

    def sample_band_data(self, band_index, sample_factor: int):
        """
        Returns a numpy 2D array of the specified band's data but resampled.
        The first band is at index 0.

        If the data-set has a "data ignore value" and filter_data_ignore_value
        is also set to True, the array will be filtered such that any element
        with the "data ignore value" will be filtered to NaN.  Note that this
        filtering will impact performance.
        """

        # TODO(donnie):  All kinds of potential pitfalls here!  In GDAL,
        #     different raster bands can have different dimensions, data types,
        #     etc.  Should probably do some sanity checking in the initializer.
        # TODO(donnie):  This doesn't work with a virtual-memory array, but
        #     maybe the non-virtual-memory approach is faster.
        # np_array = self.gdal_dataset.GetVirtualMemArray(xoff=x, yoff=y,
        #     xsize=1, ysize=1)
        new_dataset = self.reopen_dataset()
        x_size = new_dataset.RasterXSize
        y_size = new_dataset.RasterYSize
        buf_xsize = int(x_size / sample_factor)
        buf_ysize = int(y_size / sample_factor)
        band = new_dataset.GetRasterBand(band_index + 1)
        np_array: Union[np.ndarray, np.ma.masked_array] = band.ReadAsArray(
            buf_xsize=buf_xsize, buf_ysize=buf_ysize, resample_alg=gdal.GRIORA_Gauss
        )

        return np_array

    def get_all_bands_at(self, x, y):
        """
        Returns a numpy 1D array of the values of all bands at the specified
        (x, y) coordinate in the raster data.
        """

        # TODO(donnie):  All kinds of potential pitfalls here!  In GDAL,
        #     different raster bands can have different dimensions, data types,
        #     etc.  Should probably do some sanity checking in the initializer.
        # TODO(donnie):  This doesn't work with a virtual-memory array, but
        #     maybe the non-virtual-memory approach is faster.
        # np_array = self.gdal_dataset.GetVirtualMemArray(xoff=x, yoff=y,
        #     xsize=1, ysize=1)
        new_dataset = self.reopen_dataset()
        np_array = new_dataset.ReadAsArray(xoff=x, yoff=y, xsize=1, ysize=1)

        # The numpy array comes back as a 3D array with the shape (bands,1,1),
        # so reshape into a 1D array with shape (bands).
        np_array = np_array.reshape(np_array.shape[0])

        return np_array

    def get_multiple_band_data(self, band_list_orig: List[int]) -> np.ndarray:
        """
        Returns a numpy 3D array of all the x & y values at the specified bands.
        """
        new_dataset = self.reopen_dataset()
        # Note that GDAL indexes bands from 1, not 0.
        band_list = [band + 1 for band in band_list_orig]

        # Read the specified bands
        data = new_dataset.ReadAsArray(band_list=band_list)

        return data

    def get_all_bands_at_rect(self, x: int, y: int, dx: int, dy: int):
        """
        Returns a numpy 3D array of the values of all bands at the specified
        rectangle in the raster data.
        """

        # TODO(donnie):  All kinds of potential pitfalls here!  In GDAL,
        #     different raster bands can have different dimensions, data types,
        #     etc.  Should probably do some sanity checking in the initializer.
        # TODO(donnie):  This doesn't work with a virtual-memory array, but
        #     maybe the non-virtual-memory approach is faster.
        # np_array = self.gdal_dataset.GetVirtualMemArray(xoff=x, yoff=y,
        #     xsize=1, ysize=1)
        new_dataset = self.reopen_dataset()
        np_array: np.ndarray = new_dataset.ReadAsArray(xoff=x, yoff=y, xsize=dx, ysize=dy)

        # If the dataset is 1D, then the dimension of this wlil be 2D. We want to make it 3D
        if np_array.ndim == 2:
            np_array = np_array[np.newaxis, :, :]
        return np_array

    def read_band_info(self) -> List[Dict[str, Any]]:
        """
        A default implementation of read_band_info() for GDAL datasets.
        Specific formats may be able to report more detailed band info by
        reading the driver-specific metadata for the format.
        """
        band_info = []

        md = self.gdal_dataset.GetMetadata()
        has_band_names = "band names" in md

        # Note:  GDAL indexes bands from 1, not 0.
        for band_index in range(1, self.gdal_dataset.RasterCount + 1):
            band = self.gdal_dataset.GetRasterBand(band_index)

            info = {"index": band_index - 1, "description": band.GetDescription()}

            gdal_metadata = band.GetMetadata()
            if "wavelength" in gdal_metadata and "wavelength_units" in gdal_metadata:
                wl_str = gdal_metadata["wavelength"]
                wl_units = gdal_metadata["wavelength_units"]

                info["wavelength_str"] = wl_str  # String of the value, not the units
                info["wavelength_units"] = wl_units
                # This could fail if the wavelength isn't a float, or if the
                # units aren't recognized
                try:
                    wl_value = float(wl_str)
                    wavelength = make_spectral_value(wl_value, wl_units)
                    # TODO(donnie):  Why is everything converted to nanometers?
                    # wavelength = convert_spectral(wavelength, u.nm)
                    info["wavelength"] = wavelength
                except:
                    # Log this error in case anyone needs to debug it.
                    logger.warn(
                        "Couldn't parse wavelength info for GDAL "
                        + f"dataset band {band_index - 1}:  "
                        + f'value "{wl_str}", units "{wl_units}"'
                    )

                # If the raw metadata doesn't actually have band names, generate
                # a band name/description from the wavelength information, since
                # the GDAL info is a bit ridiculously formatted.
                if not has_band_names:
                    if "wavelength" in info:
                        info["description"] = "{0:0.02f}".format(info["wavelength"])
                    else:
                        # NOTE:  Using 0-based index, not 1-based index!
                        info["description"] = f"Band {band_index - 1}"

            band_info.append(info)

        return band_info

    def read_data_ignore_value(self) -> Optional[Number]:
        return self.data_ignore

    def read_data_quantity(self) -> Optional[str]:
        """
        For a file GDAL's netCDF driver opened directly (a netCDF file holding a
        single data variable), returns that variable's ``long_name`` and
        ``units`` attributes, combined by :func:`data_quantity_label`.  Returns
        ``None`` for every other driver.
        """
        if self.gdal_dataset.GetDriver().ShortName != "netCDF":
            return None
        md = self.gdal_dataset.GetRasterBand(1).GetMetadata()
        return data_quantity_label(md.get("long_name"), md.get("units"))

    def read_geo_transform(self) -> Tuple:
        return self.gdal_dataset.GetGeoTransform()

    def get_wkt_spatial_reference(self) -> Optional[str]:
        return self.gdal_dataset.GetProjection()

    def read_spatial_ref(self) -> Optional[osr.SpatialReference]:
        spatial_ref = self.gdal_dataset.GetSpatialRef()
        if spatial_ref is not None:
            spatial_ref.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        return spatial_ref

    def get_save_state(self) -> SaveState:
        return self._save_state

    def set_save_state(self, save_state: SaveState):
        self._save_state = save_state

    def delete_dataset(self) -> None:
        """
        We should only be deleting a dataset if it is on disk but the user hasn't explicitly saved it.

        A file that is already gone is left as it is.

        Raises:
            RuntimeError: if GDAL fails to delete a file that exists.
        """
        if self._save_state == SaveState.IN_DISK_NOT_SAVED:
            if self.gdal_dataset is not None:
                filepath = self.get_filepaths()[0]
                driver = self.gdal_dataset.GetDriver()
                self.gdal_dataset.FlushCache()
                self.gdal_dataset = None
                if os.path.exists(filepath) and driver.Delete(filepath) != gdal.CE_None:
                    raise RuntimeError(f"GDAL could not delete {filepath}: {gdal.GetLastErrorMsg()}")
            else:
                print(
                    "Dataset variable is None. Either the dataset "
                    + "file was deleted or just the variable was deleted."
                )

    def __del__(self):
        self.delete_dataset()


class PDRRasterDataImpl(RasterDataImpl):
    @classmethod
    def try_load_file(cls, path: str, **kwargs) -> ["PDRRasterDataImpl"]:
        pdr_dataset = pdr.read(path)

        return [cls(pdr_dataset)]

    def __init__(self, pdr_dataset: pdr.Data):
        self.pdr_dataset = pdr_dataset
        self.elem_type = None
        self.number_bands = None
        self.width = None
        self.height = None
        self.ndims = None
        self.initialize_constants()

    def get_format(self) -> str:
        raise NotImplementedError()

    def get_filepaths(self):
        return [self.pdr_dataset.filename]

    def reopen_dataset(self) -> pdr.Data:
        """
        Opens and returns a new PDR dataset equivalent to the current one.
        This is needed to do asynchronous I/O
        """
        filepath = self.get_filepaths()
        pdr_dataset = pdr.read(filepath)
        return pdr_dataset

    def initialize_constants(self):
        # This line should be before the others since the other functions use self.ndims
        self.get_num_dims()
        self.get_width()
        self.get_height()
        self.num_bands()
        self.get_elem_type()

    def get_num_dims(self):
        if self.ndims is None:
            self.ndims = self.pdr_dataset["IMAGE"].ndim

        if self.ndims != 2 and self.ndims != 3:
            raise ValueError(
                f"PDR Raster has neither 2 or 3 dimensions. Instead has {self.ndims} in get_num_dims"
            )

        return self.ndims

    def get_width(self):
        if self.width is None:
            if self.ndims == 2:
                self.width = self.pdr_dataset["IMAGE"].shape[1]
            elif self.ndims == 3:
                self.width = self.pdr_dataset["IMAGE"].shape[2]
            else:
                raise ValueError(
                    f"PDR Raster has neither 2 or 3 dimensions. Instead has {self.ndims} in get_width"
                )

        return self.width

    def get_height(self):
        if self.height is None:
            if self.ndims == 2:
                self.height = self.pdr_dataset["IMAGE"].shape[0]
            elif self.ndims == 3:
                self.height = self.pdr_dataset["IMAGE"].shape[1]
            else:
                raise ValueError(
                    f"PDR Raster has neither 2 or 3 dimensions. Instead has {self.ndims} in get_height"
                )

        return self.height

    def num_bands(self):
        if self.number_bands is None:
            if self.ndims == 2:
                return 1
            elif self.ndims == 3:
                self.number_bands = self.pdr_dataset["IMAGE"].shape[0]
            else:
                raise ValueError(
                    f"PDR Raster has neither 2 or 3 dimensions. Instead has {self.ndims} in num_bands"
                )

        return self.number_bands

    def get_elem_type(self) -> np.dtype:
        if self.elem_type is None:
            self.elem_type = self.pdr_dataset["IMAGE"].dtype
        return self.elem_type

    def get_image_data(self):
        return self.pdr_dataset["IMAGE"]

    def get_image_data_subset(
        self,
        x: int,
        y: int,
        band: int,
        dx: int,
        dy: int,
        dband: int,
        filter_data_ignore_value=True,
    ):
        """
        Gets image subset from x to x+dx, y to y+dy, and band to band+dband.
        The array returned can be dimension 2 or 3. If it is dimension two you
        will want to add a dimension to its front.
        """
        return self.pdr_dataset["IMAGE"][band : band + dband, y : y + dy, x : x + dx]

    def get_band_data(self, band_index, filter_data_ignore_value=True):
        """
        If the ['IMAGE'] data is already in memory then this shouldn't take long. If not then this has
        to load the whole image cube into memory. This is why we would rather use GDAL, because we can
        avoid loading the whole image cube into memory.
        """
        if self.ndims == 2:
            return self.pdr_dataset["IMAGE"]
        elif self.ndims == 3:
            return self.pdr_dataset["IMAGE"][band_index, :, :]
        else:
            raise ValueError(
                f"PDR Raster has neither 2 or 3 dimensions. Instead has {self.ndims} in get_band_data"
            )

    def sample_band_data(self, band_index, sample_factor: int):
        """
        Read the IMAGE array with subsampling.

        - sample_factor is rounded up to the nearest integer ≥ 1.
        - For 2D data, returns IMAGE[::sf, ::sf].
        - For 3D data, returns IMAGE[band_index, ::sf, ::sf].
        """
        # round up and enforce minimum of 1
        sf = math.ceil(sample_factor)
        if sf < 1:
            sf = 1

        img = self.pdr_dataset["IMAGE"]

        if self.ndims == 2:
            # 2D: stride both axes
            return img[::sf, ::sf]

        elif self.ndims == 3:
            # 3D: fix band, stride the last two axes
            return img[band_index, ::sf, ::sf]

        else:
            raise ValueError(f"Unsupported number of dimensions: {self.ndims}")

    def get_all_bands_at(self, x, y):
        if self.ndims == 2:
            return self.pdr_dataset["IMAGE"][y, x]
        elif self.ndims == 3:
            return self.pdr_dataset["IMAGE"][:, y, x]
        else:
            raise ValueError(
                f"PDR Raster has neither 2 or 3 dimensions. Instead has {self.ndims} in get_all_bands_at"
            )

    def get_multiple_band_data(self, band_list_orig: List[int]) -> np.ndarray:
        if self.ndims == 3:
            return self.pdr_dataset["IMAGE"][band_list_orig, :, :]
        else:
            raise ValueError(
                f"The number of dimensions this raster has is {self.ndims} "
                + "so it doesn't make sense to get multiple bands"
            )

    def get_all_bands_at_rect(self, x: int, y: int, dx: int, dy: int):
        if self.ndims == 2:
            return self.pdr_dataset["IMAGE"][y : y + dy, x : x + dx]
        elif self.ndims == 3:
            return self.pdr_dataset["IMAGE"][:, y : y + dy, x : x + dx]
        else:
            raise ValueError(
                f"PDR Raster has neither 2 or 3 dimensions. Instead has {self.ndims} in get_all_bands_at_rect"
            )

    def read_band_info(self) -> List[Dict[str, Any]]:
        band_info = []

        for band_index in range(self.num_bands()):
            info = {"index": band_index, "description": f"Band {band_index}"}
            band_info.append(info)

        return band_info

    def read_data_ignore_value(self) -> Optional[Number]:
        return None

    # def read_geo_transform(self) -> Tuple:
    #     pass

    # def read_spatial_ref(self) -> Optional[osr.SpatialReference]:
    #     pass

    # def get_save_state(self) -> SaveState:
    #     pass

    def set_save_state(self, save_state: SaveState):
        self._save_state = save_state

    def delete_dataset(self) -> None:
        pass

    def __del__(self):
        pass


class JP2_GDAL_PDR_RasterDataImpl(GDALRasterDataImpl):
    """
    Currently this JP2 reader does not work with multithreading even
    though we reopen the pdr dataset
    """

    def get_format(self):
        return DataFormatNames.JP2

    @classmethod
    def get_jpeg2000_drivers(cls):
        driver_names = [gdal.GetDriver(i).ShortName for i in range(gdal.GetDriverCount())]
        jpeg2000_drivers = []
        # JP2OpenJPEG and JPEG2000 are apparently suppose to be included on the
        # conda-forge build of gdal but they are not.
        for drv in ["JP2OpenJPEG", "JP2ECW", "JP2KAK", "JPEG2000"]:
            if drv in driver_names:
                jpeg2000_drivers.append(drv)
        return jpeg2000_drivers

    @classmethod
    def try_load_file(cls, path: str, **kwargs) -> ["JP2_GDAL_PDR_RasterDataImpl"]:
        if not path.endswith(".JP2"):
            raise Exception(f"Can't load file {path} as JP2")

        pdr_dataset = pdr.read(path)

        # Turn on exceptions when calling into GDAL
        gdal.UseExceptions()
        allowed_drivers = cls.get_jpeg2000_drivers()
        if not allowed_drivers:
            raise ValueError("No JPEG2000 drivers are available in GDAL.")

        for driver in allowed_drivers:
            try:
                gdal_dataset = gdal.OpenEx(
                    path,
                    nOpenFlags=gdalconst.OF_READONLY | gdalconst.OF_VERBOSE_ERROR,
                    allowed_drivers=[driver],
                )
                if gdal_dataset is not None:
                    logger.debug(f"Opened {path} with driver {driver}")
                return [cls(pdr_dataset, gdal_dataset)]
            except RuntimeError as e:
                logger.warning(f"Failed to open {path} with driver {driver}: {e}")
        raise RuntimeError(f"Failed to open {path} in gdal")

    def __init__(self, pdr_dataset: pdr.Data, gdal_dataset: gdal.Dataset):
        self.pdr_dataset = pdr_dataset
        self.elem_type = None
        self.number_bands = None
        self.width = None
        self.height = None
        self.ndims = None
        self.initialize_constants()
        super().__init__(gdal_dataset)

    def initialize_constants(self):
        # This line should be before the others since the other functions use self.ndims
        self.get_num_dims()
        self.get_width()
        self.get_height()
        self.num_bands()
        self.get_elem_type()

    def reopen_dataset(self) -> pdr.Data:
        """
        Opens and returns a new PDR dataset equivalent to the current one.
        This is needed to do asynchronous I/O
        """
        filepath = self.get_filepaths()[0]
        pdr_dataset = pdr.read(filepath)
        return pdr_dataset

    def get_num_dims(self):
        if self.ndims is None:
            self.ndims = self.pdr_dataset["IMAGE"].ndim

        if self.ndims != 2 and self.ndims != 3:
            raise ValueError(
                f"PDR Raster has neither 2 or 3 dimensions. Instead has {self.ndims} in get_num_dims"
            )

        return self.ndims

    def get_width(self):
        if self.width is None:
            if self.ndims == 2:
                self.width = self.pdr_dataset["IMAGE"].shape[1]
            elif self.ndims == 3:
                self.width = self.pdr_dataset["IMAGE"].shape[2]
            else:
                raise ValueError(
                    f"PDR Raster has neither 2 or 3 dimensions. Instead has {self.ndims} in get_width"
                )

        return self.width

    def get_height(self):
        if self.height is None:
            if self.ndims == 2:
                self.height = self.pdr_dataset["IMAGE"].shape[0]
            elif self.ndims == 3:
                self.height = self.pdr_dataset["IMAGE"].shape[1]
            else:
                raise ValueError(
                    f"PDR Raster has neither 2 or 3 dimensions. Instead has {self.ndims} in get_height"
                )

        return self.height

    def num_bands(self):
        if self.number_bands is None:
            if self.ndims == 2:
                return 1
            elif self.ndims == 3:
                self.number_bands = self.pdr_dataset["IMAGE"].shape[0]
            else:
                raise ValueError(
                    f"PDR Raster has neither 2 or 3 dimensions. Instead has {self.ndims} in num_bands"
                )

        return self.number_bands

    def get_elem_type(self) -> np.dtype:
        if self.elem_type is None:
            self.elem_type = self.pdr_dataset["IMAGE"].dtype
        return self.elem_type

    def get_image_data(self):
        reopened_dataset = self.reopen_dataset()
        return reopened_dataset["IMAGE"]

    def get_image_data_subset(
        self,
        x: int,
        y: int,
        band: int,
        dx: int,
        dy: int,
        dband: int,
        filter_data_ignore_value=True,
    ):
        """
        Gets image subset from x to x+dx, y to y+dy, and band to band+dband.
        The array returned can be dimension 2 or 3. If it is dimension two you
        will want to add a dimension to its front.
        """
        reopened_dataset = self.reopen_dataset()
        return reopened_dataset["IMAGE"][band : band + dband, y : y + dy, x : x + dx]

    def get_band_data(self, band_index, filter_data_ignore_value=True):
        """
        If the ['IMAGE'] data is already in memory then this shouldn't take long. If not then this has
        to load the whole image cube into memory. This is why we would rather use GDAL, because we can
        avoid loading the whole image cube into memory.
        """
        reopened_dataset = self.reopen_dataset()
        if self.ndims == 2:
            return reopened_dataset["IMAGE"]
        elif self.ndims == 3:
            return reopened_dataset["IMAGE"][band_index, :, :]
        else:
            raise ValueError(
                f"PDR Raster has neither 2 or 3 dimensions. Instead has {self.ndims} in get_band_data"
            )

    def sample_band_data(self, band_index, sample_factor: int):
        """
        Read the IMAGE array with subsampling.

        - sample_factor is rounded up to the nearest integer ≥ 1.
        - For 2D data, returns IMAGE[::sf, ::sf].
        - For 3D data, returns IMAGE[band_index, ::sf, ::sf].
        """
        reopened_dataset = self.reopen_dataset()
        # round up and enforce minimum of 1
        sf = math.ceil(sample_factor)
        if sf < 1:
            sf = 1

        img = reopened_dataset["IMAGE"]

        if self.ndims == 2:
            # 2D: stride both axes
            return img[::sf, ::sf]

        elif self.ndims == 3:
            # 3D: fix band, stride the last two axes
            return img[band_index, ::sf, ::sf]

        else:
            raise ValueError(f"Unsupported number of dimensions: {self.ndims}")

    def get_all_bands_at(self, x, y):
        reopened_dataset = self.reopen_dataset()
        if self.ndims == 2:
            return reopened_dataset["IMAGE"][y, x]
        elif self.ndims == 3:
            return reopened_dataset["IMAGE"][:, y, x]
        else:
            raise ValueError(
                f"PDR Raster has neither 2 or 3 dimensions. Instead has {self.ndims} in get_all_bands_at"
            )

    def get_multiple_band_data(self, band_list_orig: List[int]) -> np.ndarray:
        reopened_dataset = self.reopen_dataset()
        if self.ndims == 3:
            return reopened_dataset["IMAGE"][band_list_orig, :, :]
        else:
            raise ValueError(
                f"The number of dimensions this raster has is {self.ndims} "
                + "so it doesn't make sense to get multiple bands"
            )

    def get_all_bands_at_rect(self, x: int, y: int, dx: int, dy: int):
        reopened_dataset = self.reopen_dataset()
        if self.ndims == 2:
            return reopened_dataset["IMAGE"][y : y + dy, x : x + dx]
        elif self.ndims == 3:
            return reopened_dataset["IMAGE"][:, y : y + dy, x : x + dx]
        else:
            raise ValueError(
                f"PDR Raster has neither 2 or 3 dimensions. Instead has {self.ndims} in get_all_bands_at_rect"
            )


class JP2_PDRRasterDataImpl(PDRRasterDataImpl):
    def get_format(self):
        return DataFormatNames.JP2

    @classmethod
    def try_load_file(cls, path: str, **kwargs) -> ["JP2_PDRRasterDataImpl"]:
        if not path.endswith(".JP2"):
            raise Exception(f"Can't load file {path} as JP2")

        pdr_dataset = pdr.read(path)

        return [cls(pdr_dataset)]

    def __init__(self, pdr_dataset):
        super().__init__(pdr_dataset)


class GTiff_GDALRasterDataImpl(GDALRasterDataImpl):
    GDAL_DRIVERS = ["GTiff"]

    # A .tfw world file may be selected instead of the image; resolve it to the
    # image itself.  Both spellings of the TIFF extension are accepted -- the
    # file-open dialog offers *.tiff as well as *.tif.
    DATA_EXTENSIONS = (".tif", ".tiff")
    SIDECAR_EXTENSIONS = (".tfw",)

    @classmethod
    def try_load_file(cls, path: str, **kwargs) -> ["GTiff_GDALRasterDataImpl"]:
        # Turn on exceptions when calling into GDAL
        gdal.UseExceptions()

        load_path = cls.get_load_filename(path)
        gdal_dataset = gdal.OpenEx(
            load_path,
            nOpenFlags=gdalconst.OF_READONLY | gdalconst.OF_VERBOSE_ERROR,
            allowed_drivers=["GTiff"],
        )

        if gdal_dataset is None:
            raise ValueError(f"Unable to open GeoTIFF file: {load_path}")

        return [cls(gdal_dataset)]

    def __init__(self, gdal_dataset):
        super().__init__(gdal_dataset)

    def read_data_quantity(self) -> Optional[str]:
        """
        Returns the GDAL unit type shared by every band, or ``None`` when a band
        has none or the bands differ.  Band descriptions are not used:  they
        name the individual bands (WISER writes wavelengths into them), not the
        quantity of the values.
        """
        unit_types = {
            self.gdal_dataset.GetRasterBand(i).GetUnitType().strip()
            for i in range(1, self.gdal_dataset.RasterCount + 1)
        }
        if len(unit_types) != 1:
            return None
        return data_quantity_label(None, unit_types.pop())


class ASC_GDALRasterDataImpl(GDALRasterDataImpl):
    GDAL_DRIVERS = ["AAIGrid"]

    # ASCII Grid is a single self-describing text file.  Restricting to .asc
    # keeps this format from claiming arbitrary text files.
    DATA_EXTENSIONS = (".asc",)

    @classmethod
    def get_load_filename(cls, path: str) -> str:
        """
        For ASCII Grid files, ensure the file has a .asc extension.
        """
        if not path.lower().endswith(".asc"):
            raise ValueError(f"Expected an .asc file, got: {path}")
        return path

    @classmethod
    def try_load_file(cls, path: str, **kwargs) -> ["ASC_GDALRasterDataImpl"]:
        # Turn on exceptions when calling into GDAL
        gdal.UseExceptions()
        load_path = cls.get_load_filename(path)
        gdal_dataset = gdal.OpenEx(
            load_path,
            nOpenFlags=gdalconst.OF_READONLY | gdalconst.OF_VERBOSE_ERROR,
            allowed_drivers=["AAIGrid"],
        )
        if gdal_dataset is None:
            raise IOError(f"Could not open dataset: {load_path}")
        return [cls(gdal_dataset)]

    def __init__(self, gdal_dataset):
        super().__init__(gdal_dataset)


class FITS_GDALRasterDataImpl(GDALRasterDataImpl):
    GDAL_DRIVERS = ["FITS"]
    DATA_EXTENSIONS = (".fits", ".fit", ".fts")

    @classmethod
    def try_load_file(cls, path: str, **kwargs) -> ["FITS_GDALRasterDataImpl"]:
        # Turn on exceptions when calling into GDAL
        gdal.UseExceptions()

        # Open the FITS file
        gdal_dataset = gdal.OpenEx(
            path,
            nOpenFlags=gdalconst.OF_READONLY | gdalconst.OF_VERBOSE_ERROR,
            allowed_drivers=["FITS"],
        )

        if gdal_dataset is None:
            raise ValueError(f"Unable to open FITS file: {path}")

        # with fits.open(path) as hdul:
        #     # Access the primary header (or first HDU if multi-extension FITS)
        #     header = hdul[0].header

        #     # Retrieve the number of dimensions (NAXIS) and size of each dimension (NAXIS1, NAXIS2, etc.)
        #     naxis = header['NAXIS']
        #     print(f"Number of dimensions (NAXIS) {naxis}")
        #     for i in range(1, naxis + 1):
        #         dimension_size = header[f'NAXIS{i}']
        #         print(f"Size of dimension {i}: {dimension_size}")

        with fits.open(path) as hdul:
            header = hdul[0].header
            # print(f"HEADER:\n{header}")
            _naxis = header["NAXIS"]
            _axis_lengths = []
            for i in range(_naxis):
                _axis_lengths.append(header[f"NAXIS{i + 1}"])

            print(f"_naxis: {_naxis}")
            print(f"_axis_lengths: {_axis_lengths}")

        if gdal_dataset is not None:
            # Get dimensions
            width = gdal_dataset.RasterXSize
            height = gdal_dataset.RasterYSize
            bands = gdal_dataset.RasterCount

            print("Number of dimensions:")
            print(f"Width (X-axis): {width}")
            print(f"Height (Y-axis): {height}")
            print(f"Bands (Z-axis): {bands}")

            # Attempt to retrieve NAXIS metadata
            metadata = gdal_dataset.GetMetadata()
            naxis = metadata.get("NAXIS", None)

            if naxis:
                print(f"Number of dimensions (NAXIS): {naxis}")
                for i in range(1, int(naxis) + 1):
                    print(f"NAXIS{i} (size of dimension {i}): {metadata.get(f'NAXIS{i}', 'Unknown')}")
            else:
                print(
                    "NAXIS information not found in metadata; interpreting dimensions via "
                    "GDAL's band structure."
                )

        dataset = cls(gdal_dataset)

        return [dataset]

    def __init__(self, gdal_dataset):
        super().__init__(gdal_dataset)

    def get_image_data(self):
        """
        Return a numpy array of the entire image. Since FITS files can be an image cube,
        image band, or spectrum, this function is not gauranteed to return a specific
        dimension.

        The numpy array is configured such that the pixel (x, y) values of band
        b are at element array[b][x][y].

        """
        new_dataset = self.reopen_dataset()
        # Read this github issue as for why we don't use a 'GetVirtualMem...' function here
        # https://github.com/Ehlmann-research-group/WISER/issues/227
        logger.debug("Using GDAL ReadAsArray() isntead of GetVirtualMemArray()")
        try:
            hdul = fits.open(self.get_filepaths()[0])
            np_array = hdul[0].data
            np_array = new_dataset.ReadAsArray()
        except AttributeError:
            hdul = fits.open(self.get_filepaths()[0])
            np_array = hdul[0].data

        return np_array

    def get_image_data_subset(
        self,
        x: int,
        y: int,
        band: int,
        dx: int,
        dy: int,
        dband: int,
        filter_data_ignore_value=True,
    ):
        """
        Gets image subset from x to x+dx, y to y+dy, and band to band+dband.
        The array returned can be dimension 2 or 3. If it is dimension two you
        will want to add a dimension to its front.
        """
        new_dataset = self.reopen_dataset()
        # Read this github issue as for why we don't use a 'GetVirtualMem...' function here
        # https://github.com/Ehlmann-research-group/WISER/issues/227
        logger.debug("Using GDAL ReadAsArray() instead of GetVirtualMemArray()")
        try:
            band_list = [band + 1 for band in range(band, band + dband)]
            hdul = fits.open(self.get_filepaths()[0])
            np_array = hdul[0].data[band : band + dband, y : y + dy, x : x + dx]
            np_array = new_dataset.ReadAsArray(xoff=x, xsize=dx, yoff=y, ysize=dy, band_list=band_list)
        except AttributeError:
            hdul = fits.open(self.get_filepaths()[0])
            np_array = hdul[0].data[band : band + dband, y : y + dy, x : x + dx]

        return np_array


class PDS3_GDALRasterDataImpl(GDALRasterDataImpl):
    GDAL_DRIVERS = ["PDS"]

    # No DATA_EXTENSIONS restriction:  a PDS3 label may be detached (.lbl beside
    # the data) or attached (a single .img), and products in the wild use many
    # extensions.  The driver's label check is the reliable signal here.

    @classmethod
    def try_load_file(cls, path: str, **kwargs) -> ["PDS3_GDALRasterDataImpl"]:
        # Turn on exceptions when calling into GDAL
        gdal.UseExceptions()

        gdal_dataset = gdal.OpenEx(
            path,
            nOpenFlags=gdalconst.OF_READONLY | gdalconst.OF_VERBOSE_ERROR,
            allowed_drivers=["PDS"],
        )

        if gdal_dataset is None:
            raise ValueError(f"Unable to open PDS3 file: {path}")

        return [cls(gdal_dataset)]

    def __init__(self, gdal_dataset):
        super().__init__(gdal_dataset)


class PDS4_GDALRasterDataImpl(GDALRasterDataImpl):
    GDAL_DRIVERS = ["PDS4"]

    # The label is XML; the driver checks the root element, which is a far
    # stronger signal than the .xml extension.

    @classmethod
    def try_load_file(cls, path: str, **kwargs) -> ["PDS4_GDALRasterDataImpl"]:
        # Turn on exceptions when calling into GDAL
        gdal.UseExceptions()

        gdal_dataset = gdal.OpenEx(
            path,
            nOpenFlags=gdalconst.OF_READONLY | gdalconst.OF_VERBOSE_ERROR,
            allowed_drivers=["PDS4"],
        )

        if gdal_dataset is None:
            raise ValueError(f"Unable to open PDS4 file: {path}")

        impl = cls(gdal_dataset)
        impl._report_envi_wavelengths(path, kwargs.get("interactive", True))
        return [impl]

    def __init__(self, gdal_dataset):
        super().__init__(gdal_dataset)

    def _report_envi_wavelengths(self, label_path: str, interactive: bool) -> None:
        """
        Tell the user when this label gives no band wavelengths but an ENVI
        header beside its data file lists them.  CRISM ATO products are like
        this:  the label only references a separate wavelength-table product,
        while ``<name>.hdr`` beside ``<name>.img`` carries the wavelengths, so
        opening the ``.img`` as ENVI gives them.  The data files are the ones
        GDAL resolves from the label's ``File_Area_Observational/File/file_name``.

        Logs a warning; when ``interactive``, also shows it in a message box.
        """
        if any("wavelength" in info for info in self.read_band_info()):
            return

        for data_path in self.get_filepaths():
            if os.path.abspath(data_path) == os.path.abspath(label_path):
                continue
            hdr_path = os.path.splitext(data_path)[0] + ".hdr"
            if not os.path.isfile(hdr_path) or "wavelength" not in envi.load_envi_header(hdr_path):
                continue

            message = (
                f"The PDS4 label {label_path} gives no band wavelengths, but the ENVI header "
                f"{hdr_path} lists them.  Open {data_path} instead to plot spectra against wavelength."
            )
            logger.warning(message)
            if interactive:
                QMessageBox.information(None, "Wavelengths Available", message)
            return


class NetCDF_GDALRasterDataImpl(GDALRasterDataImpl):
    GDAL_DRIVERS = ["netCDF"]

    # No DATA_EXTENSIONS restriction:  the driver identifies on the CDF/HDF5
    # magic, which is stronger than any extension convention.

    _GEOTRANSFORM_KEYS = {"NC_GLOBAL#geotransform", "geotransform"}
    _SRS_KEYS = {"NC_GLOBAL#spatial_ref", "spatial_ref"}

    # Passed as ``spatial_ref`` to open a subdataset with no spatial reference
    # instead of the one GDAL reports for it.  Compared by identity, never read.
    NO_SPATIAL_REF = osr.SpatialReference()

    # The defaults ``np.ma.masked_values`` compares with, which is what
    # RasterDataSet masks the data-ignore value with.  Mirrored here so
    # _validate_fill_separation can check a scaled fill against the same
    # tolerance that will later be used to find it.
    _MASK_RTOL = 1e-05
    _MASK_ATOL = 1e-08

    # Swath bytes one GLT read holds at a time; see _read_ortho.
    _ORTHO_READ_CHUNK_BYTES = 64 * 1024 * 1024

    # Decoded bands kept per dataset by _read_band:  at least three RGB bands
    # of float32 ortho grids up to about 3300 x 3300.
    _BAND_CACHE_BYTES = 128 * 1024 * 1024

    @staticmethod
    def _parse_geotransform_string(key: str, gtr: str) -> Tuple[float, float, float, float, float, float]:
        """Parse the GDAL metadata value of the global geotransform attribute ``key``.

        GDAL renders the attribute as ``"{x0,dx,rx,y0,ry,dy}"``.

        Raises
        ------
        ValueError
            If the value is not six numbers.  A file that declares a geotransform
            WISER cannot read must not open with a different one.
        """
        cleaned = gtr.strip().lstrip("{").rstrip("}")
        parts = [p.strip() for p in cleaned.split(",") if p.strip()]
        if len(parts) == 6:
            try:
                return tuple(float(p) for p in parts)  # type: ignore[return-value]
            except ValueError:
                pass
        raise ValueError(f"netCDF attribute {key} is not a geotransform of six numbers: {gtr!r}")

    @staticmethod
    def _nc_resolve_var(root_ds, var_path: str):
        """Return netCDF4.Variable for 'group1/.../var' path or None."""
        parts = var_path.strip("/").split("/")
        cur = root_ds
        for name in parts[:-1]:
            cur = getattr(cur, "groups", {}).get(name)
            if cur is None:
                return None
        return getattr(cur, "variables", {}).get(parts[-1]) if cur is not None else None

    @staticmethod
    def _score_subdataset(var_path: str, description: str) -> int:
        """Heuristic score for elevation-like layers."""
        name = (var_path or "").lower()
        desc = (description or "").lower()
        keywords = [
            ("reflectance", 5),
            ("refl", 4),
            ("surface_reflectance", 4),
            ("reflectance_img", 3),
            ("refl_img", 2),
            ("sr", 1),
        ]
        score = 0
        for kw, w in keywords:
            if kw in name:
                score += 6 * w
            if kw in desc:
                score += 3 * w
        tokens = [t for t in name.replace("/", " ").replace("_", " ").split() if t]
        for kw, w in keywords:
            if tokens:
                best = max(difflib.SequenceMatcher(None, kw, t).ratio() for t in tokens)
                if best >= 0.72:
                    score += int(best * 10) * w
        return score

    @staticmethod
    def _build_full_subdataset_name(dataset: gdal.Dataset, subdataset_name: str) -> str:
        """
        Construct a full GDAL subdataset string for a given NetCDF dataset.

        Args:
            dataset (gdal.Dataset): The GDAL dataset object for the NetCDF file.
            subdataset_name (str): The short name entered by the user (e.g. "radiance",
                                "flat_field_update", "/location/glt_y").

        Returns:
            str: The full subdataset name in GDAL format, e.g.:
                NETCDF:"/path/to/file.nc":radiance

        Raises:
            ValueError: If ``subdataset_name`` starts with ``NETCDF:`` but is not of
                the ``NETCDF:"<path>":<variable>`` form, or if it is a short name and
                ``dataset`` does not describe an existing file.
        """
        if subdataset_name.startswith("NETCDF:"):
            if NETCDF_SUBDATASET_DESCRIPTOR.fullmatch(subdataset_name) is None:
                raise ValueError(
                    f"NetCDF subdataset descriptor {subdataset_name!r} is not of the "
                    f'form NETCDF:"<path>":<variable>'
                )
            return subdataset_name
        else:
            # Get the filename from the dataset
            file_path = dataset.GetDescription()
            if not file_path or not os.path.isfile(file_path):
                raise ValueError(f"Could not resolve valid file path from dataset: {file_path}")
            return f'NETCDF:"{file_path}":{subdataset_name}'

    @classmethod
    def _auto_open_elevation(
        cls,
        gdal_dataset: gdal.Dataset,
        netcdf_dataset: nc.Dataset,
        subdataset_name: str = None,
    ) -> "NetCDF_GDALRasterDataImpl":
        """
        Non-interactive open:
        - pick an elevation-like subdataset,
        - read wavelengths + units from /sensor_band_parameters variables,
        - read NoData from the chosen variable's attrs,
        - pull SRS/geo-transform from GDAL metadata,
        - construct NetCDF_GDALRasterDataImpl like the dialog path.
        """

        def var_path_of(sd_name: str) -> str:
            # NETCDF:"/path/to/file":group/var  ->  group/var
            return sd_name.split(":")[-1]

        if not subdataset_name:
            subdatasets = gdal_dataset.GetSubDatasets()
            assert subdatasets, "Expected subdatasets"
            best_name, best_desc = max(
                subdatasets,
                key=lambda pair: cls._score_subdataset(var_path_of(pair[0]), pair[1]),
            )
            subdataset_name = best_name
        else:
            subdataset_name = cls._build_full_subdataset_name(gdal_dataset, subdataset_name)
        sub_var_path = var_path_of(subdataset_name)
        subdataset: gdal.Dataset = gdal.Open(subdataset_name)
        assert subdataset is not None, "Chosen subdataset could not be opened"

        # ---- SRS & GeoTransform from GDAL metadata
        md = gdal_dataset.GetMetadata() or {}
        geo_key = next((k for k in cls._GEOTRANSFORM_KEYS if k in md), None)
        geotransform = cls._parse_geotransform_string(geo_key, md[geo_key]) if geo_key else None

        srs = None
        srs_string = next((md[k] for k in cls._SRS_KEYS if k in md), None)
        if srs_string:
            srs = srs_from_wkt(srs_string)

        # ---- Wavelengths and Units (searches all groups/subgroups at any depth)
        wavelengths, wl_unit = extract_netcdf_wavelengths(netcdf_dataset, band_count=subdataset.RasterCount)

        # Validate wavelengths length — drop on mismatch
        if wavelengths is not None and subdataset.RasterCount != len(wavelengths):
            wavelengths = None

        # Final fallback ONLY if we truly couldn't resolve units
        if wl_unit is None:
            wl_unit = u.nanometer

        # ---- Good-wavelength mask (bad bands)
        bad_bands = extract_netcdf_bad_bands(netcdf_dataset, band_count=subdataset.RasterCount)
        if bad_bands is not None and subdataset.RasterCount != len(bad_bands):
            bad_bands = None

        # ---- NoData from the chosen variable's attrs in netCDF
        nodata = None
        nc_var = cls._nc_resolve_var(netcdf_dataset, sub_var_path)
        for attr in (
            "_FillValue",
            "missing_value",
            "data_ignore_value",
            "NoDataValue",
            "no_data_value",
            "nodata",
        ):
            if nc_var is not None and hasattr(nc_var, attr):
                try:
                    nodata = float(np.asarray(getattr(nc_var, attr)).flatten()[0])
                    break
                except Exception:
                    pass
        if nodata is not None:
            for i in range(1, subdataset.RasterCount + 1):
                try:
                    subdataset.GetRasterBand(i).SetNoDataValue(nodata)
                except Exception:
                    pass

        # ---- Construct the same way as dialog.accept()
        return cls(
            subdataset,
            netcdf_dataset,
            subdataset_name,
            srs,
            wl_unit,
            wavelengths,
            geotransform,
            bad_bands=bad_bands,
        )

    @classmethod
    def try_load_file(cls, path: str, subdataset_name: str = None, **kwargs) -> ["NetCDF_GDALRasterDataImpl"]:
        """Open a netCDF file, choosing a subdataset where the file has them.

        A file with no subdatasets -- what GDAL reports for a netCDF holding a
        single data variable -- opens that variable the way a named subdataset
        opens when it is packed, so ``scale_factor`` / ``add_offset`` apply,
        and as the plain :class:`GDALRasterDataImpl` otherwise.

        Raises
        ------
        ValueError
            If a file with no subdatasets has no raster variable, or its
            variable carries a ``scale_factor`` or ``add_offset`` that is not a
            single number.
        """
        # Turn on exceptions when calling into GDAL
        gdal.UseExceptions()

        interactive = kwargs.get("interactive", True)

        # Open the netCDF file
        gdal_dataset = gdal.OpenEx(
            path,
            nOpenFlags=gdalconst.OF_READONLY | gdalconst.OF_VERBOSE_ERROR,
            allowed_drivers=["netCDF"],
        )

        netcdf_dataset = nc.Dataset(path)

        if gdal_dataset is None:
            raise ValueError(f"Unable to open netCDF file: {path}")

        # Check for subdatasets
        subdatasets = gdal_dataset.GetSubDatasets()
        instances_list = []  # List to hold instances of the class
        if subdataset_name:
            instances_list.append(
                cls._auto_open_elevation(gdal_dataset, netcdf_dataset, subdataset_name=subdataset_name)
            )
        elif subdatasets and interactive:
            subdataset_chooser = SubdatasetFileOpenerDialog(gdal_dataset, netcdf_dataset)
            if subdataset_chooser.exec_() == QDialog.Accepted:
                if subdataset_chooser.netcdf_impl is not None:
                    instances_list.append(subdataset_chooser.netcdf_impl)
        elif subdatasets:
            instances_list.append(cls._auto_open_elevation(gdal_dataset, netcdf_dataset))
        else:
            var_name = (
                gdal_dataset.GetRasterBand(1).GetMetadataItem("NETCDF_VARNAME")
                if gdal_dataset.RasterCount
                else None
            )
            if var_name is None:
                raise ValueError(f"netCDF file {path} has no raster variable to open")
            if not cls._is_packed(netcdf_dataset.variables[var_name], path):
                return [GDALRasterDataImpl(gdal_dataset)]
            instances_list.append(
                cls._auto_open_elevation(gdal_dataset, netcdf_dataset, subdataset_name=var_name)
            )

        # An empty list means the user cancelled the subdataset chooser;
        # load_from_file treats that as a decision, not a failure.
        return instances_list

    @staticmethod
    def _is_packed(nc_var: nc.Variable, path: str) -> bool:
        """``True`` when *nc_var* carries ``scale_factor`` or ``add_offset``.

        GDAL reads a string ``scale_factor`` as 1 and an array one as its first
        element, so either would open as wrong values with nothing reporting it.

        Raises
        ------
        ValueError
            If either attribute is not a single number.
        """
        packing = [k for k in ("scale_factor", "add_offset") if k in nc_var.ncattrs()]
        for key in packing:
            value = np.asarray(nc_var.getncattr(key))
            if value.size != 1 or not np.issubdtype(value.dtype, np.number):
                raise ValueError(
                    f"netCDF variable {nc_var.name!r} in {path} has {key} {nc_var.getncattr(key)!r}, "
                    f"which is not a single number, so WISER cannot unpack it"
                )
        return bool(packing)

    def __init__(
        self,
        gdal_dataset: gdal.Dataset,
        netcdf_dataset: nc.Dataset,
        subdataset_name: str,
        spatial_ref: Optional[osr.SpatialReference],
        band_units: Optional[u.Unit],
        wavelengths: Optional[np.ndarray],
        geotransform: Optional[Tuple[float, float, float, float, float, float]],
        bad_bands: List[int] = None,
    ):
        super().__init__(gdal_dataset)
        self._netcdf_dataset = netcdf_dataset
        self._spatial_ref: Optional[osr.SpatialReference] = spatial_ref
        self._wavelength_units: Optional[u.Unit] = band_units
        self._wavelengths: Optional[np.ndarray] = wavelengths
        self._geotransform: Optional[Tuple[float, float, float, float, float, float]] = geotransform
        self._subdataset_name = subdataset_name
        if self._wavelengths is not None:
            assert (
                self._wavelengths.shape[0] == self.gdal_dataset.RasterCount
            ), "Wavelengths and RasterCount must match"
        if bad_bands is not None:
            self._bad_bands = bad_bands
        else:
            self._bad_bands = [1] * self.gdal_dataset.RasterCount
        self._scaling = self._read_scaling()
        self._validate_fill_separation()
        self._glt = self._read_glt()
        self._band_cache: "OrderedDict[int, np.ndarray]" = OrderedDict()
        self._band_cache_bytes = 0
        self._band_cache_lock = threading.Lock()

    def _read_glt(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Return the 0-based swath ``(rows, cols)`` each ortho pixel reads from.

        EMIT products store their variables in raw swath geometry, while the
        global ``geotransform`` and ``spatial_ref`` describe the orthorectified
        grid that the ``location/glt_x`` / ``location/glt_y`` lookup tables map
        into.  The tables hold 1-based column and row indices into the swath as
        stored in this file (an AppEEARS crop indexes its own cropped swath), and
        0 where no swath pixel lands; those ortho pixels are -1 in the result.
        When a GLT applies, the dataset is presented on the ortho grid.

        Returns ``None`` when the file has no ``location/glt_x`` and
        ``location/glt_y``, or when this variable does not span the
        ``location/lat`` swath dimensions.

        Raises
        ------
        ValueError
            If the file has a GLT but no ``location/lat`` to identify the
            swath, the GLT applies but the file declares no global geotransform
            for the ortho grid, or the GLT is inconsistent:  the variable's raster is
            not the ``location/lat`` swath, ``glt_x`` and ``glt_y`` are not
            integer tables of one 2D shape, they disagree on which ortho pixels
            have no source, an index falls outside the swath, or ortho pixels
            with no source exist but the variable has no fill value for them.
        """
        location = self._netcdf_dataset.groups.get("location")
        if location is None or not {"glt_x", "glt_y"} <= set(location.variables):
            return None

        file_path = self._netcdf_dataset.filepath()
        var_path = self._subdataset_name.split(":")[-1]
        nc_var = self._nc_resolve_var(self._netcdf_dataset, var_path)
        lat = location.variables.get("lat")
        if nc_var is None or lat is None:
            raise ValueError(
                f"{file_path} has a GLT but WISER cannot match {var_path!r} to the "
                f"location/lat swath it indexes"
            )
        if not set(lat.dimensions) <= set(nc_var.dimensions):
            return None

        if self._geotransform is None:
            raise ValueError(
                f"{file_path} has a GLT but no global geotransform attribute, so the "
                f"orthorectified grid it maps into is undefined"
            )

        swath_shape = tuple(lat.shape)
        raster_shape = (self.gdal_dataset.RasterYSize, self.gdal_dataset.RasterXSize)
        swath_dim_order = [d for d in nc_var.dimensions if d in lat.dimensions]
        if raster_shape != swath_shape or swath_dim_order != list(lat.dimensions):
            raise ValueError(
                f"{file_path}: {var_path!r} has dimensions {nc_var.dimensions} and raster "
                f"shape {raster_shape}, which is not the location/lat swath "
                f"{lat.dimensions} {swath_shape} its GLT indexes"
            )

        glt_x = location.variables["glt_x"]
        glt_y = location.variables["glt_y"]
        if (
            glt_x.ndim != 2
            or glt_x.shape != glt_y.shape
            or not np.issubdtype(glt_x.dtype, np.integer)
            or not np.issubdtype(glt_y.dtype, np.integer)
        ):
            raise ValueError(
                f"{file_path}: location/glt_x {glt_x.shape} {glt_x.dtype} and location/glt_y "
                f"{glt_y.shape} {glt_y.dtype} must be integer tables of one 2D shape"
            )

        glt_x.set_auto_mask(False)
        glt_y.set_auto_mask(False)
        cols = np.asarray(glt_x[:])
        rows = np.asarray(glt_y[:])

        no_source = cols == 0
        if not np.array_equal(no_source, rows == 0):
            raise ValueError(f"{file_path}: location/glt_x and location/glt_y disagree on which pixels are 0")

        height, width = swath_shape
        out_of_range = ~no_source & ((cols < 1) | (cols > width) | (rows < 1) | (rows > height))
        if out_of_range.any():
            raise ValueError(
                f"{file_path}: {np.count_nonzero(out_of_range)} GLT entries fall outside the "
                f"1-based {height} x {width} swath (glt_y range {rows.min()}..{rows.max()}, "
                f"glt_x range {cols.min()}..{cols.max()})"
            )

        if no_source.any() and self.data_ignore is None:
            raise ValueError(
                f"{file_path}: the GLT leaves ortho pixels without a source, but {var_path!r} "
                f"has no fill value to mark them with"
            )

        return rows - 1, cols - 1

    def _read_ortho(self, x: int, y: int, dx: int, dy: int, band_list: List[int]) -> np.ndarray:
        """Read an ortho-grid window, in stored units, through the GLT.

        Only the swath window spanning the source pixels of the requested ortho
        window is read, :attr:`_ORTHO_READ_CHUNK_BYTES` of it at a time, so a
        whole-cube read holds one band chunk of swath beside the result.  The
        result is shaped like ``ReadAsArray``:  ``(dy, dx)`` for one band, else
        ``(len(band_list), dy, dx)``.  Ortho pixels with no source hold the
        data-ignore value.

        Raises
        ------
        ValueError
            If the window is empty or not wholly inside the ortho grid, as GDAL
            refuses such a window on the swath path.
        """
        width, height = self.get_width(), self.get_height()
        if dx < 1 or dy < 1 or x < 0 or y < 0 or x + dx > width or y + dy > height:
            raise ValueError(
                f"Window x={x} y={y} dx={dx} dy={dy} is not inside the {width} x {height} "
                f"ortho grid of {self._subdataset_name}"
            )

        rows, cols = (a[y : y + dy, x : x + dx] for a in self._glt)
        has_source = rows >= 0
        out = np.empty((len(band_list), dy, dx), dtype=GDALRasterDataImpl.get_elem_type(self))

        if has_source.any():
            src_rows = rows[has_source]
            src_cols = cols[has_source]
            row0 = int(src_rows.min())
            col0 = int(src_cols.min())
            src_rows = src_rows - row0
            src_cols = src_cols - col0
            xsize = int(src_cols.max()) + 1
            ysize = int(src_rows.max()) + 1
            chunk = max(1, self._ORTHO_READ_CHUNK_BYTES // (xsize * ysize * out.itemsize))
            dataset = self.reopen_dataset()
            for start in range(0, len(band_list), chunk):
                bands = band_list[start : start + chunk]
                with self._quiet_gdal_warnings():
                    swath = dataset.ReadAsArray(
                        xoff=col0,
                        yoff=row0,
                        xsize=xsize,
                        ysize=ysize,
                        band_list=[b + 1 for b in bands],
                    )
                swath = swath.reshape(len(bands), ysize, xsize)
                out[start : start + len(bands), has_source] = swath[:, src_rows, src_cols]

        if not has_source.all():
            out[:, ~has_source] = self.data_ignore
        return out[0] if len(band_list) == 1 else out

    def swath_shape(self) -> Optional[Tuple[int, int]]:
        """The ``(rows, columns)`` of the swath behind an ortho grid, or ``None``.

        ``None`` means no GLT applies and the dataset is served in the
        geometry the file stores.
        """
        if self._glt is None:
            return None
        return self.gdal_dataset.RasterYSize, self.gdal_dataset.RasterXSize

    def reopen_dataset(self):
        """Reopen as the base class does, in netCDF row order when a GLT applies.

        GDAL presents a netCDF variable without a y coordinate variable
        bottom-up, while the GLT indexes rows in file order.
        """
        if self._glt is None:
            return super().reopen_dataset()
        with gdal.config_option("GDAL_NETCDF_BOTTOMUP", "NO"):
            return super().reopen_dataset()

    def get_width(self):
        if self._glt is None:
            return super().get_width()
        return self._glt[0].shape[1]

    def get_height(self):
        if self._glt is None:
            return super().get_height()
        return self._glt[0].shape[0]

    def _read_scaling(self) -> Optional[Tuple[float, float]]:
        """Return the ``(scale, offset)`` that converts stored values to physical units.

        netCDF ``scale_factor`` and ``add_offset`` are attributes of a variable, so
        every band of one subdataset carries the same pair even though GDAL exposes
        them per band.  Returns ``None`` when the variable stores physical values
        already, which is the common case and leaves the read path untouched.

        Raises
        ------
        ValueError
            If the bands disagree.  A single subdataset is a single variable, so
            disagreement means the file does not match the netCDF data model, and
            one physical data-ignore value could not describe it.
        """
        pairs = {}
        for band_number in range(1, self.gdal_dataset.RasterCount + 1):
            band = self.gdal_dataset.GetRasterBand(band_number)
            pairs[band_number] = (band.GetScale(), band.GetOffset())

        distinct = set(pairs.values())
        if len(distinct) > 1:
            # Reported per band, in band order:  the pairs are not mutually
            # orderable once one band reports None for a value another gives.
            raise ValueError(
                f"netCDF subdataset {self._subdataset_name!r} reports more than one "
                f"scale_factor/add_offset pair across its bands: {pairs}"
            )

        scale, offset = distinct.pop()
        scale = 1.0 if scale is None else float(scale)
        offset = 0.0 if offset is None else float(offset)
        if scale == 1.0 and offset == 0.0:
            return None
        return scale, offset

    def _validate_fill_separation(self) -> None:
        """Check that the scaled fill can still be told apart from real data.

        :class:`~wiser.raster.dataset.RasterDataSet` masks with
        ``np.ma.masked_values``, which compares within :attr:`_MASK_RTOL` /
        :attr:`_MASK_ATOL` rather than exactly.  A stored fill sits one
        ``scale`` away from its neighboring count, so scaling both leaves the
        fill distinguishable only while that step stays wider than the
        comparison tolerance at the fill's physical magnitude.  A large
        ``add_offset`` over a fine ``scale_factor`` breaks it, and the symptom
        would be real values next to the fill silently masked as fill.

        Raises
        ------
        ValueError
            If the tolerance band around the scaled fill is wide enough to
            swallow an adjacent count.
        """
        if self._scaling is None or self.data_ignore is None:
            return

        scale, _ = self._scaling
        scaled_fill = self.read_data_ignore_value()
        tolerance = self._MASK_ATOL + self._MASK_RTOL * abs(scaled_fill)
        if abs(scale) <= tolerance:
            raise ValueError(
                f"netCDF subdataset {self._subdataset_name!r} packs data too finely for its "
                f"fill value to stay distinguishable:  scale_factor {scale} is inside the "
                f"masking tolerance {tolerance} around the scaled fill {scaled_fill}, so real "
                f"values next to the fill would be masked as fill.  To read it anyway, convert "
                f"the variable outside WISER with `gdal_translate -unscale -ot Float32 "
                f"-a_nodata none` and set the data-ignore value on the result in the Dataset "
                f"Editor."
            )

    def _unscaled_dtype(self) -> np.dtype:
        """The dtype :meth:`_unscale` returns, the narrowest that carries the counts.

        A stored float keeps its own width:  scaling it cannot recover precision
        it never had, and widening a float32 cube to float64 would double what a
        read costs for nothing.  Integers of 16 bits or fewer -- the ``int16``
        packing these products use -- go to ``float32``, which represents every
        such count exactly at half the memory of ``float64``.  Wider integers go
        to ``float64``, because ``int32`` counts above 2**24 are not exactly
        representable in ``float32`` and narrowing them would drop precision
        with nothing reporting it.

        float64 holds every ``int32`` count exactly, and 64-bit counts only up
        to 2**53.  A packed ``int64`` above that is narrowed here, and no wider
        float would help:  at those magnitudes float64's spacing already exceeds
        one ``scale`` step, so adjacent counts are not distinct in physical
        units either.  CF recommends byte, short or int for packed data, which
        stays inside the exact range.
        """
        stored = super().get_elem_type()
        if np.issubdtype(stored, np.floating):
            return stored
        if stored.itemsize <= 2:
            return np.dtype(np.float32)
        return np.dtype(np.float64)

    def _apply_scaling(self, values: np.ndarray) -> np.ndarray:
        """Apply the stored transform in one dtype and one operation order.

        Both the data and the data-ignore value are scaled through here, which
        is load-bearing rather than tidy:  the masking in ``RasterDataSet``
        compares pixels against the reported ignore value, so the scaled
        sentinel has to come out of the same arithmetic as the scaled fill
        pixels for the two to still compare equal.
        """
        scale, offset = self._scaling
        dtype = self._unscaled_dtype()
        out = values.astype(dtype)
        out *= dtype.type(scale)
        out += dtype.type(offset)
        return out

    def _unscale(self, arr: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """Convert stored values to physical units.

        Returns *arr* unchanged when the variable is unscaled, which is the
        common case and leaves the read path as it was.  Otherwise the result
        is the dtype :meth:`_unscaled_dtype` names.
        """
        if self._scaling is None or arr is None:
            return arr

        return self._apply_scaling(arr)

    def get_elem_type(self) -> np.dtype:
        """The dtype the read methods return, which is not the dtype the file stores.

        A scaled variable reads back as :meth:`_unscaled_dtype`.  Reporting the
        stored integer type would be wrong in a way that destroys data:  the
        export paths ask for this type and cast the read array to it, so a
        physical reflectance would truncate to zero on the way out.
        """
        if self._scaling is None:
            return super().get_elem_type()
        return self._unscaled_dtype()

    def reads_are_transformed(self) -> bool:
        """``True`` when the read methods disagree with :attr:`gdal_dataset`."""
        return self._scaling is not None or self._glt is not None

    def read_data_ignore_value(self) -> Optional[Number]:
        """The fill value in the units :meth:`_unscale` returns, not the stored units.

        The stored fill goes through the same arithmetic as the data, so callers
        comparing against it still match.  Returning the raw fill here would let
        every fill pixel through as an ordinary physical value.
        """
        raw = super().read_data_ignore_value()
        if raw is None or self._scaling is None:
            return raw

        return float(self._apply_scaling(np.asarray(raw)))

    @contextmanager
    def _quiet_gdal_warnings(self):
        # Install a thread-local handler that drops all errors and warnings
        gdal.PushErrorHandler("CPLQuietErrorHandler")  # :contentReference[oaicite:0]{index=0}
        try:
            yield
        finally:
            gdal.PopErrorHandler()

    def get_image_data(self):
        """
        Returns a numpy 3D array of the entire image cube.

        The numpy array is configured such that the pixel (x, y) values of band
        b are at element array[b][x][y].

        This uses a context manager to quiet netcdf specific gdal warnings that
        are extraneous
        """
        if self._glt is not None:
            arr = self._read_ortho(0, 0, self.get_width(), self.get_height(), list(range(self.num_bands())))
        else:
            with self._quiet_gdal_warnings():
                arr = super().get_image_data()
        return self._unscale(arr)

    def get_image_data_subset(
        self,
        x: int,
        y: int,
        band: int,
        dx: int,
        dy: int,
        dband: int,
        filter_data_ignore_value=True,
    ):
        """
        Gets image subset from x to x+dx, y to y+dy, and band to band+dband.
        The array returned can be dimension 2 or 3. If it is dimension two you
        will want to add a dimension to its front.

        This uses a context manager to quiet netcdf specific gdal warnings that
        are extraneous
        """
        if self._glt is not None:
            arr = self._read_ortho(x, y, dx, dy, list(range(band, band + dband)))
        else:
            with self._quiet_gdal_warnings():
                arr = super().get_image_data_subset(x, y, band, dx, dy, dband, filter_data_ignore_value)
        return self._unscale(arr)

    def _read_band(self, band_index: int) -> np.ndarray:
        """Return a copy of one band on the dataset's grid, in physical units, unmasked.

        Decoding a band of a compressed netCDF variable costs seconds on a full
        EMIT granule, and the display panes and the Stretch Builder each ask for
        the same bands (#343), so decoded bands are kept, most recently used
        last, up to :attr:`_BAND_CACHE_BYTES` in total.  A band larger than that
        is returned but not kept.  Entries precede masking, so a data-ignore
        change never makes one stale.  Every call returns a new array that the
        caller may modify.

        Raises
        ------
        RuntimeError
            If GDAL has no band ``band_index``; nothing is kept for it.
        """
        with self._band_cache_lock:
            arr = self._band_cache.get(band_index)
            if arr is not None:
                self._band_cache.move_to_end(band_index)
                return arr.copy()

            if self._glt is not None:
                arr = self._read_ortho(0, 0, self.get_width(), self.get_height(), [band_index])
            else:
                with self._quiet_gdal_warnings():
                    arr = super().get_band_data(band_index)
            arr = self._unscale(arr)

            if arr.nbytes <= self._BAND_CACHE_BYTES:
                self._band_cache[band_index] = arr
                self._band_cache_bytes += arr.nbytes
                while self._band_cache_bytes > self._BAND_CACHE_BYTES:
                    _, evicted = self._band_cache.popitem(last=False)
                    self._band_cache_bytes -= evicted.nbytes
            return arr.copy()

    def get_band_data(self, band_index, filter_data_ignore_value=True):
        """
        Returns a numpy 2D array of the specified band's data.  The first band
        is at index 0.

        The numpy array is configured such that the pixel (x, y) values are at
        element array[x][y].

        The band is unmasked and comes from the decoded-band cache that
        :meth:`_read_band` describes; ``filter_data_ignore_value`` is not used.
        """
        return self._read_band(band_index)

    def sample_band_data(self, band_index, sample_factor: int):
        """
        Returns a numpy 2D array of the specified band's data but resampled.
        The first band is at index 0.

        This uses a context manager to quiet netcdf specific gdal warnings that
        are extraneous
        """
        if self._glt is not None:
            band = self._read_band(band_index)
            height, width = band.shape
            return band[::sample_factor, ::sample_factor][: height // sample_factor, : width // sample_factor]
        with self._quiet_gdal_warnings():
            arr = super().sample_band_data(band_index, sample_factor)
        return self._unscale(arr)

    def get_all_bands_at(self, x, y):
        """
        Returns a numpy 1D array of the values of all bands at the specified
        (x, y) coordinate in the raster data.

        This uses a context manager to quiet netcdf specific gdal warnings that
        are extraneous
        """
        if self._glt is not None:
            arr = self._read_ortho(x, y, 1, 1, list(range(self.num_bands()))).reshape(-1)
        else:
            with self._quiet_gdal_warnings():
                arr = super().get_all_bands_at(x, y)
        return self._unscale(arr)

    def get_multiple_band_data(self, band_list_orig: List[int]) -> np.ndarray:
        """
        Returns a numpy 3D array of all the x & y values at the specified bands.

        This uses a context manager to quiet netcdf specific gdal warnings that
        are extraneous
        """
        if self._glt is not None:
            arr = self._read_ortho(0, 0, self.get_width(), self.get_height(), list(band_list_orig))
        else:
            with self._quiet_gdal_warnings():
                arr = super().get_multiple_band_data(band_list_orig)
        return self._unscale(arr)

    def get_all_bands_at_rect(self, x: int, y: int, dx: int, dy: int):
        """
        Returns a numpy 3D array of the values of all bands at the specified
        rectangle in the raster data.

        This uses a context manager to quiet netcdf specific gdal warnings that
        are extraneous
        """
        if self._glt is not None:
            arr = self._read_ortho(x, y, dx, dy, list(range(self.num_bands())))
            if arr.ndim == 2:
                arr = arr[np.newaxis, :, :]
        else:
            with self._quiet_gdal_warnings():
                arr = super().get_all_bands_at_rect(x, y, dx, dy)
        return self._unscale(arr)

    def get_filepaths(self):
        """
        Returns the paths and filenames of all files associated with this raster
        dataset.  This will be an empty list (not None) if the data is in-memory
        only.
        """
        if self._subdataset_name is None:
            return []

        return [self._subdataset_name]

    def read_spatial_ref(self):
        """Return the declared spatial reference, else GDAL's for the subdataset.

        A ``spatial_ref`` of ``None`` at construction means none was declared, so
        GDAL's is used.  :attr:`NO_SPATIAL_REF` means the user declined one, so
        there is none.  A decline is not saved with a project:  reopening one
        opens the subdataset non-interactively, with GDAL's spatial reference.
        """
        if self._spatial_ref is self.NO_SPATIAL_REF:
            return None
        if self._spatial_ref is not None:
            return self._spatial_ref
        return super().read_spatial_ref()

    def read_band_unit(self):
        return self._wavelength_units

    def read_data_quantity(self) -> Optional[str]:
        """
        Returns the opened variable's ``long_name`` and ``units`` attributes,
        combined by :func:`data_quantity_label`.

        Raises
        ------
        ValueError
            If the subdataset's variable cannot be found in the file, or either
            attribute is not a string.
        """
        var_path = self._subdataset_name.split(":")[-1]
        nc_var = self._nc_resolve_var(self._netcdf_dataset, var_path)
        if nc_var is None:
            raise ValueError(f"{self._netcdf_dataset.filepath()} has no variable {var_path!r}")

        attrs = {}
        for key in ("long_name", "units"):
            value = nc_var.getncattr(key) if key in nc_var.ncattrs() else None
            if value is not None and not isinstance(value, str):
                raise ValueError(f"{var_path!r} attribute {key!r} is not a string:  {value!r}")
            attrs[key] = value
        return data_quantity_label(attrs["long_name"], attrs["units"])

    def read_band_info(self):
        band_info = []

        has_band_names = False
        if "sensor_band_parameters" in self._netcdf_dataset.groups:
            md = list(self._netcdf_dataset.groups["sensor_band_parameters"].variables.keys())
            has_band_names = "observation_bands" in md

        for band_index in range(1, self.gdal_dataset.RasterCount + 1):
            band = self.gdal_dataset.GetRasterBand(band_index)

            info = {"index": band_index - 1, "description": band.GetDescription()}

            if self._wavelengths is not None:
                wl_value = self._wavelengths[band_index - 1]
                wl_str = str(wl_value)
                wl_units = self._wavelength_units.to_string()

                info["wavelength_str"] = wl_str
                info["wavelength_units"] = wl_units
                try:
                    wavelength = make_spectral_value(wl_value, wl_units)
                    info["wavelength"] = wavelength
                except:
                    # Log this error in case anyone needs to debug it.
                    logger.warn(
                        "Couldn't parse wavelength info for GDAL "
                        + f"dataset band {band_index - 1}:  "
                        + f'value "{wl_str}", units "{wl_units}"'
                    )

                # If the raw metadata doesn't actually have band names, generate
                # a band name/description from the wavelength information, since
                # the GDAL info is a bit ridiculously formatted.
                if not has_band_names:
                    if "wavelength" in info:
                        info["description"] = "{0:0.02f}".format(info["wavelength"])
                    else:
                        # NOTE:  Using 0-based index, not 1-based index!
                        info["description"] = f"Band {band_index - 1}"

            band_info.append(info)

        return band_info

    def read_geo_transform(self) -> Tuple:
        """Return the file-declared global geotransform, else GDAL's for the subdataset.

        GDAL derives a geotransform from CF coordinate variables, and reports the
        identity transform when the subdataset has no georeferencing, which is
        how every GDAL-backed dataset in WISER signals "not georeferenced".
        """
        with self._quiet_gdal_warnings():
            if self._geotransform is not None:
                return self._geotransform
            return super().read_geo_transform()

    def get_wkt_spatial_reference(self) -> Optional[str]:
        with self._quiet_gdal_warnings():
            if self._spatial_ref is self.NO_SPATIAL_REF:
                return None
            if self._spatial_ref:
                return self._spatial_ref.ExportToWkt()
            return super().get_wkt_spatial_reference()

    def read_bad_bands(self) -> List[int]:
        return self._bad_bands


class JP2_GDALRasterDataImpl(GDALRasterDataImpl):
    @classmethod
    def get_gdal_drivers(cls) -> List[str]:
        """
        JPEG2000 support depends on the GDAL build, so the driver list is
        resolved at run time rather than declared statically.  If the build has
        no JPEG2000 driver this returns empty, and :meth:`identify` correctly
        reports that this format cannot be used.
        """
        return cls.get_jpeg2000_drivers()

    @classmethod
    def identify(cls, path: str) -> Confidence:
        # Unlike the catch-all, an empty driver list here means "this build
        # cannot read JPEG2000", which is a definite no rather than no opinion.
        if not cls.get_gdal_drivers():
            return Confidence.NO
        return super().identify(path)

    @classmethod
    def get_jpeg2000_drivers(cls):
        driver_names = [gdal.GetDriver(i).ShortName for i in range(gdal.GetDriverCount())]
        jpeg2000_drivers = []
        # JP2OpenJPEG and JPEG2000 are apparently suppose to be included on the conda-forge build
        # of gdal but they are not.
        for drv in ["JP2OpenJPEG", "JP2ECW", "JP2KAK", "JPEG2000"]:
            if drv in driver_names:
                jpeg2000_drivers.append(drv)
        return jpeg2000_drivers

    @classmethod
    def get_load_filename(cls, path: str) -> str:
        # For JP2 files, there's no need to adjust the path
        return path

    @classmethod
    def try_load_file(cls, path: str, **kwargs) -> ["JP2_GDALRasterDataImpl"]:
        # Turn on exceptions when calling into GDAL
        gdal.UseExceptions()
        load_path = cls.get_load_filename(path)
        allowed_drivers = cls.get_jpeg2000_drivers()
        if not allowed_drivers:
            raise ValueError("No JPEG2000 drivers are available in GDAL.")

        for driver in allowed_drivers:
            try:
                gdal_dataset = gdal.OpenEx(
                    load_path,
                    nOpenFlags=gdalconst.OF_READONLY | gdalconst.OF_VERBOSE_ERROR,
                    allowed_drivers=[driver],
                )
                if gdal_dataset is not None:
                    logger.debug(f"Opened {load_path} with driver {driver}")
                    return [cls(gdal_dataset)]
            except RuntimeError as e:
                logger.debug(f"Failed to open {load_path} with driver {driver}: {e}")
                continue

        raise ValueError(f"Unable to open {load_path} as a JPEG2000 file using drivers {allowed_drivers}")

    def __init__(self, gdal_dataset):
        super().__init__(gdal_dataset)


class ENVI_GDALRasterDataImpl(GDALRasterDataImpl):
    GDAL_DRIVERS = ["ENVI"]

    # An ENVI dataset is a header plus a separately-named data file.  The data
    # file commonly has no extension at all, or .img, or .dat; they are tried in
    # that order when the user selects the .hdr.
    #
    # This list also excludes:  because GDAL's ENVI driver claims any file with
    # a same-stem .hdr beside it, without this restriction ENVI would identify
    # an unrelated scene.tif sitting next to scene.hdr.
    DATA_EXTENSIONS = ("", ".img", ".dat")
    SIDECAR_EXTENSIONS = (".hdr",)

    @classmethod
    def try_load_file(cls, path: str, **kwargs) -> ["ENVI_GDALRasterDataImpl"]:
        # Turn on exceptions when calling into GDAL
        gdal.UseExceptions()

        load_path = cls.get_load_filename(path)
        gdal_dataset = gdal.OpenEx(
            load_path,
            nOpenFlags=gdalconst.OF_READONLY | gdalconst.OF_VERBOSE_ERROR,
            allowed_drivers=["ENVI"],
        )

        if gdal_dataset is None:
            raise ValueError(f"Unable to open ENVI file: {load_path}")

        return [cls(gdal_dataset)]

    @staticmethod
    def get_save_filenames(path: str) -> List[str]:
        """
        Returns ``[img_path, hdr_path]``, the two files an ENVI save to ``path``
        writes.  The save-filename may not yet exist.

        The filename (the last component of ``path``) must be one of:

        *   ``name`` with no extension:  writes ``name`` and ``name.hdr``.
        *   ``name.img``:  writes ``name.img`` and ``name.hdr``.
        *   ``name.hdr``:  writes ``name.img`` and ``name.hdr``.

        Extensions are matched case-insensitively, and the data file is always
        written with a lowercase ``.img`` so it can be found again on a
        case-sensitive filesystem.  The header is always named ``name.hdr``,
        which is what GDAL's ENVI driver writes by default:  the extension after
        the last "." is replaced, so ``my.ndvi.img`` writes ``my.ndvi.hdr``.

        A ``ValueError`` is raised for any other extension (e.g. ``.tif``,
        ``.bsq``, or ``my.ndvi.result``), and for a filename that is empty or
        starts with ".", since none of these can be written as ENVI under the
        given name.
        """
        dirname, basename = os.path.split(path)
        idx = basename.rfind(".")
        if idx == -1:
            stem, ext = basename, ""
        else:
            stem, ext = basename[:idx], basename[idx:]

        if not stem:
            raise ValueError(f'"{basename}" is not a valid ENVI save filename')

        if ext.lower() in (".hdr", ".img"):
            img_path = os.path.join(dirname, stem + ".img")
        elif ext == "":
            img_path = path
        else:
            raise ValueError(
                f'Cannot save ENVI data as "{basename}":  the filename must have '
                + 'no extension, or end in ".img" or ".hdr"'
            )

        return [img_path, os.path.join(dirname, stem + ".hdr")]

    @staticmethod
    def save_dataset_as(
        src_dataset: "RasterDataSet",
        path: str,
        options: Optional[Dict[str, Any]] = None,
        progress: Optional[ProgressReporter] = None,
    ) -> "ENVI_GDALRasterDataImpl":
        # A no-op reporter keeps this callable from non-GUI/test contexts without
        # threading a real reporter through every caller.
        progress = progress or ProgressReporter()

        img_path, hdr_path = ENVI_GDALRasterDataImpl.get_save_filenames(path)

        def map_default_display_bands(display_bands, include_bands):
            # Build a mapping of source-image band-indexes to
            # destination-image band-indexes
            src_to_dst_mapping = []
            dst_i = 0
            for include_band in include_bands:
                src_to_dst_mapping.append(dst_i)
                if include_band:
                    dst_i += 1

            # Use the mapping to map each band to the appropriate result band.
            display_bands = [src_to_dst_mapping[b] for b in display_bands]
            return display_bands

        if options is None:
            options = {}

        # Turn on exceptions when calling into GDAL
        gdal.UseExceptions()
        gdal.SetConfigOption("GDAL_PAM_ENABLED", "NO")

        # TODO(donnie):  Pull important values from source dataset.  If the
        #     "options" argument is also specified, use that to override the
        #     source dataset's values.

        src_description = src_dataset.get_description()

        src_width = src_dataset.get_width()
        src_height = src_dataset.get_height()
        src_bands = src_dataset.num_bands()

        src_default_display_bands = src_dataset.default_display_bands()

        src_bad_bands = src_dataset.get_bad_bands()
        src_data_ignore = src_dataset.get_data_ignore_value()

        dst_description = options.get("description", src_description)

        dst_width = options.get("width", src_width)
        dst_height = options.get("height", src_height)

        src_offset_x = options.get("left", 0)
        src_offset_y = options.get("top", 0)

        # Make sure the "width" and "left" values make sense

        if src_offset_x < 0 or src_offset_x >= src_width:
            raise ValueError(f'"left" value {src_offset_x} is outside source image width {src_width}')

        if dst_width < 0:
            raise ValueError(f'"width" value {dst_width} cannot be negative')

        if src_offset_x + dst_width > src_width:
            raise ValueError(
                f'Sum of "left" value {src_offset_x} and '
                + f'"width" value {dst_width} is outside of '
                + f"source image-width {src_width}"
            )

        # Make sure the "height" and "top" values make sense

        if src_offset_y < 0 or src_offset_y >= src_height:
            raise ValueError(f'"top" value {src_offset_y} is outside source image height {src_height}')

        if dst_height < 0:
            raise ValueError(f'"height" value {dst_height} cannot be negative')

        if src_offset_y + dst_height > src_height:
            raise ValueError(
                f'Sum of "top" value {src_offset_y} and '
                + f'"height" value {dst_height} is outside of '
                + f"source image-height {src_height}"
            )

        dst_data_ignore = options.get("data_ignore", src_data_ignore)

        dst_bands = src_bands
        dst_include_bands = options.get("include_bands")
        if dst_include_bands is not None:
            # Compute how many bands there will be in the destination image
            dst_bands = sum([1 if b else 0 for b in dst_include_bands])

        else:
            # Make a simple "include bands" array that includes all source bands
            dst_include_bands = [True] * src_bands

        # Note:  At this point, the display-bands values are in terms of the
        # source image's bands, not the destination image's bands, as some bands
        # may be excluded from the destination image.  We will resolve that next.

        dst_default_display_bands = options.get("default_display_bands", src_default_display_bands)

        if dst_default_display_bands is not None and dst_bands != src_bands:
            # Some bands are excluded from the destination image.  Recompute the
            # default display bands with the proper indexes.
            dst_default_display_bands = map_default_display_bands(
                dst_default_display_bands, dst_include_bands
            )

        elem_type = src_dataset.get_elem_type()
        gdal_elem_type, band_write_dtype = numpy_dtype_to_gdal_export_types(elem_type)
        if band_write_dtype == np.dtype(np.int8):
            # ENVI has no signed 8-bit type; int16 holds every int8 value and ignore value.
            gdal_elem_type, band_write_dtype = gdal.GDT_Int16, np.dtype(np.int16)

        # logger.debug('Destination raster image values:\n' +
        #     f'width={dst_width}, height={dst_height}\n' +
        #     f'data-ignore={dst_data_ignore}\n' +)

        # From the GDAL documentation for the ENVI Driver:
        #
        # Creation Options:
        #
        # *   INTERLEAVE=BSQ/BIP/BIL: Force the generation specified type of
        #     interleaving. BSQ – band sequential (default), BIP — data
        #     interleaved by pixel, BIL – data interleaved by line.
        #
        # *   SUFFIX=REPLACE/ADD: Force adding “.hdr” suffix to supplied
        #     filename, e.g. if user selects “file.bin” name for output dataset,
        #     “file.bin.hdr” header file will be created. By default header file
        #     suffix replaces the binary file suffix, e.g. for “file.bin” name
        #     “file.hdr” header file will be created.

        # Use the ENVI GDAL driver to output the data, then create a separate
        # header file since GDAL doesn't understand most of the ENVI attributes.

        driver = gdal.GetDriverByName("ENVI")
        driver_options: List[str] = ["INTERLEAVE=BSQ"]
        logger.debug(
            f'driver.Create("{img_path}", {dst_width}, {dst_height}, '
            + f"{dst_bands}, {gdal_elem_type}, {driver_options})"
        )

        dst_gdal_dataset = driver.Create(
            img_path, dst_width, dst_height, dst_bands, gdal_elem_type, driver_options
        )

        if is_dataset_georeferenced(src_dataset):
            # Set the spatial reference and geotransform on the destination dataset
            # This sets the 'map info' meta data variable when we create the envi
            # header file below
            src_spatial_ref: osr.SpatialReference = src_dataset.get_spatial_ref()
            src_projection = src_spatial_ref.ExportToWkt()
            dst_gdal_dataset.SetProjection(src_projection)

            src_geotransform = src_dataset.get_geo_transform()
            # Adjust geotransform for the subset
            subset_geotransform = (
                src_geotransform[0] + src_offset_x * src_geotransform[1] + src_offset_y * src_geotransform[2],
                src_geotransform[1],
                src_geotransform[2],
                src_geotransform[3] + src_offset_x * src_geotransform[4] + src_offset_y * src_geotransform[5],
                src_geotransform[4],
                src_geotransform[5],
            )
            dst_gdal_dataset.SetGeoTransform(subset_geotransform)

        # if dst_default_display_bands is not None:
        #     str_default_display_bands = '{' + ','.join([str(b) for b in dst_default_display_bands]) + '}'
        #     print(f'Setting default display bands to {str_default_display_bands}')
        #     dst_gdal_dataset.SetMetadataItem('default_bands', str_default_display_bands, 'ENVI')

        # TODO(donnie):  This doesn't seem to work.  Trying to set it on the bands.
        #     See note below - trying to set it on the bands fails with an error.
        # if dst_data_ignore is not None:
        #     print(f'Setting data-ignore value to {dst_data_ignore}')
        #     dst_gdal_dataset.SetMetadataItem('data_ignore_value', f'{dst_data_ignore}', 'ENVI')

        dst_wavelengths = []
        dst_wavelength_units = options.get("wavelength_units")
        dst_bad_bands = []
        dst_index = 1

        # Band writes dominate the runtime; reserve a small slice for the trailing
        # header write so the reported progress reaches 1.0 only once we are done.
        bands_progress, header_progress = progress.split((0.97, "Saving bands"), (0.03, "Writing header"))

        chunk_size = 0
        bands_written = 0
        try:
            for band_info in src_dataset.band_list():
                # Cooperative cancellation checkpoint at each band boundary.
                bands_progress.raise_if_cancelled()

                src_index = band_info["index"]

                # If band is to be excluded, continue.
                if not dst_include_bands[src_index]:
                    # print(f'Skipping source-band {src_index}; excluded from destination.')
                    continue

                dst_band = dst_gdal_dataset.GetRasterBand(dst_index)
                src_data = src_dataset.get_band_data(src_index)

                # Apply spatial subsetting here

                # print(f'Source-array shape:  {src_data.shape}')
                dst_data = src_data[
                    src_offset_y : src_offset_y + dst_height,
                    src_offset_x : src_offset_x + dst_width,
                ]
                # print(f"Destination-array size: {dst_data.size}")
                # print(f'Destination-array shape:  {dst_data.shape}')
                if dst_data.dtype != band_write_dtype:
                    dst_data = np.asarray(dst_data, dtype=band_write_dtype)
                dst_band.WriteArray(dst_data, 0, 0)
                chunk_size += dst_data.size
                if chunk_size >= CHUNK_WRITE_SIZE:
                    chunk_size = 0
                    dst_gdal_dataset.FlushCache()

                bands_written += 1
                bands_progress.report(bands_written, dst_bands, f"Saving band {bands_written} of {dst_bands}")

                # Metadata for the band

                # TODO(donnie):  This fails with an error.  Not supported by ENVI format?
                # if dst_data_ignore is not None:
                #     dst_band.SetNoDataValue(float(dst_data_ignore))

                if "wavelength_str" in band_info:
                    dst_wavelengths.append(band_info["wavelength_str"])

                    if dst_wavelength_units is None:
                        dst_wavelength_units = band_info["wavelength_units"]

                    # TODO(donnie):  This check doesn't play well when we are
                    #     _changing_ the unit-type from the source dataset's unit-
                    #     type to some other unit-type.  Not sure of the best
                    #     solution
                    # else:
                    #     if band_info['wavelength_units'] != dst_wavelength_units:
                    #         print('WARNING:  wavelength_units differs across bands')

                dst_bad_bands.append(src_bad_bands[src_index])

                dst_index += 1
        except ProgressCancelled:
            # (Rebind to None rather than `del` so the name stays bound for the
            # linter's control-flow analysis on the normal path below.)
            dst_gdal_dataset = None
            for fname in (img_path, hdr_path):
                try:
                    os.remove(fname)
                except OSError:
                    pass
            raise

        # Make sure all the data is written to the file.
        dst_gdal_dataset.FlushCache()
        del dst_gdal_dataset

        header_progress.report_fraction(1.0, "Writing header")

        # Generate the header file now, replacing the one GDAL wrote.
        dst_metadata = {}

        # Read in the GDAL-generated metadata, and copy over the data-format
        # specific configuration values.
        gdal_metadata = envi.load_envi_header(hdr_path)
        for name in [
            "samples",
            "lines",
            "bands",
            "header offset",
            "file type",
            "data type",
            "interleave",
            "byte order",
        ]:
            dst_metadata[name] = gdal_metadata[name]

        # If the value is None, the ENVI header-writer will skip them.
        dst_metadata["description"] = dst_description
        dst_metadata["default bands"] = dst_default_display_bands
        dst_metadata["data ignore value"] = dst_data_ignore

        if is_dataset_georeferenced(src_dataset):
            map_info = gdal_metadata["map info"]
            dst_metadata["map info"] = map_info
            dst_metadata["coordinate system string"] = "{" + src_dataset.get_spatial_ref().ExportToWkt() + "}"

        # If we have wavelengths, store the wavelength metadata
        if len(dst_wavelengths) == dst_bands:
            dst_metadata["wavelength"] = dst_wavelengths
            dst_metadata["wavelength units"] = envi.wiser_unitstr_to_envi_str(dst_wavelength_units)

        else:
            print(
                f"WARNING:  # bands with wavelengths {len(dst_wavelengths)}"
                + f" doesn't match total # of bands {dst_bands}"
            )

        # Bad bands - only write it if any bands are actually bad
        if 0 in dst_bad_bands:
            dst_metadata["bbl"] = dst_bad_bands

        envi.write_envi_header(hdr_path, dst_metadata)

        # TODO(donnie):  Maybe reopen the file and return a dataset-impl for it.
        # dst_dataset_impl = ENVI_GDALRasterDataImpl(dst_gdal_dataset)
        # return dst_dataset_impl

    def __init__(self, gdal_dataset):
        super().__init__(gdal_dataset)

        md = self.gdal_dataset.GetMetadata("ENVI")
        logger.info(f"ENVI metadata is:\n{pprint.pformat(md)}")

    def read_description(self) -> Optional[str]:
        """
        Returns a description of the dataset that might be specified in the
        raster file's metadata.  A missing description is indicated by the empty
        string "".
        """
        desc = None
        md = self.gdal_dataset.GetMetadata("ENVI")
        if "description" in md:
            desc = md["description"].strip()
            if desc[0] == "{" and desc[-1] == "}":
                desc = desc[1:-1].strip()

            if len(desc) == 0:
                desc = None

        return desc

    def read_band_unit(self) -> Optional[u.Unit]:
        band = self.gdal_dataset.GetRasterBand(1)
        gdal_metadata = band.GetMetadata()
        wl_units = gdal_metadata.get("wavelength_units")
        if wl_units:
            return get_spectral_unit(wl_units)
        else:
            return None

    def read_band_info(self) -> List[Dict[str, Any]]:
        """
        A helper function to retrieve details about the raster bands.  The
        raster data is also sanity-checked, since there are some things we just
        don't handle:
        *   All raster bands have the same dimensions and data type
        """
        band_info = []

        md = self.gdal_dataset.GetMetadata("ENVI")
        has_band_names = "band names" in md

        # Note:  GDAL indexes bands from 1, not 0.
        for band_index in range(1, self.gdal_dataset.RasterCount + 1):
            band = self.gdal_dataset.GetRasterBand(band_index)

            info = {"index": band_index - 1, "description": band.GetDescription()}

            gdal_metadata = band.GetMetadata()
            if "wavelength" in gdal_metadata and "wavelength_units" in gdal_metadata:
                wl_str = gdal_metadata["wavelength"]
                wl_units = gdal_metadata["wavelength_units"]

                info["wavelength_str"] = wl_str
                info["wavelength_units"] = wl_units

                # This could fail if the wavelength isn't a float, or if the
                # units aren't recognized
                try:
                    wl_value = float(wl_str)
                    wavelength = make_spectral_value(wl_value, wl_units)
                    # TODO(donnie):  Why is everything converted to nanometers?
                    # wavelength = convert_spectral(wavelength, u.nm)
                    info["wavelength"] = wavelength
                except:
                    # Log this error in case anyone needs to debug it.
                    logger.warn(
                        "Couldn't parse wavelength info for GDAL "
                        + f"dataset band {band_index - 1}:  "
                        + f'value "{wl_str}", units "{wl_units}"'
                    )

                # If the raw metadata doesn't actually have band names, generate
                # a band name/description from the wavelength information, since
                # the GDAL info is a bit ridiculously formatted.
                if not has_band_names:
                    if "wavelength" in info:
                        info["description"] = "{0:0.02f}".format(info["wavelength"])
                    else:
                        # NOTE:  Using 0-based index, not 1-based index!
                        info["description"] = f"Band {band_index - 1}"

            band_info.append(info)

        return band_info

    def read_default_display_bands(self) -> Union[Tuple[int], Tuple[int, int, int]]:
        """
        Returns a list of integer indexes, specifying the default bands for
        display.  If the list has 3 values, these are displayed using the red,
        green and blue channels of an image.  If the list has 1 value, the band
        is displayed as grayscale.

        If the raster data specifies no default bands, the return value is None.
        """
        md = self.gdal_dataset.GetMetadata("ENVI")
        if "default_bands" in md:
            s = md["default_bands"].strip()
            if s[0] != "{" or s[-1] != "}":
                raise ValueError(f"ENVI file has unrecognized format for default bands:  {s}")

            # Convert all numbers in the band-list to integers, and return it.
            b = [int(v) for v in s[1:-1].split(",")]
            return b

        return None

    def read_data_quantity(self) -> Optional[str]:
        """
        Returns the y-axis title of the ENVI ``z plot titles`` header field and
        the ``data units`` field, combined by :func:`data_quantity_label`.
        ``z plot titles`` lists the x-axis title, then the y-axis title after
        the first comma; with no comma it holds only the x-axis title.
        """
        md = self.gdal_dataset.GetMetadata("ENVI")

        y_title = None
        titles = md.get("z_plot_titles", "").strip()
        if titles.startswith("{") and titles.endswith("}"):
            titles = titles[1:-1]
        if "," in titles:
            y_title = titles.split(",", 1)[1]

        return data_quantity_label(y_title, md.get("data_units"))

    def read_data_ignore_value(self):
        """
        Returns the number that indicates a value to be ignored in the dataset.
        If this value is unknown or unspecified in the data, None is returned.
        """
        md = self.gdal_dataset.GetMetadata("ENVI")
        if "data_ignore_value" in md:
            return float(md["data_ignore_value"])

        return None

    def read_bad_bands(self):
        """
        Returns a "bad band list" as a list of 0 or 1 integer values, with the
        same number of elements as the total number of bands in the dataset.
        A value of 0 means the band is "bad," and a value of 1 means the band is
        "good."
        """
        md = self.gdal_dataset.GetMetadata("ENVI")
        if "bbl" in md:
            # Make sure all values are integers.

            s = md["bbl"].strip()
            if s[0] != "{" and s[-1] != "}":
                raise ValueError('Unrecognized format for ENVI bad bands:  "{s}"')

            s = s[1:-1]
            parts = s.split(",")
            bad_bands = [int(float(v.strip())) for v in parts]
        else:
            # We don't have a bad-band list, so just make one up with all 1s.
            bad_bands = [1] * self.num_bands()

        return bad_bands


class NumPyRasterDataImpl(RasterDataImpl):
    def __init__(self, arr: np.ndarray):
        # Expects array in shape [b][y][x]
        self._arr = arr

    def get_format(self) -> str:
        """Returns a string describing the raster data format."""
        return "NumPy"

    def get_filepaths(self) -> List[str]:
        """
        Returns the paths and filenames of all files associated with this raster
        dataset.  This will be an empty list (not None) if the data is in-memory
        only.
        """
        return []

    def get_width(self) -> int:
        """Returns the number of pixels per row in the raster data."""
        return self._arr.shape[2]

    def get_height(self) -> int:
        """Returns the number of rows of data in the raster data."""
        return self._arr.shape[1]

    def num_bands(self) -> int:
        """Returns the number of spectral bands in the raster data."""
        return self._arr.shape[0]

    def get_elem_type(self) -> np.dtype:
        return self._arr.dtype

    def get_image_data(self) -> np.ndarray:
        return self._arr

    def get_image_data_subset(self, x: int, y: int, band: int, dx: int, dy: int, dband: int) -> np.ndarray:
        return self._arr[band : band + dband, y : y + dy, x : x + dx]

    def get_band_data(self, band_index) -> np.ndarray:
        return self._arr[band_index]

    def get_multiple_band_data(self, band_list_orig):
        return self._arr[band_list_orig, :, :]

    def sample_band_data(self, band_index, sample_factor: int):
        return self._arr[band_index, ::sample_factor, ::sample_factor]

    def get_all_bands_at(self, x, y) -> np.ndarray:
        return self._arr[:, y, x]

    def get_all_bands_at_rect(self, x: int, y: int, dx: int, dy: int) -> np.ndarray:
        return self._arr[:, y : y + dy, x : x + dx]

    def read_description(self) -> Optional[str]:
        return None

    def read_band_info(self) -> List[Dict[str, Any]]:
        band_info = []

        # Note:  GDAL indexes bands from 1, not 0.
        for band_index in range(self.num_bands()):
            info = {"index": band_index, "description": f"Band {band_index}"}
            band_info.append(info)

        return band_info

    def read_default_display_bands(
        self,
    ) -> Optional[Union[Tuple[int], Tuple[int, int, int]]]:
        return None

    def read_data_ignore_value(self) -> Optional[Number]:
        """
        If self.get_image_data() is a NumPy MaskedArray, return the first underlying
        data value whose mask is True (i.e., the first invalid/masked element).
        Otherwise return None.
        """
        arr = self.get_image_data()

        # Must be a masked array
        if not np.ma.isMaskedArray(arr):
            return None

        # Normalize mask to a boolean array of the same shape
        mask = np.ma.getmaskarray(arr)

        # No masked elements
        if not mask.any():
            return None

        # First masked index in C-order
        first_flat_idx = np.flatnonzero(mask.ravel())[0]

        # Get the corresponding underlying data value (not the fill value)
        data = np.ma.getdata(arr).ravel()[first_flat_idx]
        # Return as a Python scalar if possible
        try:
            return data.item()
        except Exception:
            return data

    def read_bad_bands(self) -> List[int]:
        # We don't have a bad-band list, so just make one up with all 1s.
        return [1] * self.num_bands()
