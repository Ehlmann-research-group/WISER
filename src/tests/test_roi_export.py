"""Tests for ROI GeoJSON export (issue #902): RFC 7946 longitude/latitude, refused without georeferencing.

A pixel ``(c, r)`` covers ``[c, c + 1) x [r, r + 1)`` in raster coordinates, so a single
pixel exports as the polygon of its corners and a rectangle by its corners.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from osgeo import gdal, osr

import tests.context  # noqa: F401 -- adds src/ to sys.path

from PySide6.QtCore import QPoint

from test_utils.test_model import WiserTestModel
from wiser.gui import main_view, rasterpane
from wiser.raster import roi_export
from wiser.raster.loader import RasterDataLoader
from wiser.raster.roi import RegionOfInterest
from wiser.raster.selection import RectangleSelection, SinglePixelSelection

_EPSG4087 = (
    Path(__file__).resolve().parent
    / ".."
    / "test_utils"
    / "test_datasets"
    / "caltech_4_100_150_nm_epsg4087.tif"
).resolve()


def _lon_lat(path, points):
    """Longitude and latitude of raster ``points`` of the GeoTIFF at ``path``, from GDAL and OSR directly."""
    src = gdal.Open(str(path))
    srs = osr.SpatialReference(wkt=src.GetProjection())
    srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    wgs84 = osr.SpatialReference()
    wgs84.ImportFromEPSG(4326)
    wgs84.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    transform = osr.CoordinateTransformation(srs, wgs84)
    result = []
    for x, y in points:
        gx, gy = gdal.ApplyGeoTransform(src.GetGeoTransform(), x, y)
        lon, lat, _ = transform.TransformPoint(gx, gy)
        result.append((lon, lat))
    return result


def _rect_roi():
    roi = RegionOfInterest("rect", "red")
    roi.add_selection(RectangleSelection(QPoint(10, 20), QPoint(12, 23)))
    return roi


def _pixel_roi():
    roi = RegionOfInterest("pixel", "blue")
    roi.add_selection(SinglePixelSelection(QPoint(5, 6)))
    return roi


def _ring(path):
    """The exterior ring of the only feature in the GeoJSON file at ``path``, as a set of rounded corners."""
    with open(path) as f:
        data = json.load(f)
    assert "crs" not in data
    (feature,) = data["features"]
    assert feature["properties"]["name"] in ("rect", "pixel")
    assert feature["geometry"]["type"] == "Polygon"
    ring = feature["geometry"]["coordinates"][0]
    assert ring[0] == ring[-1]
    return {(round(lon, 6), round(lat, 6)) for lon, lat in ring}


def _corners(path, points):
    return {(round(lon, 6), round(lat, 6)) for lon, lat in _lon_lat(path, points)}


@pytest.mark.parametrize(
    "make_roi, corners",
    [
        (_rect_roi, [(10, 20), (12, 20), (12, 23), (10, 23)]),
        (_pixel_roi, [(5, 6), (6, 6), (6, 7), (5, 7)]),
    ],
)
def test_export_writes_longitude_latitude_of_the_raster_corners(tmp_path, make_roi, corners):
    dataset = RasterDataLoader().load_from_file(str(_EPSG4087), interactive=False)[0]
    path = tmp_path / "rois.geojson"

    roi_export.export_roi_list_to_geojson_file([make_roi()], dataset, str(path))

    assert _ring(path) == _corners(_EPSG4087, corners)
    lon, lat = next(iter(_ring(path)))
    assert -119 < lon < -117 and 33 < lat < 35


def test_single_roi_export_writes_longitude_latitude(tmp_path):
    dataset = RasterDataLoader().load_from_file(str(_EPSG4087), interactive=False)[0]
    path = tmp_path / "roi.geojson"

    roi_export.export_roi_to_geojson_file(_rect_roi(), dataset, str(path))

    assert _ring(path) == _corners(_EPSG4087, [(10, 20), (12, 20), (12, 23), (10, 23)])


def test_export_refuses_a_dataset_without_georeferencing(tmp_path):
    dataset = RasterDataLoader().dataset_from_numpy_array(np.zeros((1, 30, 20), dtype=np.float32), None)
    path = tmp_path / "rois.geojson"

    with pytest.raises(ValueError, match="not georeferenced"):
        roi_export.export_roi_list_to_geojson_file([_rect_roi()], dataset, str(path))
    with pytest.raises(ValueError, match="not georeferenced"):
        roi_export.export_roi_list_to_geojson_file([], dataset, str(path))
    with pytest.raises(ValueError, match="not georeferenced"):
        roi_export.export_roi_to_geojson_file(_rect_roi(), dataset, str(path))
    assert not path.exists()


@pytest.fixture
def model():
    m = WiserTestModel()
    m.run()
    yield m
    m.close_app()


def _export_from_gui(model, monkeypatch, path, export):
    """Run ``export`` on main view tile (0, 0) with the save dialog answering ``path``."""
    dialogs, warnings = [], []
    monkeypatch.setattr(
        rasterpane.QFileDialog,
        "getSaveFileName",
        lambda *args: dialogs.append(args) or (str(path), ""),
    )
    monkeypatch.setattr(rasterpane.QMessageBox, "warning", lambda *args: warnings.append(args))
    roi = _rect_roi()
    model.app_state.add_roi(roi)
    export(model.main_view, roi, model.get_main_view_rv((0, 0)))
    return dialogs, warnings


_EXPORTS = {
    "all": lambda view, roi, rv: view._on_export_regions_of_interest(rv),
    "one": lambda view, roi, rv: view._on_export_region_of_interest(roi, rv),
}


@pytest.mark.integration
@pytest.mark.parametrize("export", _EXPORTS)
def test_gui_export_writes_longitude_latitude(model, monkeypatch, tmp_path, export):
    assert main_view.QFileDialog is rasterpane.QFileDialog
    dataset = model.load_dataset(str(_EPSG4087))
    model.set_main_view_rv((0, 0), dataset.get_id())
    path = tmp_path / "rois.geojson"

    _, warnings = _export_from_gui(model, monkeypatch, path, _EXPORTS[export])

    assert warnings == []
    assert _ring(path) == _corners(_EPSG4087, [(10, 20), (12, 20), (12, 23), (10, 23)])


@pytest.mark.integration
@pytest.mark.parametrize("export", _EXPORTS)
def test_gui_export_refuses_a_dataset_without_georeferencing(model, monkeypatch, tmp_path, export):
    dataset = model.load_dataset(np.zeros((1, 30, 20), dtype=np.float32))
    model.set_main_view_rv((0, 0), dataset.get_id())
    path = tmp_path / "rois.geojson"

    dialogs, warnings = _export_from_gui(model, monkeypatch, path, _EXPORTS[export])

    assert dialogs == []
    assert len(warnings) == 1 and "not georeferenced" in warnings[0][2]
    assert not path.exists()
