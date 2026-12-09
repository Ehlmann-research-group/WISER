"""Tests for ROI GeoJSON export and import (issue #902).

Export writes RFC 7946 longitude/latitude, or, confirmed, longitude/latitude in a non-Earth
dataset's own geographic CRS with a ``crs`` member; import maps the file's coordinates back to
the dataset's pixels.  Both refuse a dataset that is not georeferenced.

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
from wiser.gui import app, main_view, rasterpane
from wiser.raster import roi_export
from wiser.raster.loader import RasterDataLoader
from wiser.raster.roi import RegionOfInterest
from wiser.raster.selection import (
    MultiPixelSelection,
    PolygonSelection,
    RectangleSelection,
    SinglePixelSelection,
)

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


def _export_from_gui(model, monkeypatch, path, export, answer=rasterpane.QMessageBox.Yes, questions=None):
    """
    Run ``export`` on main view tile (0, 0) with the save dialog answering ``path``
    and every question answering ``answer``; the questions asked are appended to
    ``questions``.
    """
    dialogs, warnings = [], []
    questions = [] if questions is None else questions
    monkeypatch.setattr(
        rasterpane.QFileDialog,
        "getSaveFileName",
        lambda *args: dialogs.append(args) or (str(path), ""),
    )
    monkeypatch.setattr(rasterpane.QMessageBox, "warning", lambda *args: warnings.append(args))
    monkeypatch.setattr(rasterpane.QMessageBox, "question", lambda *args: questions.append(args) or answer)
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
def test_gui_export_names_the_dataset_that_places_the_rois(model, monkeypatch, tmp_path, export):
    dataset = model.load_dataset(str(_EPSG4087))
    model.set_main_view_rv((0, 0), dataset.get_id())
    questions = []

    dialogs, _ = _export_from_gui(
        model, monkeypatch, tmp_path / "rois.geojson", _EXPORTS[export], questions=questions
    )

    assert f'(placed on "{dataset.get_name()}")' in dialogs[0][1]
    placement = [q for q in questions if "placed at its pixel positions" in q[2]]
    assert len(placement) == int(export == "all")
    if placement:
        assert f'"{dataset.get_name()}"' in placement[0][2]


@pytest.mark.integration
def test_gui_export_all_declined_writes_nothing(model, monkeypatch, tmp_path):
    dataset = model.load_dataset(str(_EPSG4087))
    model.set_main_view_rv((0, 0), dataset.get_id())
    path = tmp_path / "rois.geojson"

    dialogs, _ = _export_from_gui(model, monkeypatch, path, _EXPORTS["all"], answer=rasterpane.QMessageBox.No)

    assert dialogs == []
    assert not path.exists()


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


def _load(path):
    return RasterDataLoader().load_from_file(str(path), interactive=False)[0]


def _mars_srs(kind) -> osr.SpatialReference:
    """A Mars equirectangular CRS, from the IAU authority or built without an authority code."""
    srs = osr.SpatialReference()
    if kind == "iau":
        srs.SetFromUserInput("IAU_2015:49910")
    else:
        srs.SetGeogCS("Mars 2000", "D_Mars_2000", "Mars_2000_IAU_IAG", 3396190.0, 169.8944472236118)
        srs.SetEquirectangular2(0, 0, 0, 0, 0)
    return srs


def _mars_tif(tmp_path, kind) -> Path:
    """A 40 x 40 GeoTIFF in a Mars CRS, 200 m pixels, a few degrees from (0, 0)."""
    path = tmp_path / f"mars_{kind}.tif"
    ds = gdal.GetDriverByName("GTiff").Create(str(path), 40, 40, 1, gdal.GDT_Float32)
    ds.SetGeoTransform((100000.0, 200.0, 0.0, -50000.0, 0.0, -200.0))
    ds.SetProjection(_mars_srs(kind).ExportToWkt())
    ds = None
    return path


def _mars_lon_lat(path, points):
    """Longitude and latitude in the Mars GeoTIFF's geographic CRS, from GDAL and OSR directly."""
    src = gdal.Open(str(path))
    srs = osr.SpatialReference(wkt=src.GetProjection())
    geog = srs.CloneGeogCS()
    for s in (srs, geog):
        s.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    transform = osr.CoordinateTransformation(srs, geog)
    result = set()
    for x, y in points:
        lon, lat, _ = transform.TransformPoint(*gdal.ApplyGeoTransform(src.GetGeoTransform(), x, y))
        result.add((round(lon, 9), round(lat, 9)))
    return result


def _roi(*selections):
    roi = RegionOfInterest("roi", "green")
    roi.set_description("drawn for the test")
    for sel in selections:
        roi.add_selection(sel)
    return roi


_SELECTIONS = {
    "single": lambda: SinglePixelSelection(QPoint(5, 6)),
    "multi": lambda: MultiPixelSelection([QPoint(1, 1), QPoint(2, 1), QPoint(7, 9)]),
    "rect": lambda: RectangleSelection(QPoint(10, 20), QPoint(12, 23)),
    "polygon": lambda: PolygonSelection([QPoint(30, 30), QPoint(38, 31), QPoint(34, 37)]),
    # On a north-up dataset "polygon" runs clockwise in longitude and latitude,
    # and the same triangle with its vertices the other way round runs
    # counter-clockwise.
    "polygon_reversed": lambda: PolygonSelection([QPoint(30, 30), QPoint(34, 37), QPoint(38, 31)]),
}


def _shape(sel):
    """
    A selection's type, pixels and, for a polygon, its vertices from the first
    one, in whichever direction sorts first: export writes a ring
    counter-clockwise in longitude and latitude, which can reverse the order
    after the first vertex.
    """
    vertices = None
    if isinstance(sel, PolygonSelection):
        points = [p.toTuple() for p in sel.get_points()]
        vertices = min(points, points[:1] + points[:0:-1])
    return (sel.get_type(), frozenset(sel.get_all_pixels()), vertices)


def _exterior_rings(path):
    """Every polygon's exterior ring in the GeoJSON file at ``path``."""
    with open(path) as f:
        data = json.load(f)

    def rings(geometry):
        if geometry["type"] == "Polygon":
            return [geometry["coordinates"][0]]
        if geometry["type"] == "MultiPolygon":
            return [polygon[0] for polygon in geometry["coordinates"]]
        assert geometry["type"] == "GeometryCollection"
        return [ring for child in geometry["geometries"] for ring in rings(child)]

    return [ring for feature in data["features"] for ring in rings(feature["geometry"])]


def _signed_area(ring):
    """Shoelace area of a closed ring: positive when it runs counter-clockwise."""
    return sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(ring, ring[1:])) / 2


def _round_trip(tmp_path, dataset, roi, **kwargs):
    path = tmp_path / "rois.geojson"
    roi_export.export_roi_list_to_geojson_file([roi], dataset, str(path), **kwargs)
    (imported,) = roi_export.import_geojson_file_to_rois(str(path), dataset)
    assert (imported.get_name(), imported.get_color(), imported.get_description()) == (
        roi.get_name(),
        roi.get_color(),
        roi.get_description(),
    )
    return imported


@pytest.mark.parametrize("kind", _SELECTIONS)
def test_export_then_import_gives_back_the_selection(tmp_path, kind):
    roi = _roi(_SELECTIONS[kind]())

    imported = _round_trip(tmp_path, _load(_EPSG4087), roi)

    assert [_shape(s) for s in imported.get_selections()] == [_shape(s) for s in roi.get_selections()]


@pytest.mark.parametrize("kind", _SELECTIONS)
def test_export_writes_exterior_rings_counter_clockwise_from_the_first_corner(tmp_path, kind):
    sel = _SELECTIONS[kind]()
    path = tmp_path / "rois.geojson"

    roi_export.export_roi_list_to_geojson_file([_roi(sel)], _load(_EPSG4087), str(path))

    rings = _exterior_rings(path)
    assert rings and all(_signed_area(ring) > 0 for ring in rings)
    if isinstance(sel, PolygonSelection):
        (ring,) = rings
        first = sel.get_points()[0]
        assert {(round(lon, 6), round(lat, 6)) for lon, lat in ring[:1]} == _corners(
            _EPSG4087, [(first.x(), first.y())]
        )


def test_export_then_import_gives_back_every_selection_of_an_roi(tmp_path):
    roi = _roi(*(make() for make in _SELECTIONS.values()))

    imported = _round_trip(tmp_path, _load(_EPSG4087), roi)

    assert [_shape(s) for s in imported.get_selections()] == [_shape(s) for s in roi.get_selections()]


def _epsg4326_tif(tmp_path) -> Path:
    """A 40 x 40 GeoTIFF in geographic EPSG:4326 near Sydney, 0.001 degree pixels, north up."""
    path = tmp_path / "epsg4326.tif"
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(4326)
    ds = gdal.GetDriverByName("GTiff").Create(str(path), 40, 40, 1, gdal.GDT_Float32)
    ds.SetGeoTransform((151.2, 0.001, 0.0, -33.8, 0.0, -0.001))
    ds.SetSpatialRef(srs)
    ds = None
    return path


def test_geographic_dataset_exports_longitude_first_and_round_trips(tmp_path):
    dataset = _load(_epsg4326_tif(tmp_path))
    path = tmp_path / "rois.geojson"

    roi_export.export_roi_list_to_geojson_file([_rect_roi()], dataset, str(path))

    expected = {
        (round(151.2 + 0.001 * x, 9), round(-33.8 - 0.001 * y, 9))
        for x, y in [(10, 20), (12, 20), (12, 23), (10, 23)]
    }
    (ring,) = _exterior_rings(path)
    assert {(round(lon, 9), round(lat, 9)) for lon, lat in ring} == expected

    roi = _roi(*(make() for make in _SELECTIONS.values()))
    imported = _round_trip(tmp_path, dataset, roi)
    assert [_shape(s) for s in imported.get_selections()] == [_shape(s) for s in roi.get_selections()]


def test_one_pixel_rectangle_comes_back_as_a_single_pixel(tmp_path):
    imported = _round_trip(tmp_path, _load(_EPSG4087), _roi(RectangleSelection(QPoint(5, 6), QPoint(6, 7))))

    assert [_shape(s) for s in imported.get_selections()] == [_shape(SinglePixelSelection(QPoint(5, 6)))]


def test_one_pixel_multi_pixel_selection_comes_back_as_itself(tmp_path):
    roi = _roi(MultiPixelSelection([QPoint(5, 6)]))

    imported = _round_trip(tmp_path, _load(_EPSG4087), roi)

    assert [_shape(s) for s in imported.get_selections()] == [_shape(s) for s in roi.get_selections()]


def test_import_refuses_a_polygon_with_a_hole(tmp_path):
    dataset = _load(_EPSG4087)
    outer = _lon_lat(_EPSG4087, [(10, 10), (30, 10), (30, 30), (10, 30), (10, 10)])
    hole = _lon_lat(_EPSG4087, [(15, 15), (15, 20), (20, 20), (20, 15), (15, 15)])
    path = tmp_path / "hole.geojson"
    with open(path, "w") as f:
        json.dump(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "properties": {"name": "hole"},
                        "geometry": {"type": "Polygon", "coordinates": [outer, hole]},
                    }
                ],
            },
            f,
        )

    with pytest.raises(ValueError, match="multiple sub-geometries"):
        roi_export.import_geojson_file_to_rois(str(path), dataset)


def test_import_refuses_a_dataset_without_georeferencing(tmp_path):
    path = tmp_path / "rois.geojson"
    roi_export.export_roi_list_to_geojson_file([_rect_roi()], _load(_EPSG4087), str(path))
    dataset = RasterDataLoader().dataset_from_numpy_array(np.zeros((1, 30, 20), dtype=np.float32), None)

    with pytest.raises(ValueError, match="not georeferenced"):
        roi_export.import_geojson_file_to_rois(str(path), dataset)


def _old_wiser_pixel_file(path):
    """A GeoJSON file as older WISER versions wrote it: raster coordinates and no ``crs`` member."""
    data = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"name": "rect", "color": "red", "description": None},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[10, 20], [12, 20], [12, 23], [10, 23], [10, 20]]],
                },
            }
        ],
    }
    with open(path, "w") as f:
        json.dump(data, f)


def test_import_refuses_a_file_with_no_coordinate_on_the_dataset(tmp_path):
    path = tmp_path / "old.geojson"
    _old_wiser_pixel_file(path)

    with pytest.raises(ValueError, match="None of the coordinates"):
        roi_export.import_geojson_file_to_rois(str(path), _load(_EPSG4087))


def test_import_keeps_an_roi_partly_on_the_dataset(tmp_path):
    dataset = _load(_EPSG4087)
    width, height = dataset.get_width(), dataset.get_height()
    roi = _roi(RectangleSelection(QPoint(width - 2, height - 3), QPoint(width + 5, height + 4)))

    imported = _round_trip(tmp_path, dataset, roi)

    assert [_shape(s) for s in imported.get_selections()] == [_shape(s) for s in roi.get_selections()]


def test_import_refuses_a_file_whose_crs_cannot_be_transformed_to_the_dataset(tmp_path):
    path = tmp_path / "rois.geojson"
    roi_export.export_roi_list_to_geojson_file([_rect_roi()], _load(_EPSG4087), str(path))

    with pytest.raises(ValueError, match="No transformation"):
        roi_export.import_geojson_file_to_rois(str(path), _load(_mars_tif(tmp_path, "iau")))


@pytest.mark.parametrize("kind", ["iau", "wkt"])
def test_non_earth_export_writes_longitude_latitude_in_the_datasets_geographic_crs(tmp_path, kind):
    tif = _mars_tif(tmp_path, kind)
    dataset = _load(tif)
    path = tmp_path / "rois.geojson"

    with pytest.raises(ValueError, match="not an Earth CRS"):
        roi_export.export_roi_list_to_geojson_file([_rect_roi()], dataset, str(path))
    assert not path.exists()

    roi_export.export_roi_list_to_geojson_file([_rect_roi()], dataset, str(path), non_earth_crs=True)

    with open(path) as f:
        data = json.load(f)
    assert data["crs"]["type"] == "name"
    (feature,) = data["features"]
    ring = feature["geometry"]["coordinates"][0]
    assert {(round(lon, 9), round(lat, 9)) for lon, lat in ring} == _mars_lon_lat(
        tif, [(10, 20), (12, 20), (12, 23), (10, 23)]
    )
    written = gdal.OpenEx(str(path))
    assert written.GetLayer(0).GetSpatialRef().IsSameGeogCS(dataset.get_spatial_ref())


@pytest.mark.parametrize("kind", ["iau", "wkt"])
@pytest.mark.parametrize("selection", _SELECTIONS)
def test_non_earth_export_then_import_gives_back_the_selection(tmp_path, kind, selection):
    roi = _roi(_SELECTIONS[selection]())

    imported = _round_trip(tmp_path, _load(_mars_tif(tmp_path, kind)), roi, non_earth_crs=True)

    assert [_shape(s) for s in imported.get_selections()] == [_shape(s) for s in roi.get_selections()]


def test_non_earth_export_refuses_an_earth_dataset(tmp_path):
    path = tmp_path / "rois.geojson"

    with pytest.raises(ValueError, match="Earth CRS"):
        roi_export.export_roi_list_to_geojson_file(
            [_rect_roi()], _load(_EPSG4087), str(path), non_earth_crs=True
        )
    assert not path.exists()


def _import_from_gui(model, monkeypatch, path, which):
    """Import ``path`` through the File menu or main view tile (0, 0)'s context menu."""
    warnings = []
    monkeypatch.setattr(rasterpane.QFileDialog, "getOpenFileName", lambda *args: (str(path), ""))
    monkeypatch.setattr(rasterpane.QMessageBox, "warning", lambda *args: warnings.append(args))
    if which == "menu":
        model.main_window.import_regions_of_interest()
    else:
        model.main_view._on_import_regions_of_interest(model.get_main_view_rv((0, 0)))
    return warnings


_IMPORTS = ["menu", "context"]


@pytest.mark.integration
@pytest.mark.parametrize("which", _IMPORTS)
def test_gui_import_places_an_exported_roi_on_the_dataset(model, monkeypatch, tmp_path, which):
    assert app.QFileDialog is rasterpane.QFileDialog and app.QMessageBox is rasterpane.QMessageBox
    dataset = model.load_dataset(str(_EPSG4087))
    model.set_main_view_rv((0, 0), dataset.get_id())
    path = tmp_path / "rois.geojson"
    roi_export.export_roi_list_to_geojson_file([_rect_roi()], dataset, str(path))

    warnings = _import_from_gui(model, monkeypatch, path, which)

    assert warnings == []
    (roi,) = model.app_state.get_rois()
    assert [_shape(s) for s in roi.get_selections()] == [_shape(s) for s in _rect_roi().get_selections()]


def _mars(model, tmp_path):
    return model.load_dataset(str(_mars_tif(tmp_path, "iau")))


@pytest.mark.integration
@pytest.mark.parametrize("which", _IMPORTS)
def test_gui_import_refuses_a_file_with_no_coordinate_on_the_dataset(model, monkeypatch, tmp_path, which):
    dataset = model.load_dataset(str(_EPSG4087))
    model.set_main_view_rv((0, 0), dataset.get_id())
    path = tmp_path / "old.geojson"
    _old_wiser_pixel_file(path)

    warnings = _import_from_gui(model, monkeypatch, path, which)

    assert len(warnings) == 1 and "None of the coordinates" in warnings[0][2]
    assert list(model.app_state.get_rois()) == []


@pytest.mark.integration
@pytest.mark.parametrize("which", _IMPORTS)
@pytest.mark.parametrize(
    "target, reason", [("ungeoreferenced", "not georeferenced"), ("mars", "No transformation")]
)
def test_gui_import_refuses_and_creates_no_roi(model, monkeypatch, tmp_path, which, target, reason):
    path = tmp_path / "rois.geojson"
    roi_export.export_roi_list_to_geojson_file([_rect_roi()], _load(_EPSG4087), str(path))
    if target == "ungeoreferenced":
        dataset = model.load_dataset(np.zeros((1, 30, 20), dtype=np.float32))
    else:
        dataset = _mars(model, tmp_path)
    model.set_main_view_rv((0, 0), dataset.get_id())

    warnings = _import_from_gui(model, monkeypatch, path, which)

    assert len(warnings) == 1 and reason in warnings[0][2]
    assert list(model.app_state.get_rois()) == []


@pytest.mark.integration
def test_gui_import_from_the_file_menu_refuses_without_a_dataset_shown(model, monkeypatch, tmp_path):
    path = tmp_path / "rois.geojson"
    roi_export.export_roi_list_to_geojson_file([_rect_roi()], _load(_EPSG4087), str(path))

    warnings = _import_from_gui(model, monkeypatch, path, "menu")

    assert len(warnings) == 1
    assert list(model.app_state.get_rois()) == []


@pytest.mark.integration
@pytest.mark.parametrize("export", _EXPORTS)
@pytest.mark.parametrize("confirm", [True, False])
def test_gui_export_from_a_non_earth_dataset_asks_first(model, monkeypatch, tmp_path, export, confirm):
    dataset = _mars(model, tmp_path)
    model.set_main_view_rv((0, 0), dataset.get_id())
    path = tmp_path / "rois.geojson"
    questions = []
    answer = rasterpane.QMessageBox.Yes if confirm else rasterpane.QMessageBox.No

    dialogs, warnings = _export_from_gui(
        model, monkeypatch, path, _EXPORTS[export], answer=answer, questions=questions
    )

    assert warnings == []
    assert "not an Earth CRS" in questions[0][2]
    assert len(questions) == (2 if confirm and export == "all" else 1)
    assert len(dialogs) == int(confirm)
    assert path.exists() == confirm
    if confirm:
        with open(path) as f:
            assert json.load(f)["crs"]["type"] == "name"
