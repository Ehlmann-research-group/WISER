"""Regression tests for issue #839: georeferenced datasets link by location, not size.

Two georeferenced datasets (see ``is_dataset_georeferenced``) link spatially whatever
their sizes, so same-size scenes over different ground map each pixel to the pixel
over the same ground.  Pixel linking is only for pairs where at least one dataset is
not georeferenced, and requires the same width and height.
"""

import math
import shutil
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pytest
from osgeo import gdal, osr

import tests.context  # noqa: F401 -- adds src/ to sys.path

from PySide6.QtCore import QPoint
from PySide6.QtGui import QPolygon

from test_utils.test_model import WiserTestModel
from wiser.gui import main_view
from wiser.gui.rasterpane import RecenterMode
from wiser.gui.rasterview import linked_scale_ratio, reference_point_to_target_point_rasterview
from wiser.raster.dataset import GeographicLinkState, RasterDataSet, reference_pixel_to_target_pixel_ds
from wiser.raster.dataset_impl import NetCDF_GDALRasterDataImpl
from wiser.raster.loader import RasterDataLoader
from wiser.raster.selection import SinglePixelSelection

_DATASETS = (Path(__file__).resolve().parent / ".." / "test_utils" / "test_datasets").resolve()
_EPSG4087 = _DATASETS / "caltech_4_100_150_nm_epsg4087.tif"
_MARS = _DATASETS / "ESP_048952_1785_COLOR_crop.JP2"
_EMIT = _DATASETS / "EMIT_L2A_RFL_001_20260821T180123_2623312_016_subset_aid0000.nc"

# The geotransform of a second AppEEARS crop of the same EMIT grid
# (EMIT_L2A_RFL_001_20260821T180135_2623312_017_subset_aid0000.nc):  the same grid
# as _EMIT, up to floating-point differences in the last digits.
_EMIT_017_GEO_TRANSFORM = (
    -115.59936942849625,
    0.0005422325202562825,
    0.0,
    32.89638101731586,
    0.0,
    -0.0005422325202563766,
)


def _load(path) -> RasterDataSet:
    return RasterDataLoader().load_from_file(str(path), interactive=False)[0]


def _shifted_copy(tmp_path: Path, name: str, dx: int, dy: int) -> Path:
    """Copy of the EPSG:4087 fixture, its grid moved ``dx`` pixels east and ``dy`` south."""
    src = gdal.Open(str(_EPSG4087))
    gt = src.GetGeoTransform()
    ulx, uly = gt[0] + dx * gt[1], gt[3] + dy * gt[5]
    bounds = [ulx, uly, ulx + src.RasterXSize * gt[1], uly + src.RasterYSize * gt[5]]
    path = tmp_path / name
    gdal.Translate(str(path), src, outputBounds=bounds)
    return path


def _coarse_copy(tmp_path: Path, dx: int = 0, dy: int = 0) -> Path:
    """
    Copy of the EPSG:4087 fixture resampled to twice its pixel size, its origin
    moved ``dx`` fixture pixels east and ``dy`` south of the fixture's.
    """
    src = gdal.Open(str(_EPSG4087))
    gt = src.GetGeoTransform()
    path = tmp_path / f"coarse_{dx}_{dy}.tif"
    gdal.Translate(str(path), src, xRes=2 * gt[1], yRes=-2 * gt[5])
    coarse = gdal.Open(str(path), gdal.GA_Update)
    coarse.SetGeoTransform((gt[0] + dx * gt[1], 2 * gt[1], 0.0, gt[3] + dy * gt[5], 0.0, 2 * gt[5]))
    coarse = None
    return path


def _reprojected_same_size(tmp_path: Path, epsg: int) -> Path:
    """The EPSG:4087 fixture warped to ``epsg`` with its own width and height."""
    src = gdal.Open(str(_EPSG4087))
    path = tmp_path / f"epsg{epsg}.tif"
    gdal.Warp(str(path), src, dstSRS=f"EPSG:{epsg}", width=src.RasterXSize, height=src.RasterYSize)
    return path


def _mars_same_size(tmp_path: Path) -> Path:
    """A raster in the Mars fixture's CRS, the size of the EPSG:4087 fixture."""
    earth = gdal.Open(str(_EPSG4087))
    mars = gdal.Open(str(_MARS))
    path = tmp_path / "mars.tif"
    ds = gdal.GetDriverByName("GTiff").Create(
        str(path), earth.RasterXSize, earth.RasterYSize, 1, gdal.GDT_Byte
    )
    ds.SetGeoTransform(mars.GetGeoTransform())
    ds.SetProjection(mars.GetProjection())
    ds = None
    return path


def _in_memory(width: int, height: int) -> RasterDataSet:
    return RasterDataLoader().dataset_from_numpy_array(np.zeros((1, height, width), dtype=np.float32), None)


def _crs_without_geotransform(width: int, height: int) -> RasterDataSet:
    ds = _in_memory(width, height)
    ds._set_wkt(_load(_EPSG4087).get_wkt_spatial_reference())
    return ds


def _emit(path) -> RasterDataSet:
    impl = NetCDF_GDALRasterDataImpl.try_load_file(
        str(path), subdataset_name="reflectance", interactive=False
    )[0]
    return RasterDataSet(impl)


def _assert_link(a, b, state):
    assert a.determine_link_state(b) == state
    assert b.determine_link_state(a) == state


def test_same_size_different_extent_links_spatially(tmp_path):
    a = _load(_shifted_copy(tmp_path, "a.tif", 0, 0))
    b = _load(_shifted_copy(tmp_path, "b.tif", 20, 10))
    assert (a.get_width(), a.get_height()) == (b.get_width(), b.get_height())

    _assert_link(a, b, GeographicLinkState.SPATIAL)
    assert reference_pixel_to_target_pixel_ds((50, 50), a, b) == (30, 40)
    assert reference_pixel_to_target_pixel_ds((30, 40), b, a) == (50, 50)


def test_same_size_different_crs_links_spatially(tmp_path):
    a = _load(_EPSG4087)
    b = _load(_reprojected_same_size(tmp_path, 32611))
    assert (a.get_width(), a.get_height()) == (b.get_width(), b.get_height())

    _assert_link(a, b, GeographicLinkState.SPATIAL)
    pixel = (60, 70)
    x, y = a.to_geographic_coords((pixel[0] + 0.5, pixel[1] + 0.5))
    x, y, _ = osr.CoordinateTransformation(a.get_spatial_ref(), b.get_spatial_ref()).TransformPoint(x, y)
    expected = gdal.ApplyGeoTransform(gdal.InvGeoTransform(b.get_geo_transform()), x, y)
    assert reference_pixel_to_target_pixel_ds(pixel, a, b) == tuple(math.floor(v) for v in expected)


@pytest.mark.parametrize("pixel", [(0, 0), (167, 138), (84, 69), (13, 101)])
def test_same_size_same_grid_links_spatially_pixel_for_pixel(tmp_path, pixel):
    a = _load(_EPSG4087)
    b = _load(_shifted_copy(tmp_path, "same.tif", 0, 0))

    _assert_link(a, b, GeographicLinkState.SPATIAL)
    assert reference_pixel_to_target_pixel_ds(pixel, a, b) == pixel


@pytest.fixture
def emit_crops(tmp_path):
    """The bundled EMIT AppEEARS crop, and a copy carrying the 017 crop's geotransform."""
    other = tmp_path / "emit_017.nc"
    shutil.copy(_EMIT, other)
    with nc.Dataset(other, "a") as ds:
        ds.geotransform = np.array(_EMIT_017_GEO_TRANSFORM, dtype="f8")
    return _emit(_EMIT), _emit(other)


@pytest.mark.parametrize("pixel", [(0, 0), (156, 184), (78, 92), (40, 140)])
def test_emit_crops_on_one_grid_map_pixel_for_pixel(emit_crops, pixel):
    a, b = emit_crops
    assert b.get_geo_transform() == pytest.approx(_EMIT_017_GEO_TRANSFORM, rel=1e-14)
    assert a.get_geo_transform() != b.get_geo_transform()

    _assert_link(a, b, GeographicLinkState.SPATIAL)
    assert reference_pixel_to_target_pixel_ds(pixel, a, b) == pixel
    assert reference_pixel_to_target_pixel_ds(pixel, b, a) == pixel


def test_same_size_georeferenced_without_overlap_does_not_link(tmp_path):
    a = _load(_shifted_copy(tmp_path, "a.tif", 0, 0))
    b = _load(_shifted_copy(tmp_path, "far.tif", 1000, 0))

    _assert_link(a, b, GeographicLinkState.NO_LINK)


def test_same_size_georeferenced_without_transformation_does_not_link(tmp_path):
    _assert_link(_load(_EPSG4087), _load(_mars_same_size(tmp_path)), GeographicLinkState.NO_LINK)


def test_same_size_ungeoreferenced_pair_links_by_pixel():
    a, b = _in_memory(30, 20), _in_memory(30, 20)

    _assert_link(a, b, GeographicLinkState.PIXEL)
    assert reference_pixel_to_target_pixel_ds((7, 11), a, b) == (7, 11)


@pytest.mark.parametrize("not_georeferenced", [_in_memory, _crs_without_geotransform])
def test_same_size_georeferenced_and_not_links_by_pixel(not_georeferenced):
    georeferenced = _load(_EPSG4087)
    other = not_georeferenced(georeferenced.get_width(), georeferenced.get_height())

    _assert_link(georeferenced, other, GeographicLinkState.PIXEL)
    assert reference_pixel_to_target_pixel_ds((7, 11), georeferenced, other) == (7, 11)


@pytest.mark.parametrize(
    "pixel, expected",
    [((85, 71), (42, 35)), ((84, 70), (42, 35)), ((0, 0), (0, 0)), ((1, 1), (0, 0)), ((167, 138), (83, 69))],
)
def test_spatial_link_maps_to_the_coarser_pixel_containing_the_pixel_centre(tmp_path, pixel, expected):
    a = _load(_shifted_copy(tmp_path, "a.tif", 0, 0))
    b = _load(_coarse_copy(tmp_path))

    assert reference_pixel_to_target_pixel_ds(pixel, a, b) == expected


@pytest.mark.parametrize("pixel, expected", [((0, 0), (-1, -1)), ((4, 0), (1, -1)), ((0, 4), (-1, 1))])
def test_spatial_link_maps_a_centre_just_outside_the_top_left_edge_outside(tmp_path, pixel, expected):
    a = _load(_shifted_copy(tmp_path, "a.tif", 0, 0))
    b = _load(_coarse_copy(tmp_path, dx=1, dy=1))

    assert reference_pixel_to_target_pixel_ds(pixel, a, b) == expected


def test_different_size_ungeoreferenced_pair_does_not_link():
    _assert_link(_in_memory(30, 20), _in_memory(20, 30), GeographicLinkState.NO_LINK)


@pytest.fixture
def model():
    m = WiserTestModel()
    m.main_window.resize(640, 480)
    m.run()
    yield m
    m.close_app()


def _show(model, datasets):
    model.set_main_view_layout((1, len(datasets)))
    for col, ds in enumerate(datasets):
        model.set_main_view_rv((0, col), ds.get_id())
    model.zoom_main_view_tiles_until_partial()


def _center(model, col):
    return model.get_main_view_rv((0, col)).get_visible_region_center()


def _contains(model, col, pixel):
    return model.get_main_view_rv_visible_region((0, col)).contains(*pixel)


def _offset(reference, target):
    return (reference[0] - target[0], reference[1] - target[1])


def _crosshairs(model, monkeypatch, columns):
    """The pixel the main view's crosshair is drawn at in each tile."""
    drawn = []
    monkeypatch.setattr(
        model.main_view,
        "_draw_crosshair_at_coord",
        lambda coord, widget, scale: drawn.append((coord.x(), coord.y())),
    )
    for col in range(columns):
        rv = model.get_main_view_rv((0, col))
        model.main_view._draw_pixel_highlight(rv, rv._image_widget, None)
    return drawn


@pytest.mark.integration
def test_main_view_links_same_size_scenes_by_ground(model, monkeypatch, tmp_path):
    a = model.load_dataset(str(_shifted_copy(tmp_path, "a.tif", 0, 0)))
    b = model.load_dataset(str(_shifted_copy(tmp_path, "b.tif", 60, 40)))
    _show(model, [a, b])
    model.set_context_pane_dataset_chooser_id(a.get_id())

    assert model.click_link_button()
    assert model.main_view._link_view_state == GeographicLinkState.SPATIAL

    model.click_raster_coord_context_pane((100, 90))

    centers = [_center(model, col) for col in range(2)]
    assert _contains(model, 0, (100, 90))
    assert _offset(centers[0], centers[1]) == pytest.approx((60, 40), abs=1)
    model.click_raster_coord_main_view_rv((0, 0), (100, 90))
    assert _crosshairs(model, monkeypatch, 2) == [(100, 90), (40, 50)]


@pytest.mark.integration
def test_main_view_links_georeferenced_and_ungeoreferenced_scenes_by_pair(model, monkeypatch, tmp_path):
    a = model.load_dataset(str(_shifted_copy(tmp_path, "a.tif", 0, 0)))
    b = model.load_dataset(str(_shifted_copy(tmp_path, "b.tif", 60, 40)))
    c = model.load_dataset(np.zeros((1, a.get_height(), a.get_width()), dtype=np.float32))
    _show(model, [a, b, c])
    model.set_context_pane_dataset_chooser_id(a.get_id())

    assert model.click_link_button()
    assert model.main_view._link_view_state == GeographicLinkState.SPATIAL

    model.click_raster_coord_context_pane((100, 90))

    centers = [_center(model, col) for col in range(3)]
    assert _contains(model, 0, (100, 90))
    assert _offset(centers[0], centers[1]) == pytest.approx((60, 40), abs=1)
    assert _offset(centers[0], centers[2]) == pytest.approx((0, 0), abs=1)
    model.click_raster_coord_main_view_rv((0, 0), (100, 90))
    assert _crosshairs(model, monkeypatch, 3) == [(100, 90), (40, 50), (100, 90)]


@pytest.mark.integration
def test_main_view_draws_no_crosshair_for_a_dataset_it_cannot_link(model, monkeypatch, tmp_path):
    a = model.load_dataset(str(_shifted_copy(tmp_path, "a.tif", 0, 0)))
    b = model.load_dataset(str(_shifted_copy(tmp_path, "b.tif", 60, 40)))
    unlinkable = model.load_dataset(np.zeros((1, 30, 20), dtype=np.float32))
    _show(model, [a, b])
    assert model.click_link_button()
    # A pixel selected in a pane outside the main view, as the zoom pane's click handler sets it.
    model.main_view.set_pixel_highlight(SinglePixelSelection(QPoint(5, 5), unlinkable))

    assert _crosshairs(model, monkeypatch, 2) == []


@pytest.mark.integration
@pytest.mark.parametrize("click, expected", [((100, 90), (40, 50)), ((10, 10), None)])
def test_linked_click_reads_spectrum_dataset_at_linked_pixel(model, tmp_path, click, expected):
    a = model.load_dataset(str(_shifted_copy(tmp_path, "a.tif", 0, 0)))
    b = model.load_dataset(str(_shifted_copy(tmp_path, "b.tif", 60, 40)))
    _show(model, [a, b])
    assert model.click_link_button()
    model.set_spectrum_plot_dataset(b.get_id())

    model.click_raster_coord_main_view_rv((0, 0), click)

    spectrum = model.app_state.get_active_spectrum()
    if expected is None:
        assert spectrum is None
    else:
        assert spectrum.get_dataset() is b
        assert tuple(spectrum.get_point()) == expected


@pytest.mark.integration
def test_link_refused_when_any_displayed_pair_cannot_link(model, monkeypatch, tmp_path):
    a = model.load_dataset(str(_shifted_copy(tmp_path, "a.tif", 0, 0)))
    b = model.load_dataset(str(_shifted_copy(tmp_path, "b.tif", 60, 40)))
    c = model.load_dataset(np.zeros((1, 30, 20), dtype=np.float32))
    model.set_main_view_layout((1, 3))
    for col, ds in enumerate([a, b, c]):
        model.set_main_view_rv((0, col), ds.get_id())
    refusals = []
    monkeypatch.setattr(main_view.QMessageBox, "information", lambda *args: refusals.append(args))

    assert not model.click_link_button()
    assert len(refusals) == 1


@pytest.mark.integration
def test_link_state_follows_a_tile_swap(model, tmp_path):
    a = model.load_dataset(str(_shifted_copy(tmp_path, "a.tif", 0, 0)))
    b = model.load_dataset(str(_shifted_copy(tmp_path, "b.tif", 60, 40)))
    ungeoreferenced = model.load_dataset(np.zeros((1, a.get_height(), a.get_width()), dtype=np.float32))
    _show(model, [ungeoreferenced, b])
    assert model.click_link_button()
    assert model.main_view._link_view_state == GeographicLinkState.PIXEL

    model.set_main_view_rv((0, 0), a.get_id())

    assert model.is_main_view_linked()
    assert model.main_view._link_view_state == GeographicLinkState.SPATIAL


@pytest.mark.integration
def test_linked_click_reads_clicked_dataset_at_clicked_pixel(model, tmp_path):
    a = model.load_dataset(str(_shifted_copy(tmp_path, "a.tif", 0, 0)))
    b = model.load_dataset(str(_shifted_copy(tmp_path, "b.tif", 60, 40)))
    _show(model, [a, b])
    assert model.click_link_button()

    model.click_raster_coord_main_view_rv((0, 0), (100, 90))

    spectrum = model.app_state.get_active_spectrum()
    assert spectrum.get_dataset() is a
    assert tuple(spectrum.get_point()) == (100, 90)


@pytest.mark.integration
def test_linked_click_clears_spectrum_from_a_dataset_it_cannot_link(model, tmp_path):
    a = model.load_dataset(str(_shifted_copy(tmp_path, "a.tif", 0, 0)))
    b = model.load_dataset(str(_shifted_copy(tmp_path, "b.tif", 60, 40)))
    unlinkable = model.load_dataset(np.zeros((1, 30, 20), dtype=np.float32))
    _show(model, [a, b])
    assert model.click_link_button()
    model.set_spectrum_plot_dataset(unlinkable.get_id())

    model.click_raster_coord_main_view_rv((0, 0), (100, 90))

    assert model.app_state.get_active_spectrum() is None


def _click_unlinked(model, pane, point):
    """Click ``point`` in the main view's single tile or in the zoom pane, with linking off."""
    assert not model.is_main_view_linked()
    if pane == "main":
        model.click_raster_coord_main_view_rv((0, 0), point)
    else:
        model.zoom_pane.click_pixel.emit((0, 0), QPoint(*point))


@pytest.mark.integration
@pytest.mark.parametrize("pane", ["main", "zoom"])
@pytest.mark.parametrize("click, expected", [((100, 90), (40, 50)), ((10, 10), None)])
def test_unlinked_click_reads_spectrum_dataset_at_linked_pixel(model, tmp_path, pane, click, expected):
    a = model.load_dataset(str(_shifted_copy(tmp_path, "a.tif", 0, 0)))
    b = model.load_dataset(str(_shifted_copy(tmp_path, "b.tif", 60, 40)))
    _show(model, [a])
    model.set_zoom_pane_dataset(a.get_id())
    model.set_spectrum_plot_dataset(b.get_id())

    _click_unlinked(model, pane, click)

    spectrum = model.app_state.get_active_spectrum()
    if expected is None:
        assert spectrum is None
    else:
        assert spectrum.get_dataset() is b
        assert tuple(spectrum.get_point()) == expected


@pytest.mark.integration
def test_unlinked_click_reads_spectrum_dataset_on_another_grid_at_linked_pixel(model):
    a = model.load_dataset(str(_DATASETS / "caltech_4_100_150_nm"))
    b = model.load_dataset(str(_EPSG4087))
    _show(model, [a])
    model.set_spectrum_plot_dataset(b.get_id())
    click = (50, 50)
    expected = reference_pixel_to_target_pixel_ds(click, a, b)
    assert expected is not None and tuple(expected) != click

    _click_unlinked(model, "main", click)

    spectrum = model.app_state.get_active_spectrum()
    assert spectrum.get_dataset() is b
    assert tuple(spectrum.get_point()) == tuple(expected)


@pytest.mark.integration
@pytest.mark.parametrize("pane", ["main", "zoom"])
def test_unlinked_click_clears_spectrum_from_a_dataset_it_cannot_link(model, tmp_path, pane):
    a = model.load_dataset(str(_shifted_copy(tmp_path, "a.tif", 0, 0)))
    unlinkable = model.load_dataset(np.zeros((1, 30, 20), dtype=np.float32))
    _show(model, [a])
    model.set_zoom_pane_dataset(a.get_id())
    model.set_spectrum_plot_dataset(unlinkable.get_id())

    _click_unlinked(model, pane, (10, 10))

    assert model.app_state.get_active_spectrum() is None


@pytest.mark.integration
@pytest.mark.parametrize("pane", ["main", "zoom"])
@pytest.mark.parametrize("lock", [True, False])
def test_unlinked_click_reads_clicked_dataset_at_clicked_pixel(model, tmp_path, pane, lock):
    a = model.load_dataset(str(_shifted_copy(tmp_path, "a.tif", 0, 0)))
    _show(model, [a])
    model.set_zoom_pane_dataset(a.get_id())
    if lock:
        model.set_spectrum_plot_dataset(a.get_id())

    _click_unlinked(model, pane, (100, 90))

    spectrum = model.app_state.get_active_spectrum()
    assert spectrum.get_dataset() is a
    assert tuple(spectrum.get_point()) == (100, 90)


def _scrolled_center(rv):
    """The raster point at the middle of ``rv``'s viewport, from its scroll position."""
    scroll_area, scale = rv._scroll_area, rv.get_scale()
    return (
        (scroll_area.horizontalScrollBar().value() + scroll_area.viewport().width() / 2) / scale,
        (scroll_area.verticalScrollBar().value() + scroll_area.viewport().height() / 2) / scale,
    )


@pytest.mark.integration
@pytest.mark.parametrize("scale", [4, 5.5, 7.3])
def test_make_point_visible_centers_the_point(model, tmp_path, scale):
    a = model.load_dataset(str(_shifted_copy(tmp_path, "a.tif", 0, 0)))
    _show(model, [a])
    rv = model.get_main_view_rv((0, 0))
    rv.scale_image(scale)

    for point in [(80.5, 70.5), (83.25, 66.75), (90, 72)]:
        rv.make_point_visible(*point)

        # A scroll position is a whole screen pixel, so the center is within half of one.
        assert _scrolled_center(rv) == pytest.approx(point, abs=0.5 / scale + 1e-9)
        assert rv.get_visible_region_center() == pytest.approx(_scrolled_center(rv))


@pytest.mark.integration
@pytest.mark.parametrize("shift", [(0, 0), (60, 40)])
def test_linked_scroll_centers_follower_on_the_same_ground(model, tmp_path, shift):
    a = model.load_dataset(str(_shifted_copy(tmp_path, "a.tif", 0, 0)))
    b = model.load_dataset(str(_shifted_copy(tmp_path, "b.tif", *shift)))
    _show(model, [a, b])
    assert model.click_link_button()
    assert model.main_view._link_view_state == GeographicLinkState.SPATIAL
    leader, follower = model.get_main_view_rv((0, 0)), model.get_main_view_rv((0, 1))
    leader.make_point_visible(100, 90)

    for dx, dy in [(7, 5), (13, 3), (5, 11)]:
        model.scroll_main_view_rv((0, 0), dx, dy)

        x, y = _scrolled_center(leader)
        assert _scrolled_center(follower) == pytest.approx(
            (x - shift[0], y - shift[1]), abs=0.5 / follower.get_scale() + 1e-9
        )


@pytest.mark.integration
def test_context_click_centers_coarser_linked_tile_on_the_pixel_center(model, tmp_path):
    a = model.load_dataset(str(_shifted_copy(tmp_path, "a.tif", 0, 0)))
    b = model.load_dataset(str(_coarse_copy(tmp_path)))
    gt_a, gt_b = a.get_geo_transform(), b.get_geo_transform()
    assert gt_b == pytest.approx((gt_a[0], 2 * gt_a[1], 0, gt_a[3], 0, 2 * gt_a[5]))
    model.set_main_view_layout((1, 2))
    for col, ds in enumerate([b, a]):
        model.set_main_view_rv((0, col), ds.get_id())
        model.get_main_view_rv((0, col)).scale_image(8)
    model.set_context_pane_dataset_chooser_id(a.get_id())
    assert model.click_link_button()
    assert model.main_view._link_view_state == GeographicLinkState.SPATIAL

    model.main_view.make_reference_point_visible(85, 71, model.get_context_pane_rasterview())

    # The centre of A(85, 71) is (42.75, 35.75) in B and (85.5, 71.5) in A.
    for col, expected in [(0, (42.75, 35.75)), (1, (85.5, 71.5))]:
        rv = model.get_main_view_rv((0, col))
        assert _scrolled_center(rv) == pytest.approx(expected, abs=0.5 / rv.get_scale() + 1e-9)


def _linked_pair(model, leader, follower):
    """Show ``leader`` in active tile (0, 0) and ``follower`` in (0, 1), with linking on."""
    model.set_main_view_layout((1, 2))
    model.set_main_view_rv((0, 0), leader.get_id())
    model.set_main_view_rv((0, 1), follower.get_id())
    model.activate_main_view_rv((0, 0))
    assert model.click_link_button()
    return model.get_main_view_rv((0, 0)), model.get_main_view_rv((0, 1))


def _mapped_center(leader, follower):
    """The leader's visible centre mapped into the follower's dataset."""
    return reference_point_to_target_point_rasterview(leader.get_visible_region_center(), leader, follower)


@pytest.mark.integration
def test_linked_scale_ratio_follows_pixel_size(model, tmp_path):
    fine = model.load_dataset(str(_shifted_copy(tmp_path, "a.tif", 0, 0)))
    coarse = model.load_dataset(str(_coarse_copy(tmp_path)))
    model.set_main_view_layout((1, 2))
    model.set_main_view_rv((0, 0), fine.get_id())
    model.set_main_view_rv((0, 1), coarse.get_id())
    fine_rv, coarse_rv = model.get_main_view_rv((0, 0)), model.get_main_view_rv((0, 1))

    assert linked_scale_ratio(fine_rv, coarse_rv) == pytest.approx(2, rel=1e-9)
    assert linked_scale_ratio(coarse_rv, fine_rv) == pytest.approx(0.5, rel=1e-9)


@pytest.mark.integration
@pytest.mark.parametrize("size", [(640, 480), (620, 470)])
def test_linked_scale_ratio_is_exactly_one_for_the_same_georeferenced_dataset(model, tmp_path, size):
    model.main_window.resize(*size)
    a = model.load_dataset(str(_shifted_copy(tmp_path, "a.tif", 0, 0)))
    _grid_at_8x(model, [a, a])
    assert model.click_link_button()
    model.select_main_view_zoom_option(16)

    assert linked_scale_ratio(model.get_main_view_rv((0, 1)), model.get_main_view_rv((0, 0))) == 1.0
    assert model.get_main_view_rv((0, 0)).get_scale() == 16


@pytest.mark.integration
def test_linked_scale_ratio_is_one_for_a_pixel_link(model):
    a = model.load_dataset(str(_EPSG4087))
    b = model.load_dataset(np.zeros((1, a.get_height(), a.get_width()), dtype=np.float32))
    model.set_main_view_layout((1, 2))
    model.set_main_view_rv((0, 0), a.get_id())
    model.set_main_view_rv((0, 1), b.get_id())

    assert linked_scale_ratio(model.get_main_view_rv((0, 0)), model.get_main_view_rv((0, 1))) == 1.0


@pytest.mark.integration
def test_linked_scale_ratio_raises_without_a_link_or_a_dataset(model, tmp_path):
    a = model.load_dataset(str(_shifted_copy(tmp_path, "a.tif", 0, 0)))
    far = model.load_dataset(str(_shifted_copy(tmp_path, "far.tif", 1000, 0)))
    model.set_main_view_layout((1, 3))
    model.set_main_view_rv((0, 0), a.get_id())
    model.set_main_view_rv((0, 1), far.get_id())
    model.set_main_view_rv((0, 2), -1)
    rvs = [model.get_main_view_rv((0, col)) for col in range(3)]

    with pytest.raises(ValueError, match="NO_LINK"):
        linked_scale_ratio(rvs[0], rvs[1])
    with pytest.raises(ValueError, match="must have a dataset"):
        linked_scale_ratio(rvs[0], rvs[2])


def _option_4(model):
    model.select_main_view_zoom_option(4)


def _fit(model):
    model.click_zoom_to_fit()


def _ctrl_wheel(model):
    model.ctrl_scroll_main_view_rv((0, 0), notches=3)


@pytest.mark.integration
@pytest.mark.parametrize("zoom", [_option_4, _fit, _ctrl_wheel])
def test_spatial_linked_zoom_shows_the_same_ground(model, tmp_path, zoom):
    fine = model.load_dataset(str(_shifted_copy(tmp_path, "a.tif", 0, 0)))
    coarse = model.load_dataset(str(_coarse_copy(tmp_path)))
    fine_rv, coarse_rv = _linked_pair(model, fine, coarse)
    assert model.main_view._link_view_state == GeographicLinkState.SPATIAL

    zoom(model)

    assert fine_rv.get_scale() != 1.0
    # Equal ground extent needs a scale proportional to pixel size.
    assert coarse_rv.get_scale() == pytest.approx(2 * fine_rv.get_scale(), rel=1e-9)
    assert coarse_rv.get_visible_region_center() == pytest.approx(_mapped_center(fine_rv, coarse_rv), abs=0.5)


@pytest.mark.integration
def test_spatial_linked_follower_exceeds_the_maximum_zoom(model, tmp_path):
    fine = model.load_dataset(str(_shifted_copy(tmp_path, "a.tif", 0, 0)))
    coarse = model.load_dataset(str(_coarse_copy(tmp_path)))
    fine_rv, coarse_rv = _linked_pair(model, fine, coarse)

    model.select_main_view_zoom_option(16)

    assert fine_rv.get_scale() == 16
    assert coarse_rv.get_scale() == pytest.approx(32, rel=1e-9)
    assert coarse_rv.get_visible_region_center() == pytest.approx(
        _mapped_center(fine_rv, coarse_rv), abs=0.5 / 32 + 1e-9
    )


def _shoelace(points):
    return abs(sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(points, points[1:] + points[:1]))) / 2


@pytest.mark.integration
def test_spatial_linked_zoom_matches_ground_area_across_crs(model, tmp_path):
    leader_ds = model.load_dataset(str(_EPSG4087))
    follower_ds = model.load_dataset(str(_reprojected_same_size(tmp_path, 32611)))
    leader, follower = _linked_pair(model, leader_ds, follower_ds)

    model.select_main_view_zoom_option(4)

    # The follower's viewport, mapped into the leader's dataset and drawn at the
    # leader's scale, covers the same screen area as the follower's viewport.
    viewport, scale = follower._scroll_area.viewport(), follower.get_scale()
    h, v = follower.get_scrollbar_state()
    corners = [
        ((h + x) / scale, (v + y) / scale)
        for x, y in [
            (0, 0),
            (viewport.width(), 0),
            (viewport.width(), viewport.height()),
            (0, viewport.height()),
        ]
    ]
    mapped = [reference_point_to_target_point_rasterview(c, follower, leader) for c in corners]
    leader_screen_area = _shoelace(mapped) * leader.get_scale() ** 2
    assert np.sqrt(leader_screen_area / (viewport.width() * viewport.height())) == pytest.approx(1, rel=0.01)


@pytest.mark.integration
def test_linked_zoom_is_capped_at_the_maximum_widget_size(model, monkeypatch, tmp_path):
    fine = model.load_dataset(str(_shifted_copy(tmp_path, "a.tif", 0, 0)))
    coarse = model.load_dataset(str(_coarse_copy(tmp_path)))
    fine_rv, coarse_rv = _linked_pair(model, fine, coarse)
    messages = []
    monkeypatch.setattr(model.app_state, "show_status_text", lambda text, seconds=0: messages.append(text))

    model.main_view.set_scale(1e6)
    model.run()

    assert fine_rv.get_scale() < 1e6
    for rv in (fine_rv, coarse_rv):
        size = rv._image_widget.size()
        assert max(size.width(), size.height()) <= main_view.QWIDGETSIZE_MAX
    assert coarse_rv.get_scale() == pytest.approx(2 * fine_rv.get_scale(), rel=1e-9)
    assert len(messages) == 1 and "Zoom limited" in messages[0]


@pytest.mark.integration
def test_link_on_matches_the_active_tiles_zoom(model, tmp_path):
    fine = model.load_dataset(str(_shifted_copy(tmp_path, "a.tif", 0, 0)))
    coarse = model.load_dataset(str(_coarse_copy(tmp_path)))
    model.set_main_view_layout((1, 2))
    model.set_main_view_rv((0, 0), coarse.get_id())
    model.set_main_view_rv((0, 1), fine.get_id())
    model.activate_main_view_rv((0, 1))
    model.select_main_view_zoom_option(4)
    assert model.get_main_view_rv_scale((0, 0)) == 1.0

    assert model.click_link_button()

    assert model.get_main_view_rv_scale((0, 1)) == 4
    assert model.get_main_view_rv_scale((0, 0)) == pytest.approx(8, rel=1e-9)


def _fine_and_coarse(model, tmp_path):
    """A at the fixture's pixel size and B at twice it on the same origin, so B(x, y) is A(2x, 2y)."""
    a = model.load_dataset(str(_shifted_copy(tmp_path, "a.tif", 0, 0)))
    b = model.load_dataset(str(_coarse_copy(tmp_path)))
    return a, b


def _grid_at_8x(model, datasets):
    """Show ``datasets`` in a 1-row main view, each tile zoomed to 8x through the toolbar."""
    model.set_main_view_layout((1, len(datasets)))
    for col, ds in enumerate(datasets):
        model.set_main_view_rv((0, col), ds.get_id())
        model.activate_main_view_rv((0, col))
        model.select_main_view_zoom_option(8)


def _corners(rect):
    return [rect.topLeft(), rect.topRight(), rect.bottomRight(), rect.bottomLeft()]


@pytest.mark.integration
def test_linked_context_pane_outlines_another_tile_mapped_onto_its_dataset(model, tmp_path):
    a, b = _fine_and_coarse(model, tmp_path)
    _grid_at_8x(model, [b, a])
    model.set_context_pane_dataset_chooser_id(a.get_id())
    recorded = model.get_context_pane_highlight_regions()
    assert set(recorded) == {a.get_id(), b.get_id()}
    assert model.get_context_pane_compatible_highlights(a.get_id()) == recorded[a.get_id()]

    assert model.click_link_button()

    recorded = model.get_context_pane_highlight_regions()
    (a_region,), (b_region,) = recorded[a.get_id()], recorded[b.get_id()]
    boxes = model.get_context_pane_compatible_highlights(a.get_id())
    assert all(isinstance(box, QPolygon) for box in boxes)
    assert sorted([(p.x(), p.y()) for p in box] for box in boxes) == sorted(
        [
            [(p.x(), p.y()) for p in _corners(a_region)],
            [(2 * p.x(), 2 * p.y()) for p in _corners(b_region)],
        ]
    )

    assert not model.click_link_button()

    assert model.get_context_pane_compatible_highlights(
        a.get_id()
    ) == model.get_context_pane_highlight_region(a.get_id())


def _show_zoom_pane_on(model, dataset):
    model.click_zoom_pane_display_toggle()
    model.set_zoom_pane_dataset(dataset.get_id())
    model.set_zoom_pane_zoom_level(8)


@pytest.mark.integration
@pytest.mark.parametrize("click, centre", [((84, 70), (42.25, 35.25)), ((85, 71), (42.75, 35.75))])
def test_linked_zoom_pane_centres_a_pixel_selected_in_another_dataset(
    model, monkeypatch, tmp_path, click, centre
):
    a, b = _fine_and_coarse(model, tmp_path)
    _grid_at_8x(model, [b, a])
    _show_zoom_pane_on(model, b)
    assert model.click_link_button()

    model.click_raster_coord_main_view_rv((0, 1), click)

    zoom_rv = model.get_zoom_pane_rasterview()
    assert model.get_zoom_pane_dataset() is b
    # ``centre`` is the centre of the clicked A pixel in B; B(42, 35) contains it.
    assert _scrolled_center(zoom_rv) == pytest.approx(centre, abs=0.5 / zoom_rv.get_scale() + 1e-9)
    drawn = []
    monkeypatch.setattr(
        model.zoom_pane,
        "_draw_crosshair_at_coord",
        lambda coord, widget, scale: drawn.append((coord.x(), coord.y())),
    )
    model.zoom_pane._draw_pixel_highlight(zoom_rv, zoom_rv._image_widget, None)
    assert drawn == [(42, 35)]


@pytest.mark.integration
def test_linked_click_marks_the_coarser_pixel_containing_its_centre(model, monkeypatch, tmp_path):
    a, b = _fine_and_coarse(model, tmp_path)
    _grid_at_8x(model, [b, a])
    assert model.click_link_button()

    model.click_raster_coord_main_view_rv((0, 1), (85, 71))

    assert _crosshairs(model, monkeypatch, 2) == [(42, 35), (85, 71)]


@pytest.mark.integration
def test_linked_click_reads_the_coarser_spectrum_at_the_pixel_containing_its_centre(model, tmp_path):
    a, b = _fine_and_coarse(model, tmp_path)
    _grid_at_8x(model, [b, a])
    assert model.click_link_button()
    model.set_spectrum_plot_dataset(b.get_id())

    model.click_raster_coord_main_view_rv((0, 1), (85, 71))

    spectrum = model.app_state.get_active_spectrum()
    assert spectrum.get_dataset() is b
    assert tuple(spectrum.get_point()) == (42, 35)
    np.testing.assert_array_equal(spectrum.get_spectrum(), b.get_all_bands_at(42, 35))


@pytest.mark.integration
@pytest.mark.parametrize("click", [(0, 0), (4, 0), (0, 4)])
def test_linked_click_whose_centre_is_just_outside_the_top_left_edge_reads_no_spectrum(
    model, tmp_path, click
):
    a = model.load_dataset(str(_shifted_copy(tmp_path, "a.tif", 0, 0)))
    b = model.load_dataset(str(_coarse_copy(tmp_path, dx=1, dy=1)))
    _grid_at_8x(model, [a, b])
    assert model.click_link_button()
    model.set_spectrum_plot_dataset(b.get_id())

    model.click_raster_coord_main_view_rv((0, 0), click)

    assert model.app_state.get_active_spectrum() is None


@pytest.mark.integration
@pytest.mark.parametrize("visible_corner, recentres", [("bottom_right", False), ("top_left", True)])
def test_linked_selection_recentres_only_when_the_marked_pixel_is_not_visible(
    model, tmp_path, visible_corner, recentres
):
    a, b = _fine_and_coarse(model, tmp_path)
    _grid_at_8x(model, [b, b])
    assert model.click_link_button()
    model.select_main_view_zoom_option(16)
    # The active tile holds the selected scale exactly; the other tile's linked scale is computed.
    rv = model.get_main_view_rv((0, 1))
    assert rv.get_scale() == 16
    # B(42, 35) is the pixel marked for A(85, 71); B(43, 36) holds A(85, 71)'s upper-left corner.
    # Scroll B so the visible region ends just after B(42, 35), or starts at B(43, 36).
    width, height = rv.get_visible_region().width(), rv.get_visible_region().height()
    left, top = (43 - width, 36 - height) if visible_corner == "bottom_right" else (43, 36)
    rv._scroll_area.horizontalScrollBar().setValue(left * 16)
    rv._scroll_area.verticalScrollBar().setValue(top * 16)
    visible = rv.get_visible_region()
    assert visible.topLeft() == QPoint(left, top)
    assert visible.contains(QPoint(42, 35)) != recentres
    before = rv.get_scrollbar_state()

    model.main_view.set_pixel_highlight(
        SinglePixelSelection(QPoint(85, 71), a), recenter=RecenterMode.IF_NOT_VISIBLE
    )

    assert (rv.get_scrollbar_state() != before) == recentres
    assert rv.get_visible_region().contains(QPoint(42, 35))


@pytest.mark.integration
def test_unlinked_zoom_pane_switches_to_the_clicked_dataset(model, tmp_path):
    a, b = _fine_and_coarse(model, tmp_path)
    _grid_at_8x(model, [b, a])
    _show_zoom_pane_on(model, b)

    model.click_raster_coord_main_view_rv((0, 1), (84, 70))

    assert model.get_zoom_pane_dataset() is a
    assert model.get_zoom_pane_selected_pixel() == (84, 70)


@pytest.mark.integration
def test_linked_zoom_pane_switches_to_the_clicked_dataset_when_it_cannot_link(model, tmp_path):
    a, b = _fine_and_coarse(model, tmp_path)
    unlinkable = model.load_dataset(np.zeros((1, 30, 20), dtype=np.float32))
    _grid_at_8x(model, [b, a])
    _show_zoom_pane_on(model, unlinkable)
    assert model.click_link_button()

    model.click_raster_coord_main_view_rv((0, 1), (84, 70))

    assert model.get_zoom_pane_dataset() is a
    assert model.get_zoom_pane_selected_pixel() == (84, 70)


@pytest.mark.integration
def test_linked_zoom_pane_shows_the_clicked_dataset_when_it_has_none(model, tmp_path):
    a, b = _fine_and_coarse(model, tmp_path)
    closed = model.load_dataset(np.zeros((1, 30, 20), dtype=np.float32))
    _grid_at_8x(model, [b, a])
    _show_zoom_pane_on(model, closed)
    model.close_dataset(closed.get_id())
    assert model.get_zoom_pane_dataset() is None
    assert model.click_link_button()

    model.click_raster_coord_main_view_rv((0, 1), (84, 70))

    assert model.get_zoom_pane_dataset() is a
    assert model.get_zoom_pane_selected_pixel() == (84, 70)


@pytest.mark.integration
def test_context_pane_on_a_coarser_dataset_recentres_only_when_the_main_view_leaves_it(model, tmp_path):
    a, b = _fine_and_coarse(model, tmp_path)
    model.set_main_view_rv((0, 0), a.get_id())
    model.set_context_pane_dataset_chooser_id(b.get_id())
    main_rv, context_rv = model.get_main_view_rv((0, 0)), model.get_context_pane_rasterview()
    main_rv.scale_image(8)
    main_rv.make_point_visible(80, 70)
    context_rv.scale_image(4)
    context_rv.make_point_visible(45, 40)
    viewport = main_rv.get_visible_region()
    mapped = model.context_pane._transform_viewport_to_polygon(viewport, a, b).boundingRect()
    assert context_rv.get_visible_region().contains(mapped)
    assert not context_rv.get_visible_region().contains(viewport)
    before = context_rv.get_scrollbar_state()

    model.context_pane.set_viewport_highlight([viewport], [main_rv])

    assert context_rv.get_scrollbar_state() == before

    main_rv.make_point_visible(150, 125)
    model.context_pane.set_viewport_highlight([main_rv.get_visible_region()], [main_rv])

    assert context_rv.get_visible_region().contains(QPoint(75, 62))
