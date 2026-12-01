import json
import logging
from typing import Any, Callable, Dict, List, Optional, Tuple, TYPE_CHECKING

from PySide6.QtCore import *

from osgeo import gdal, gdalconst, ogr, osr

from .mosaic_ingestion import is_dataset_georeferenced
from .roi import RegionOfInterest
from .selection import (
    SelectionType,
    SinglePixelSelection,
    MultiPixelSelection,
    RectangleSelection,
    PolygonSelection,
)

if TYPE_CHECKING:
    from .dataset import RasterDataSet


logger = logging.getLogger(__name__)


def _wgs84() -> osr.SpatialReference:
    wgs84 = osr.SpatialReference()
    wgs84.ImportFromEPSG(4326)
    wgs84.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    return wgs84


def _raster_to_lon_lat(dataset: "RasterDataSet") -> Callable[[float, float], Tuple[float, float]]:
    """
    Returns a function mapping a raster point ``(x, y)`` of ``dataset``, where
    pixel ``(c, r)`` covers ``[c, c + 1) x [r, r + 1)``, to WGS84
    ``(longitude, latitude)`` in degrees, through the dataset's geotransform
    and spatial reference.

    Raises ``ValueError`` if ``dataset`` is not georeferenced (see
    ``is_dataset_georeferenced``), and ``RuntimeError`` if GDAL has no
    transformation from its spatial reference to WGS84 or cannot transform a
    point.
    """
    if not is_dataset_georeferenced(dataset):
        raise ValueError(
            f'Dataset "{dataset.get_name()}" is not georeferenced, so its ROIs cannot be '
            + "exported to GeoJSON, which records longitude and latitude."
        )
    geo_transform = dataset.get_geo_transform()
    with osr.ExceptionMgr(useExceptions=True):
        transform = osr.CoordinateTransformation(dataset.get_spatial_ref(), _wgs84())

    def to_lon_lat(x: float, y: float) -> Tuple[float, float]:
        gx, gy = gdal.ApplyGeoTransform(geo_transform, x, y)
        with osr.ExceptionMgr(useExceptions=True):
            lon, lat, _ = transform.TransformPoint(gx, gy)
        return (lon, lat)

    return to_lon_lat


def _polygon(corners: List[Tuple[float, float]], to_lon_lat) -> ogr.Geometry:
    """A polygon through the raster points ``corners``, in longitude and latitude."""
    ring = ogr.Geometry(ogr.wkbLinearRing)
    for x, y in corners:
        ring.AddPoint_2D(*to_lon_lat(x, y))
    ring.CloseRings()

    poly = ogr.Geometry(ogr.wkbPolygon)
    poly.AddGeometry(ring)
    return poly


def _roi_feature_defn() -> ogr.FeatureDefn:
    """The fields of an exported ROI feature."""
    feature_def = ogr.FeatureDefn("ROI")
    feature_def.AddFieldDefn(ogr.FieldDefn("name"))
    feature_def.AddFieldDefn(ogr.FieldDefn("color"))
    feature_def.AddFieldDefn(ogr.FieldDefn("description"))
    feature_def.AddFieldDefn(ogr.FieldDefn("raster_width", ogr.OFTInteger))
    feature_def.AddFieldDefn(ogr.FieldDefn("raster_height", ogr.OFTInteger))
    return feature_def


def _pixel_polygon(p: QPoint, to_lon_lat) -> ogr.Geometry:
    x, y = p.x(), p.y()
    return _polygon([(x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1)], to_lon_lat)


def export_roi_list_to_geojson_file(
    roi_list: List[RegionOfInterest], dataset: "RasterDataSet", filename, pretty=False
):
    """
    Exports a list of Regions of Interest drawn on ``dataset`` into an RFC 7946
    GeoJSON file: a FeatureCollection whose coordinates are WGS84 longitude
    and latitude, with no ``crs`` member.  See :func:`roi_to_ogr_feature` for
    how each selection maps to a geometry.

    Raises ``ValueError`` if ``dataset`` is not georeferenced, before the file
    is created.
    """
    to_lon_lat = _raster_to_lon_lat(dataset)
    features = [roi_to_ogr_feature(roi, to_lon_lat) for roi in roi_list]

    driver = gdal.GetDriverByName("GeoJSON")
    output = driver.Create(filename, 0, 0)
    layer = output.CreateLayer("ROIs", srs=_wgs84(), options=["RFC7946=YES"])
    feature_def = _roi_feature_defn()
    for i in range(feature_def.GetFieldCount()):
        layer.CreateField(feature_def.GetFieldDefn(i))

    for feature in features:
        layer_feature = ogr.Feature(layer.GetLayerDefn())
        layer_feature.SetFrom(feature)
        layer.CreateFeature(layer_feature)

    # This causes the dataset to be written back to disk.
    layer = None
    output = None
    driver = None

    if pretty:
        with open(filename) as f:
            data = json.load(f)

        with open(filename, "w") as f:
            json.dump(data, f, indent=2)


def export_roi_to_geojson_file(roi: RegionOfInterest, dataset: "RasterDataSet", filename, pretty=False):
    """
    Exports a single Region of Interest drawn on ``dataset`` into an RFC 7946
    GeoJSON file, as :func:`export_roi_list_to_geojson_file` does.
    """
    export_roi_list_to_geojson_file([roi], dataset, filename, pretty)


def roi_to_ogr_feature(
    roi: RegionOfInterest, to_lon_lat: Callable[[float, float], Tuple[float, float]]
) -> ogr.Feature:
    """
    Converts a Region of Interest into a GDAL/OGR Feature whose geometry is
    in the longitude and latitude ``to_lon_lat`` maps raster points to (see
    :func:`_raster_to_lon_lat`).  Pixel ``(c, r)`` covers the raster area
    ``[c, c + 1) x [r, r + 1)``: a single pixel becomes the polygon of its
    corners, a multi-pixel selection a multipolygon of them, a rectangle the
    polygon of its corners, and a polygon the polygon through its vertices.

    Raises ``ValueError`` if the ROI contains a selection type WISER cannot
    export.
    """
    selections = roi.get_selections()

    # The feature records the metadata of the ROI as well as its geometry.

    feature = ogr.Feature(_roi_feature_defn())

    # Set the ROI's metadata on the feature.

    feature["name"] = roi.get_name()
    feature["color"] = roi.get_color()
    feature["description"] = roi.get_description()

    # Build the geometry of the ROI now.  We try to be clever by only creating
    # a top-level group if we know we have more than one selection in the ROI.
    # If we have only one selection, we don't need the top-level group.

    geom = None
    if len(selections) > 1:
        geom = ogr.Geometry(ogr.wkbGeometryCollection)

    for sel in selections:
        sel_type = sel.get_type()

        if sel_type == SelectionType.SINGLE_PIXEL:
            poly = _pixel_polygon(sel.get_pixel(), to_lon_lat)

            if geom is not None:
                geom.AddGeometry(poly)
            else:
                geom = poly

        elif sel_type == SelectionType.MULTI_PIXEL:
            multi_poly = ogr.Geometry(ogr.wkbMultiPolygon)

            for p in sel.get_pixels():
                multi_poly.AddGeometry(_pixel_polygon(p, to_lon_lat))

            if geom is not None:
                geom.AddGeometry(multi_poly)
            else:
                geom = multi_poly

        elif sel_type == SelectionType.RECTANGLE:
            # The bottom-right point is the corner after the last pixel.
            p1 = sel.get_top_left()
            p2 = sel.get_bottom_right()
            poly = _polygon(
                [(p1.x(), p1.y()), (p2.x(), p1.y()), (p2.x(), p2.y()), (p1.x(), p2.y())], to_lon_lat
            )

            if geom is not None:
                geom.AddGeometry(poly)
            else:
                geom = poly

        elif sel_type == SelectionType.POLYGON:
            poly = _polygon([(p.x(), p.y()) for p in sel.get_points()], to_lon_lat)

            if geom is not None:
                geom.AddGeometry(poly)
            else:
                geom = poly

        else:
            raise ValueError(
                f"ROI contains a selection of type {sel_type}, "
                + "but WISER doesn't know how to export this."
            )

    geom.FlattenTo2D()
    feature.SetGeometry(geom)

    return feature


def import_geojson_file_to_rois(filename) -> List[RegionOfInterest]:
    logger.info(f"Opening dataset from file {filename}")
    dataset = gdal.OpenEx(
        filename,
        nOpenFlags=gdalconst.OF_READONLY | gdalconst.OF_VERBOSE_ERROR,
        allowed_drivers=["GeoJSON"],
    )

    rois = []
    while True:
        (feature, layer) = dataset.GetNextFeature()
        if feature is None:
            break

        logger.info(f"Feature:  {feature}\tLayer:  {layer}")

        roi = ogr_feature_to_roi(feature)
        rois.append(roi)

    return rois


def ogr_feature_to_roi(feature: ogr.Feature) -> RegionOfInterest:
    """
    This function converts a GDAL/OGR Feature object into a Region of Interest.
    """

    # Try to fetch the ROI's custom attributes off of the OGR Feature.  If this
    # fails, no biggie - we will auto-generate them.

    def try_get_attr(feature, attr, default=None):
        # This is basically the dict.get() function, but we are working against
        # GDAL Feature objects, and they don't provide get().
        try:
            return feature[attr]
        except:
            return default

    name = try_get_attr(feature, "name", "unnamed")
    color = try_get_attr(feature, "color")
    description = try_get_attr(feature, "description")

    # Get all leaf Geometry objects in the Feature; each will become a ROI
    # selection.

    def all_leaf_geometries(geom):
        # A helper function to find all leaf-geometries in the OGR Feature.
        all = []
        if geom.GetGeometryType() == ogr.wkbGeometryCollection:
            logger.debug(f"Looking for child geometries in geometry:  {geom}")
            for i in range(geom.GetGeometryCount()):
                child_geom = geom.GetGeometryRef(i)
                all.extend(all_leaf_geometries(child_geom))
        else:
            logger.debug(f"Found leaf geometry:  {geom}")
            all.append(geom)

        return all

    geometry = feature.geometry()
    geometry.FlattenTo2D()
    leaf_geoms = all_leaf_geometries(geometry)

    roi = RegionOfInterest(name, color)
    roi.set_description(description)
    for geom in leaf_geoms:
        geom_type = geom.GetGeometryType()

        logger.debug(f"Converting geometry {geom} of type {geom_type}")

        if geom_type == ogr.wkbPoint:
            # Single-point selection
            point = QPoint(geom.GetX(), geom.GetY())
            sel = SinglePixelSelection(point)
            roi.add_selection(sel)

        elif geom_type == ogr.wkbMultiPoint:
            # Multi-point selection

            # Get the points in the multi-point geometry so we can store them.
            # GDAL/OGR puts multi-point points into sub-geometries in the parent
            # geometry.

            points = []
            for i in range(geom.GetGeometryCount()):
                child_geom = geom.GetGeometryRef(i)
                # child_type = child_geom.GetGeometryType() # Should be ogr.wkbPoint

                point = QPoint(child_geom.GetX(), child_geom.GetY())
                points.append(point)

            sel = MultiPixelSelection(points)
            roi.add_selection(sel)

        elif geom_type == ogr.wkbPolygon:
            # Either a polygon or a rectangle.

            # Get the points in the polygon so we can analyze them.  GDAL/OGR
            # puts polygon points into a linear-ring sub-geometry, so we have to
            # pull that out.

            if geom.GetGeometryCount() > 1:
                raise ValueError(
                    "WISER doesn't know how to handle polygons " + "with multiple sub-geometries."
                )

            geom = geom.GetGeometryRef(0)

            points = []
            for i in range(geom.GetPointCount()):
                point = QPoint(geom.GetX(i), geom.GetY(i))
                points.append(point)

            rect = get_rectangle_from_points(points)
            if rect:
                sel = RectangleSelection(rect[0], rect[1])
            else:
                sel = PolygonSelection(points)

            roi.add_selection(sel)

        else:
            raise ValueError(
                "Feature contains a geometry of type "
                + f"{geom_type}, but WISER doesn't know how to import this."
            )

    return roi


def get_rectangle_from_points(points):
    """
    Given a list of points, this function determines if the points form a
    rectangle.  If so, the function returns two opposite corners of the
    rectangle; if not, it returns ``None``.
    """

    if len(points) != 4:
        return None

    if (
        points[0].x() == points[1].x()
        and points[2].x() == points[3].x()
        and points[1].y() == points[2].y()
        and points[3].y() == points[0].y()
    ):
        return (points[0], points[2])

    elif (
        points[0].y() == points[1].y()
        and points[2].y() == points[3].y()
        and points[1].x() == points[2].x()
        and points[3].x() == points[0].x()
    ):
        return (points[0], points[2])

    else:
        return None
