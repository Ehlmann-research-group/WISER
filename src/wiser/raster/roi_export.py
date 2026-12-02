import json
import logging
import math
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


def _require_georeferenced(dataset: "RasterDataSet") -> None:
    """Raises ``ValueError`` if ``dataset`` is not georeferenced (see ``is_dataset_georeferenced``)."""
    if not is_dataset_georeferenced(dataset):
        raise ValueError(
            f'Dataset "{dataset.get_name()}" is not georeferenced, so its ROIs cannot be '
            + "exported to or imported from GeoJSON, which records longitude and latitude."
        )


def has_wgs84_transformation(srs: osr.SpatialReference) -> bool:
    """
    True if GDAL can build a transformation from ``srs`` to WGS84, which is
    how an Earth CRS is told from one on another body, such as Mars.
    """
    try:
        with osr.ExceptionMgr(useExceptions=True):
            osr.CoordinateTransformation(srs, _wgs84())
    except RuntimeError:
        return False
    return True


def _export_crs(dataset: "RasterDataSet", non_earth_crs: bool) -> osr.SpatialReference:
    """
    The CRS an export of ROIs drawn on ``dataset`` is written in: WGS84 for an
    Earth CRS, or with ``non_earth_crs`` the geographic CRS that the dataset's
    CRS is based on.  Both use the traditional GIS axis order (longitude first).

    Raises ``ValueError`` if ``dataset`` is not georeferenced, or if
    ``non_earth_crs`` does not match whether its CRS transforms to WGS84.
    """
    _require_georeferenced(dataset)
    srs = dataset.get_spatial_ref()
    earth = has_wgs84_transformation(srs)
    if earth and non_earth_crs:
        raise ValueError(
            f'Dataset "{dataset.get_name()}" has an Earth CRS, so its ROIs are exported as '
            + "RFC 7946 WGS84 longitude and latitude, not with non_earth_crs."
        )
    if not earth and not non_earth_crs:
        raise ValueError(
            f'The CRS "{srs.GetName()}" of dataset "{dataset.get_name()}" is not an Earth CRS: '
            + "no transformation to WGS84 exists.  Pass non_earth_crs=True to export longitude "
            + "and latitude in its own geographic CRS."
        )
    if earth:
        return _wgs84()
    geog = srs.CloneGeogCS()
    geog.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    return geog


def _crs_member(srs: osr.SpatialReference) -> Dict[str, Any]:
    """
    The GeoJSON 2008 ``crs`` member naming ``srs``: an OGC URN for a CRS with
    an authority code, otherwise its WKT, both of which GDAL reads back.
    """
    authority, code = srs.GetAuthorityName(None), srs.GetAuthorityCode(None)
    name = f"urn:ogc:def:crs:{authority}::{code}" if authority else srs.ExportToWkt()
    return {"type": "name", "properties": {"name": name}}


def _raster_to_lon_lat(
    dataset: "RasterDataSet", crs: osr.SpatialReference
) -> Callable[[float, float], Tuple[float, float]]:
    """
    Returns a function mapping a raster point ``(x, y)`` of ``dataset``, where
    pixel ``(c, r)`` covers ``[c, c + 1) x [r, r + 1)``, to ``(longitude,
    latitude)`` in degrees in the geographic CRS ``crs``, through the
    dataset's geotransform and spatial reference.  The function raises
    ``RuntimeError`` if GDAL cannot transform a point.
    """
    geo_transform = dataset.get_geo_transform()
    with osr.ExceptionMgr(useExceptions=True):
        transform = osr.CoordinateTransformation(dataset.get_spatial_ref(), crs)

    def to_lon_lat(x: float, y: float) -> Tuple[float, float]:
        gx, gy = gdal.ApplyGeoTransform(geo_transform, x, y)
        with osr.ExceptionMgr(useExceptions=True):
            lon, lat, _ = transform.TransformPoint(gx, gy)
        return (lon, lat)

    return to_lon_lat


def _geo_to_raster(
    dataset: "RasterDataSet", srs: osr.SpatialReference
) -> Callable[[float, float], Tuple[float, float]]:
    """
    Returns a function mapping a coordinate ``(x, y)`` in ``srs``, x first,
    to the raster point of ``dataset`` it falls on.

    Raises ``ValueError`` if ``dataset`` is not georeferenced, if no
    transformation exists from ``srs`` to the dataset's CRS, or if the
    dataset's geotransform cannot be inverted.  The function raises
    ``RuntimeError`` if GDAL cannot transform a point.
    """
    _require_georeferenced(dataset)
    try:
        with osr.ExceptionMgr(useExceptions=True):
            transform = osr.CoordinateTransformation(srs, dataset.get_spatial_ref())
    except RuntimeError as e:
        raise ValueError(
            f'No transformation exists from the file\'s CRS "{srs.GetName()}" to the CRS '
            + f'"{dataset.get_spatial_ref().GetName()}" of dataset "{dataset.get_name()}".'
        ) from e
    inv_geo_transform = gdal.InvGeoTransform(dataset.get_geo_transform())
    if inv_geo_transform is None:
        raise ValueError(f'The geotransform of dataset "{dataset.get_name()}" is not invertible.')

    def to_raster(x: float, y: float) -> Tuple[float, float]:
        with osr.ExceptionMgr(useExceptions=True):
            gx, gy, _ = transform.TransformPoint(x, y)
        return tuple(gdal.ApplyGeoTransform(inv_geo_transform, gx, gy))

    return to_raster


def _polygon(corners: List[Tuple[float, float]], to_lon_lat) -> ogr.Geometry:
    """
    A polygon through the raster points ``corners``, in longitude and latitude.
    Its ring starts at the first corner and runs counter-clockwise in longitude
    and latitude (the RFC 7946 right-hand rule for an exterior ring): corners
    that run clockwise are written in reverse order after the first.
    """

    def closed_ring(points):
        ring = ogr.Geometry(ogr.wkbLinearRing)
        for lon, lat in points:
            ring.AddPoint_2D(lon, lat)
        ring.CloseRings()
        return ring

    lon_lat = [to_lon_lat(x, y) for x, y in corners]
    ring = closed_ring(lon_lat)
    if ring.IsClockwise():
        ring = closed_ring(lon_lat[:1] + lon_lat[:0:-1])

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
    roi_list: List[RegionOfInterest],
    dataset: "RasterDataSet",
    filename,
    pretty=False,
    non_earth_crs: bool = False,
):
    """
    Exports a list of Regions of Interest drawn on ``dataset`` into a GeoJSON
    FeatureCollection.  See :func:`roi_to_ogr_feature` for how each selection
    maps to a geometry.

    For a dataset with an Earth CRS the file is RFC 7946: WGS84 longitude and
    latitude, with no ``crs`` member.  Each ring starts at the selection's
    first corner or vertex and runs counter-clockwise in longitude and
    latitude, and an ROI of several selections is one geometry collection, so
    an import gives back the same selections.  A dataset whose CRS has no
    transformation to WGS84 (another body, such as Mars) is exported only with
    ``non_earth_crs=True``: longitude and latitude in the geographic CRS its
    CRS is based on, named by a GeoJSON 2008 ``crs`` member.

    Raises ``ValueError``, before the file is created, if ``dataset`` is not
    georeferenced or ``non_earth_crs`` does not match whether its CRS
    transforms to WGS84.
    """
    crs = _export_crs(dataset, non_earth_crs)
    to_lon_lat = _raster_to_lon_lat(dataset, crs)
    features = [roi_to_ogr_feature(roi, to_lon_lat) for roi in roi_list]

    # With no layer CRS, GDAL writes the coordinates as given and no ``crs`` member.
    driver = gdal.GetDriverByName("GeoJSON")
    output = driver.Create(filename, 0, 0)
    layer = output.CreateLayer("ROIs")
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

    if pretty or non_earth_crs:
        with open(filename) as f:
            data = json.load(f)

        if non_earth_crs:
            data = {"type": data["type"], "crs": _crs_member(crs), **data}

        with open(filename, "w") as f:
            json.dump(data, f, indent=2 if pretty else None)


def export_roi_to_geojson_file(
    roi: RegionOfInterest, dataset: "RasterDataSet", filename, pretty=False, non_earth_crs: bool = False
):
    """
    Exports a single Region of Interest drawn on ``dataset`` into a GeoJSON
    file, as :func:`export_roi_list_to_geojson_file` does.
    """
    export_roi_list_to_geojson_file([roi], dataset, filename, pretty, non_earth_crs)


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


def import_geojson_file_to_rois(filename, dataset: "RasterDataSet") -> List[RegionOfInterest]:
    """
    Reads the features of a GeoJSON file as Regions of Interest on
    ``dataset``, converting each coordinate from the file's CRS to the
    dataset's raster coordinates through its spatial reference and
    geotransform.  A file with no ``crs`` member is WGS84 longitude and
    latitude (RFC 7946); a GeoJSON 2008 ``crs`` member names the file's CRS.
    See :func:`ogr_feature_to_roi` for how each geometry becomes a selection.

    Raises ``ValueError`` if ``dataset`` is not georeferenced, if no
    transformation exists from the file's CRS to the dataset's, or if no
    coordinate in the file falls within the dataset's raster extent (as with a
    file from an older WISER, which wrote raster coordinates with no ``crs``
    member).  An ROI only partly on the dataset is imported.
    """
    logger.info(f"Opening dataset from file {filename}")
    source = gdal.OpenEx(
        filename,
        nOpenFlags=gdalconst.OF_READONLY | gdalconst.OF_VERBOSE_ERROR,
        allowed_drivers=["GeoJSON"],
    )
    # GeoJSON coordinates are longitude (or easting) first, whatever the CRS's axis order.
    srs = source.GetLayer(0).GetSpatialRef().Clone()
    srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    geo_to_raster = _geo_to_raster(dataset, srs)
    width, height = dataset.get_width(), dataset.get_height()
    on_dataset = []

    def to_raster(x: float, y: float) -> Tuple[float, float]:
        rx, ry = geo_to_raster(x, y)
        on_dataset.append(0 <= rx <= width and 0 <= ry <= height)
        return (rx, ry)

    rois = []
    while True:
        (feature, layer) = source.GetNextFeature()
        if feature is None:
            break

        logger.info(f"Feature:  {feature}\tLayer:  {layer}")

        roi = ogr_feature_to_roi(feature, to_raster)
        rois.append(roi)

    if not any(on_dataset):
        raise ValueError(
            f'None of the coordinates in "{filename}" fall within dataset "{dataset.get_name()}".  '
            + "A GeoJSON file written by an older WISER version holds raster coordinates "
            + "rather than longitude and latitude."
        )
    return rois


def _polygon_selection(geom: ogr.Geometry, to_raster):
    """
    The selection for an OGR polygon: a single pixel for the square of one
    pixel's corners, a rectangle for an axis-aligned rectangle, otherwise a
    polygon.  Vertices are rounded to the nearest raster corner.
    """
    if geom.GetGeometryCount() > 1:
        raise ValueError("WISER doesn't know how to handle polygons " + "with multiple sub-geometries.")

    ring = geom.GetGeometryRef(0)
    points = []
    for i in range(ring.GetPointCount()):
        x, y = to_raster(ring.GetX(i), ring.GetY(i))
        points.append(QPoint(round(x), round(y)))
    if len(points) > 1 and points[0] == points[-1]:
        points.pop()

    rect = get_rectangle_from_points(points)
    if rect is None:
        return PolygonSelection(points)
    sel = RectangleSelection(rect[0], rect[1])
    top_left, bottom_right = sel.get_top_left(), sel.get_bottom_right()
    if bottom_right - top_left == QPoint(1, 1):
        return SinglePixelSelection(top_left)
    return sel


def ogr_feature_to_roi(
    feature: ogr.Feature, to_raster: Callable[[float, float], Tuple[float, float]]
) -> RegionOfInterest:
    """
    Converts a GDAL/OGR Feature into a Region of Interest, mapping its
    coordinates to raster points with ``to_raster`` (see
    :func:`_geo_to_raster`).  A point or multipoint selects the pixels that
    contain its points.  A polygon becomes a selection as
    :func:`_polygon_selection` describes, and a multipolygon of single-pixel
    squares a multi-pixel selection; any other multipolygon gives one
    selection per polygon.  A single-pixel rectangle comes back as a
    single-pixel selection, since both select the same pixel.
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
            x, y = to_raster(geom.GetX(), geom.GetY())
            sel = SinglePixelSelection(QPoint(math.floor(x), math.floor(y)))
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

                x, y = to_raster(child_geom.GetX(), child_geom.GetY())
                points.append(QPoint(math.floor(x), math.floor(y)))

            sel = MultiPixelSelection(points)
            roi.add_selection(sel)

        elif geom_type == ogr.wkbPolygon:
            roi.add_selection(_polygon_selection(geom, to_raster))

        elif geom_type == ogr.wkbMultiPolygon:
            sels = [
                _polygon_selection(geom.GetGeometryRef(i), to_raster) for i in range(geom.GetGeometryCount())
            ]
            if all(isinstance(sel, SinglePixelSelection) for sel in sels):
                roi.add_selection(MultiPixelSelection([sel.get_pixel() for sel in sels]))
            else:
                for sel in sels:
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
