"""Convert binary deforestation raster masks into GeoJSON polygons with hectare areas."""

import geopandas as gpd
import numpy as np
from rasterio.crs import CRS
from rasterio.features import shapes
from rasterio.transform import Affine
from rasterio.warp import transform_geom
from shapely.geometry import shape


def mask_to_geodataframe(
    cleared_mask: np.ndarray,
    transform: Affine,
    crs: CRS,
) -> gpd.GeoDataFrame:
    """Vectorize a binary deforestation mask into WGS84 polygons with `area_ha`.

    Uses `rasterio.warp.transform_geom` (GDAL/PROJ) so area calculation and
    WGS84 reprojection work reliably without requiring `pyproj` C-extensions.
    """
    mask_u8 = cleared_mask.astype(np.uint8)
    wgs84_geoms = []
    areas_ha = []

    for geom_dict, val in shapes(mask_u8, mask=mask_u8 == 1, transform=transform):
        if val != 1:
            continue

        if crs.is_geographic:
            eq_geom = transform_geom(crs, "EPSG:6933", geom_dict)
            area_ha = round(shape(eq_geom).area / 10_000.0, 3)
            wgs_geom = shape(geom_dict)
        else:
            area_ha = round(shape(geom_dict).area / 10_000.0, 3)
            wgs_dict = transform_geom(crs, "EPSG:4326", geom_dict)
            wgs_geom = shape(wgs_dict)

        areas_ha.append(area_ha)
        wgs84_geoms.append(wgs_geom)

    if not wgs84_geoms:
        return gpd.GeoDataFrame({"area_ha": [], "geometry": []})

    return gpd.GeoDataFrame({"area_ha": areas_ha, "geometry": wgs84_geoms})
