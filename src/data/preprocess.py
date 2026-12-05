"""Sentinel-2 COG reading, cloud masking (SCL), NDVI computation, and WorldCover alignment."""

from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np
import pystac
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import from_bounds


@dataclass
class Sentinel2AOI:
    """Aligned multi-band Sentinel-2 array and metadata for an AOI."""

    features: np.ndarray  # (C, H, W) float32 in [0, 1]
    rgb: np.ndarray  # (H, W, 3) uint8 for visualization
    ndvi: np.ndarray  # (H, W) float32 in [-1, 1]
    valid_mask: np.ndarray  # (H, W) bool, True = cloud-free valid pixel
    transform: Affine
    crs: CRS
    bbox: Tuple[float, float, float, float]


def _read_band_window(
    href: str,
    bbox_wgs84: Sequence[float],
    target_shape: Tuple[int, int] | None = None,
    resampling: Resampling = Resampling.bilinear,
) -> Tuple[np.ndarray, Affine, CRS]:
    """Stream only the AOI bounding box from a Cloud-Optimized GeoTIFF (COG)."""
    with rasterio.open(href) as src:
        left, bottom, right, top = transform_bounds(
            "EPSG:4326", src.crs, *bbox_wgs84
        )
        window = from_bounds(left, bottom, right, top, transform=src.transform)
        window = window.round_offsets().round_lengths()

        if target_shape is not None:
            data = src.read(
                1,
                window=window,
                out_shape=target_shape,
                resampling=resampling,
                boundless=True,
                fill_value=0,
            )
        else:
            data = src.read(1, window=window, boundless=True, fill_value=0)

        win_transform = src.window_transform(window)
        return data, win_transform, src.crs


def compute_ndvi(red: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """Compute Normalized Difference Vegetation Index: (NIR - Red) / (NIR + Red).

    Healthy forest canopy absorbs Red light for photosynthesis and strongly
    reflects Near-Infrared (NIR), yielding NDVI values typically > 0.5.
    """
    denom = nir + red + 1e-6
    ndvi = (nir - red) / denom
    return np.clip(ndvi, -1.0, 1.0).astype(np.float32)


def make_rgb_preview(
    red: np.ndarray, green: np.ndarray, blue: np.ndarray, gain: float = 3.0
) -> np.ndarray:
    """Convert surface reflectance [0, 1] RGB bands to uint8 [0, 255] for display."""
    rgb = np.stack([red, green, blue], axis=-1)
    rgb = np.clip(rgb * gain, 0.0, 1.0)
    return (rgb * 255).astype(np.uint8)


def fetch_sentinel2_aoi(
    item: pystac.Item,
    bbox: Sequence[float],
    reflectance_scale: float = 10000.0,
    valid_scl_classes: Sequence[int] = (4, 5, 6, 7),
    use_ndvi: bool = True,
) -> Sentinel2AOI:
    """Fetch 10m Sentinel-2 bands (R, G, B, NIR), NDVI, and SCL cloud mask for an AOI.

    Args:
        item: Signed Sentinel-2 L2A STAC item.
        bbox: [min_lon, min_lat, max_lon, max_lat] in WGS84.
        reflectance_scale: Scale factor converting integer DN to [0, 1] reflectance.
        valid_scl_classes: SCL classes treated as cloud-free (4=Veg, 5=Bare, 6=Water, 7=Unclassified).
        use_ndvi: Whether to append rescaled NDVI as the 5th feature channel.

    Returns:
        Sentinel2AOI dataclass with aligned arrays and geospatial metadata.
    """
    # Read Red (B04) first to establish the exact 10m reference grid
    b04_raw, ref_transform, ref_crs = _read_band_window(
        item.assets["B04"].href, bbox
    )
    h, w = b04_raw.shape
    target_shape = (h, w)

    b03_raw, _, _ = _read_band_window(
        item.assets["B03"].href, bbox, target_shape=target_shape
    )
    b02_raw, _, _ = _read_band_window(
        item.assets["B02"].href, bbox, target_shape=target_shape
    )
    b08_raw, _, _ = _read_band_window(
        item.assets["B08"].href, bbox, target_shape=target_shape
    )
    scl_raw, _, _ = _read_band_window(
        item.assets["SCL"].href,
        bbox,
        target_shape=target_shape,
        resampling=Resampling.nearest,
    )

    red = np.clip(b04_raw.astype(np.float32) / reflectance_scale, 0.0, 1.0)
    green = np.clip(b03_raw.astype(np.float32) / reflectance_scale, 0.0, 1.0)
    blue = np.clip(b02_raw.astype(np.float32) / reflectance_scale, 0.0, 1.0)
    nir = np.clip(b08_raw.astype(np.float32) / reflectance_scale, 0.0, 1.0)

    ndvi = compute_ndvi(red, nir)
    rgb = make_rgb_preview(red, green, blue)

    # Valid mask: pixel is both non-zero (inside swath) and in a clear SCL class
    in_swath = (b04_raw > 0) | (b08_raw > 0)
    valid_mask = in_swath & np.isin(scl_raw, list(valid_scl_classes))

    channels = [red, green, blue, nir]
    if use_ndvi:
        # Rescale NDVI from [-1, 1] to [0, 1] so all channels share the same range
        channels.append((ndvi + 1.0) * 0.5)

    features = np.stack(channels, axis=0).astype(np.float32)
    return Sentinel2AOI(
        features=features,
        rgb=rgb,
        ndvi=ndvi,
        valid_mask=valid_mask,
        transform=ref_transform,
        crs=ref_crs,
        bbox=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
    )


def fetch_worldcover_tree_mask(
    worldcover_item: pystac.Item,
    bbox: Sequence[float],
    dst_crs: CRS,
    dst_transform: Affine,
    dst_shape: Tuple[int, int],
) -> np.ndarray:
    """Fetch ESA WorldCover 10m map and align it to the Sentinel-2 AOI grid.

    Returns:
        Binary float32 mask of shape dst_shape where 1.0 = Tree cover (class 10).
    """
    wc_raw, wc_transform, wc_crs = _read_band_window(
        worldcover_item.assets["map"].href,
        bbox,
        resampling=Resampling.nearest,
    )
    aligned = np.zeros(dst_shape, dtype=wc_raw.dtype)
    reproject(
        source=wc_raw,
        destination=aligned,
        src_transform=wc_transform,
        src_crs=wc_crs,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        resampling=Resampling.nearest,
    )
    return (aligned == 10).astype(np.float32)
