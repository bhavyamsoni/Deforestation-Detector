"""STAC API client for querying free Sentinel-2 L2A and ESA WorldCover imagery."""

from dataclasses import dataclass
from typing import List, Optional, Sequence

import planetary_computer
import pystac
import pystac_client

DEFAULT_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"


@dataclass
class SceneInfo:
    """Lightweight metadata wrapper around a Sentinel-2 STAC Item."""

    scene_id: str
    datetime_str: str
    cloud_cover: float
    item: pystac.Item


def _open_catalog(stac_url: str = DEFAULT_STAC_URL) -> pystac_client.Client:
    """Open the Planetary Computer STAC catalog with automatic SAS token signing."""
    return pystac_client.Client.open(
        stac_url,
        modifier=planetary_computer.sign_inplace,
    )


def select_evenly_spaced_scenes(
    scenes: List[SceneInfo],
    limit: int,
) -> List[SceneInfo]:
    """Pick up to `limit` scenes spread across the timeline, preferring lowest cloud cover per bin.

    Why? STAC APIs typically return newest scenes first, so `max_items=3` over a
    2-year range often returns 3 scenes from the same month. Bucketing across time
    and choosing the clearest scene per bucket ensures true multi-date tracking.
    """
    if len(scenes) <= limit or limit <= 0:
        return scenes[:max(0, limit)]

    sorted_scenes = sorted(scenes, key=lambda s: s.datetime_str)
    selected: List[SceneInfo] = []
    n = len(sorted_scenes)
    for i in range(limit):
        start_idx = (i * n) // limit
        end_idx = ((i + 1) * n) // limit
        bucket = sorted_scenes[start_idx:end_idx]
        best = min(bucket, key=lambda s: s.cloud_cover)
        selected.append(best)
    return selected


def search_sentinel2_scenes(
    bbox: Sequence[float],
    start_date: str,
    end_date: str,
    max_cloud_cover: float = 20.0,
    limit: int = 12,
    stac_url: str = DEFAULT_STAC_URL,
    collection: str = "sentinel-2-l2a",
    evenly_spaced: bool = True,
) -> List[SceneInfo]:
    """Search Sentinel-2 L2A scenes intersecting an AOI bounding box.

    Args:
        bbox: [min_lon, min_lat, max_lon, max_lat] in WGS84 (EPSG:4326).
        start_date: ISO date string, e.g. "2023-01-01".
        end_date: ISO date string, e.g. "2023-03-31".
        max_cloud_cover: Maximum scene-level cloud cover percentage (0-100).
        limit: Maximum number of scenes to return.
        stac_url: STAC API endpoint URL.
        collection: STAC collection ID.
        evenly_spaced: If True, sample across the full date range picking the
            lowest-cloud scene per time bucket.

    Returns:
        List of SceneInfo sorted chronologically (oldest first).
    """
    catalog = _open_catalog(stac_url)
    fetch_limit = max(limit, 50) if evenly_spaced else limit
    search = catalog.search(
        collections=[collection],
        bbox=list(bbox),
        datetime=f"{start_date}/{end_date}",
        query={"eo:cloud_cover": {"lt": max_cloud_cover}},
        max_items=fetch_limit,
    )
    items = list(search.items())
    scenes = [
        SceneInfo(
            scene_id=item.id,
            datetime_str=item.datetime.isoformat() if item.datetime else "",
            cloud_cover=float(item.properties.get("eo:cloud_cover", 100.0)),
            item=item,
        )
        for item in items
    ]
    scenes.sort(key=lambda s: s.datetime_str)
    if evenly_spaced:
        return select_evenly_spaced_scenes(scenes, limit)
    return scenes


def search_worldcover(
    bbox: Sequence[float],
    year: int = 2021,
    stac_url: str = DEFAULT_STAC_URL,
    collection: str = "esa-worldcover",
) -> Optional[pystac.Item]:
    """Find the ESA WorldCover 10m land-cover item covering the AOI.

    ESA WorldCover class 10 = Tree cover, which provides free 10m ground-truth
    labels for training our U-Net without manual annotation.
    """
    catalog = _open_catalog(stac_url)
    search = catalog.search(
        collections=[collection],
        bbox=list(bbox),
        datetime=f"{year}-01-01/{year}-12-31",
        max_items=5,
    )
    items = list(search.items())
    return items[0] if items else None
