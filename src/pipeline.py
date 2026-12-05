"""End-to-end multi-date deforestation detection pipeline."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import geopandas as gpd
import numpy as np

from src.change.detector import ChangeResult, detect_deforestation
from src.change.vectorize import mask_to_geodataframe
from src.config import load_config
from src.data.preprocess import Sentinel2AOI, fetch_sentinel2_aoi
from src.data.stac_client import SceneInfo, search_sentinel2_scenes
from src.model.predict import load_trained_model, predict_forest_probability


@dataclass
class DateSnapshot:
    """Processed Sentinel-2 AOI and U-Net forest probability for a single date."""

    scene: SceneInfo
    aoi: Sentinel2AOI
    forest_prob: np.ndarray


@dataclass
class ChangeStep:
    """Deforestation comparison between a baseline date and a later date."""

    t1_date: str
    t2_date: str
    change: ChangeResult
    polygons_wgs84: gpd.GeoDataFrame


def run_multi_date_pipeline(
    cfg: Dict,
    start_date: str,
    end_date: str,
    max_scenes: int = 4,
    bbox_override: List[float] | None = None,
) -> tuple[List[DateSnapshot], List[ChangeStep]]:
    """Fetch Sentinel-2 scenes over a date range, run U-Net, and track changes over time."""
    aoi_bbox = bbox_override or cfg["aoi"]["bbox"]
    stac_cfg = cfg["stac"]
    prep_cfg = cfg["preprocessing"]
    model_cfg = cfg["model"]
    cd_cfg = cfg["change_detection"]

    scenes = search_sentinel2_scenes(
        bbox=aoi_bbox,
        start_date=start_date,
        end_date=end_date,
        max_cloud_cover=stac_cfg["max_cloud_cover"],
        limit=max_scenes,
        stac_url=stac_cfg["url"],
        collection=stac_cfg["collection"],
    )
    if len(scenes) < 2:
        raise ValueError(
            f"Need at least 2 cloud-free scenes to detect change, found {len(scenes)}."
        )

    ckpt_path = Path(model_cfg["checkpoint_path"])
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found at {ckpt_path}. Run `python -m src.model.train` first."
        )
    model = load_trained_model(ckpt_path, cfg)

    snapshots: List[DateSnapshot] = []
    for scene in scenes:
        aoi_data = fetch_sentinel2_aoi(
            scene.item,
            bbox=aoi_bbox,
            reflectance_scale=prep_cfg["reflectance_scale"],
            valid_scl_classes=prep_cfg["valid_scl_classes"],
            use_ndvi=prep_cfg["use_ndvi"],
        )
        prob = predict_forest_probability(
            model,
            aoi_data.features,
            patch_size=prep_cfg["patch_size"],
            stride=prep_cfg["patch_stride"],
        )
        snapshots.append(DateSnapshot(scene=scene, aoi=aoi_data, forest_prob=prob))

    baseline = snapshots[0]
    steps: List[ChangeStep] = []
    for later in snapshots[1:]:
        change = detect_deforestation(
            prob_t1=baseline.forest_prob,
            prob_t2=later.forest_prob,
            valid_t1=baseline.aoi.valid_mask,
            valid_t2=later.aoi.valid_mask,
            forest_threshold=cd_cfg["forest_threshold"],
            non_forest_threshold=cd_cfg["non_forest_threshold"],
            min_cleared_pixels=cd_cfg["min_cleared_pixels"],
        )
        gdf = mask_to_geodataframe(
            change.cleared_mask,
            transform=baseline.aoi.transform,
            crs=baseline.aoi.crs,
        )
        steps.append(
            ChangeStep(
                t1_date=baseline.scene.datetime_str[:10],
                t2_date=later.scene.datetime_str[:10],
                change=change,
                polygons_wgs84=gdf,
            )
        )

    return snapshots, steps


if __name__ == "__main__":
    config = load_config()
    snaps, change_steps = run_multi_date_pipeline(
        config, start_date="2023-01-01", end_date="2024-03-31", max_scenes=3
    )
    for step in change_steps:
        print(
            f"{step.t1_date} -> {step.t2_date}: "
            f"cleared={step.change.stats['cleared_ha']} ha "
            f"({len(step.polygons_wgs84)} polygons)"
        )
