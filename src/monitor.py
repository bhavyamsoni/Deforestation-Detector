"""Phase 7: Automated recurring Sentinel-2 deforestation monitor and alert logger."""

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

from src.change.detector import detect_deforestation
from src.change.vectorize import mask_to_geodataframe
from src.config import load_config
from src.data.preprocess import fetch_sentinel2_aoi
from src.data.stac_client import search_sentinel2_scenes
from src.model.predict import load_trained_model, predict_forest_probability

DEFAULT_OUTPUT_DIR = Path("outputs")


def load_monitor_state(state_path: Path) -> Dict:
    """Load persisted monitor state (baseline & processed scene IDs)."""
    if not state_path.exists():
        return {"processed_scenes": []}
    return json.loads(state_path.read_text(encoding="utf-8"))


def save_monitor_state(state_path: Path, state: Dict) -> None:
    """Persist monitor state to disk."""
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def append_alert_history(
    csv_path: Path,
    t1_date: str,
    t2_date: str,
    scene_id: str,
    cleared_ha: float,
    loss_pct: float,
    polygon_count: int,
    geojson_path: str,
) -> None:
    """Append a monitoring check record to `alert_history.csv`."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(
                [
                    "checked_at_utc",
                    "t1_date",
                    "t2_date",
                    "scene_id",
                    "cleared_ha",
                    "loss_pct",
                    "polygon_count",
                    "geojson_path",
                ]
            )
        writer.writerow(
            [
                datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                t1_date,
                t2_date,
                scene_id,
                f"{cleared_ha:.2f}",
                f"{loss_pct:.2f}",
                polygon_count,
                geojson_path,
            ]
        )


def run_monitor_check(
    cfg: Dict,
    baseline_start: str = "2023-01-01",
    baseline_end: str = "2023-04-30",
    check_start: str = "2024-01-01",
    check_end: str = "2025-12-31",
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> List[Dict]:
    """Check for new cloud-free Sentinel-2 scenes and log deforestation alerts.

    Skips scenes already recorded in `outputs/monitor_state.json` so this
    function is idempotent and safe to run on a recurring schedule.
    """
    aoi_bbox = cfg["aoi"]["bbox"]
    stac_cfg = cfg["stac"]
    prep_cfg = cfg["preprocessing"]
    model_cfg = cfg["model"]
    cd_cfg = cfg["change_detection"]

    state_path = output_dir / "monitor_state.json"
    csv_path = output_dir / "alert_history.csv"
    state = load_monitor_state(state_path)
    processed = set(state.get("processed_scenes", []))

    baseline_scenes = search_sentinel2_scenes(
        bbox=aoi_bbox,
        start_date=baseline_start,
        end_date=baseline_end,
        max_cloud_cover=stac_cfg["max_cloud_cover"],
        limit=1,
        stac_url=stac_cfg["url"],
        collection=stac_cfg["collection"],
    )
    if not baseline_scenes:
        raise ValueError("No cloud-free baseline scene found.")
    baseline_scene = baseline_scenes[0]

    new_scenes = search_sentinel2_scenes(
        bbox=aoi_bbox,
        start_date=check_start,
        end_date=check_end,
        max_cloud_cover=stac_cfg["max_cloud_cover"],
        limit=4,
        stac_url=stac_cfg["url"],
        collection=stac_cfg["collection"],
    )
    pending = [s for s in new_scenes if s.scene_id not in processed]
    if not pending:
        print("Monitor: no new unprocessed Sentinel-2 scenes found.")
        return []

    ckpt_path = Path(model_cfg["checkpoint_path"])
    model = load_trained_model(ckpt_path, cfg)

    base_aoi = fetch_sentinel2_aoi(
        baseline_scene.item,
        bbox=aoi_bbox,
        reflectance_scale=prep_cfg["reflectance_scale"],
        valid_scl_classes=prep_cfg["valid_scl_classes"],
        use_ndvi=prep_cfg["use_ndvi"],
    )
    base_prob = predict_forest_probability(
        model,
        base_aoi.features,
        patch_size=prep_cfg["patch_size"],
        stride=prep_cfg["patch_stride"],
    )
    t1_date = baseline_scene.datetime_str[:10]

    results = []
    for scene in pending:
        later_aoi = fetch_sentinel2_aoi(
            scene.item,
            bbox=aoi_bbox,
            reflectance_scale=prep_cfg["reflectance_scale"],
            valid_scl_classes=prep_cfg["valid_scl_classes"],
            use_ndvi=prep_cfg["use_ndvi"],
        )
        later_prob = predict_forest_probability(
            model,
            later_aoi.features,
            patch_size=prep_cfg["patch_size"],
            stride=prep_cfg["patch_stride"],
        )
        change = detect_deforestation(
            prob_t1=base_prob,
            prob_t2=later_prob,
            valid_t1=base_aoi.valid_mask,
            valid_t2=later_aoi.valid_mask,
            forest_threshold=cd_cfg["forest_threshold"],
            non_forest_threshold=cd_cfg["non_forest_threshold"],
            min_cleared_pixels=cd_cfg["min_cleared_pixels"],
        )
        gdf = mask_to_geodataframe(
            change.cleared_mask, transform=base_aoi.transform, crs=base_aoi.crs
        )

        t2_date = scene.datetime_str[:10]
        geojson_file = output_dir / f"deforestation_{t1_date}_to_{t2_date}.geojson"
        output_dir.mkdir(parents=True, exist_ok=True)
        geojson_file.write_text(gdf.to_json(), encoding="utf-8")

        append_alert_history(
            csv_path=csv_path,
            t1_date=t1_date,
            t2_date=t2_date,
            scene_id=scene.scene_id,
            cleared_ha=change.stats["cleared_ha"],
            loss_pct=change.stats["loss_pct"],
            polygon_count=len(gdf),
            geojson_path=str(geojson_file),
        )
        processed.add(scene.scene_id)
        results.append(
            {
                "t1_date": t1_date,
                "t2_date": t2_date,
                "scene_id": scene.scene_id,
                "cleared_ha": change.stats["cleared_ha"],
                "polygons": len(gdf),
            }
        )

    state["processed_scenes"] = sorted(processed)
    save_monitor_state(state_path, state)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run automated Sentinel-2 monitor check.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--baseline-start", type=str, default="2023-01-01")
    parser.add_argument("--baseline-end", type=str, default="2023-04-30")
    parser.add_argument("--check-start", type=str, default="2024-01-01")
    parser.add_argument("--check-end", type=str, default="2025-12-31")
    args = parser.parse_args()

    cfg = load_config(args.config)
    checked = run_monitor_check(
        cfg,
        baseline_start=args.baseline_start,
        baseline_end=args.baseline_end,
        check_start=args.check_start,
        check_end=args.check_end,
    )
    for r in checked:
        print(
            f"[ALERT LOGGED] {r['t1_date']} -> {r['t2_date']}: "
            f"{r['cleared_ha']} ha ({r['polygons']} polygons)"
        )
