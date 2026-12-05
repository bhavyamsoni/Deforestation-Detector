"""Unit tests for preprocessing, U-Net inference, change detection, and vectorization."""

import numpy as np
import torch
from rasterio.crs import CRS
from rasterio.transform import from_bounds

from src.change.detector import detect_deforestation, filter_small_patches
from src.change.vectorize import mask_to_geodataframe
from src.data.dataset import extract_patches
from src.data.preprocess import compute_ndvi
from src.data.stac_client import SceneInfo, select_evenly_spaced_scenes
from src.model.predict import predict_forest_probability
from src.model.unet import build_unet
from src.monitor import append_alert_history, load_monitor_state, save_monitor_state


def test_compute_ndvi_range_and_behavior():
    red = np.array([[0.05, 0.30]], dtype=np.float32)
    nir = np.array([[0.45, 0.10]], dtype=np.float32)
    ndvi = compute_ndvi(red, nir)
    assert ndvi.shape == (1, 2)
    assert ndvi[0, 0] > 0.7  # Healthy vegetation
    assert ndvi[0, 1] < 0.0  # Non-vegetated / bare


def test_filter_small_patches_removes_noise():
    mask = np.zeros((20, 20), dtype=bool)
    mask[1:3, 1:3] = True  # 4 pixels (noise)
    mask[10:15, 10:15] = True  # 25 pixels (real clearing)
    filtered = filter_small_patches(mask, min_pixels=10)
    assert not np.any(filtered[1:3, 1:3])
    assert np.all(filtered[10:15, 10:15])


def test_detect_deforestation_respects_cloud_mask():
    h, w = 30, 30
    prob_t1 = np.full((h, w), 0.85, dtype=np.float32)
    prob_t2 = np.full((h, w), 0.85, dtype=np.float32)
    # Real clearing: 5x5 = 25 pixels
    prob_t2[5:10, 5:10] = 0.10
    # Cloud-covered false clearing: 5x5 = 25 pixels
    prob_t2[20:25, 20:25] = 0.10

    valid_t1 = np.ones((h, w), dtype=bool)
    valid_t2 = np.ones((h, w), dtype=bool)
    valid_t2[20:25, 20:25] = False  # Masked by SCL cloud

    res = detect_deforestation(
        prob_t1, prob_t2, valid_t1, valid_t2, min_cleared_pixels=10
    )
    assert np.all(res.cleared_mask[5:10, 5:10])
    assert not np.any(res.cleared_mask[20:25, 20:25])
    assert res.stats["cleared_ha"] == 0.25  # 25 pixels * 0.01 ha


def test_mask_to_geodataframe_computes_hectares():
    mask = np.zeros((20, 20), dtype=bool)
    mask[2:12, 2:12] = True  # 10x10 pixels at 10m = 100m x 100m = 1.0 ha
    transform = from_bounds(500000, 1300000, 500200, 1300200, 20, 20)
    crs = CRS.from_epsg(32643)  # UTM Zone 43N (Western Ghats)
    gdf = mask_to_geodataframe(mask, transform, crs)
    assert len(gdf) == 1
    assert np.isclose(gdf["area_ha"].iloc[0], 1.0, atol=1e-3)
    minx, miny, maxx, maxy = gdf.geometry.iloc[0].bounds
    assert 74.0 < minx < maxx < 76.0
    assert 11.0 < miny < maxy < 12.0


def test_unet_forward_and_sliding_window():
    model = build_unet(
        encoder_name="mobilenet_v2", encoder_weights=None, in_channels=5, classes=1
    )
    model.eval()
    features = np.random.rand(5, 300, 300).astype(np.float32)
    prob = predict_forest_probability(model, features, patch_size=256, stride=192)
    assert prob.shape == (300, 300)
    assert prob.min() >= 0.0 and prob.max() <= 1.0

    patches = extract_patches(
        features,
        np.ones((300, 300), dtype=np.float32),
        np.ones((300, 300), dtype=bool),
        patch_size=256,
        stride=192,
    )
    assert len(patches) == 4


def test_select_evenly_spaced_scenes_picks_clearest_per_bucket():
    scenes = [
        SceneInfo("s1", "2023-01-10T00:00:00Z", 18.0, None),
        SceneInfo("s2", "2023-02-15T00:00:00Z", 2.0, None),
        SceneInfo("s3", "2023-08-10T00:00:00Z", 15.0, None),
        SceneInfo("s4", "2023-09-12T00:00:00Z", 4.0, None),
        SceneInfo("s5", "2024-02-01T00:00:00Z", 12.0, None),
        SceneInfo("s6", "2024-03-01T00:00:00Z", 1.0, None),
    ]
    picked = select_evenly_spaced_scenes(scenes, limit=3)
    assert [s.scene_id for s in picked] == ["s2", "s4", "s6"]


def test_monitor_state_and_alert_history(tmp_path):
    state_file = tmp_path / "monitor_state.json"
    assert load_monitor_state(state_file) == {"processed_scenes": []}
    save_monitor_state(state_file, {"processed_scenes": ["scene_a"]})
    assert load_monitor_state(state_file) == {"processed_scenes": ["scene_a"]}

    csv_file = tmp_path / "alert_history.csv"
    append_alert_history(
        csv_file,
        t1_date="2023-02-01",
        t2_date="2024-02-15",
        scene_id="scene_a",
        cleared_ha=12.5,
        loss_pct=0.45,
        polygon_count=4,
        geojson_path="outputs/test.geojson",
    )
    lines = csv_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert "scene_a,12.50,0.45,4" in lines[1]


def test_web_app_serves_saas_ui_and_static_assets():
    import threading
    import urllib.request
    from app.web_app import DeforestationHandler, ReusableThreadingServer

    srv = ReusableThreadingServer(("127.0.0.1", 0), DeforestationHandler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        for path in ("/health", "/", "/static/styles.css", "/static/motion.js"):
            resp = urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5)
            assert resp.status == 200
            body = resp.read()
            assert len(body) > 0
    finally:
        srv.shutdown()
        srv.server_close()
