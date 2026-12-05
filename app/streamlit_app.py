"""Interactive Streamlit + Folium map for Sentinel-2 deforestation detection."""

import sys
from pathlib import Path

# Ensure project root is on sys.path when launched via `streamlit run app/streamlit_app.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import folium
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from src.config import load_config
from src.pipeline import run_multi_date_pipeline

AOI_PRESETS = {
    "Western Ghats - Kodagu (Default)": [75.65, 12.15, 75.80, 12.30],
    "Western Ghats - Wayanad": [76.00, 11.60, 76.15, 11.75],
    "Western Ghats - Chikmagalur": [75.60, 13.25, 75.75, 13.40],
}


def _forest_mask_rgba(prob: np.ndarray, valid: np.ndarray, threshold: float) -> np.ndarray:
    """Create a semi-transparent green RGBA overlay for predicted forest cover."""
    h, w = prob.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    is_forest = valid & (prob >= threshold)
    rgba[is_forest] = [34, 139, 34, 140]  # Forest green with alpha
    return rgba


def main() -> None:
    st.set_page_config(
        page_title="Deforestation Detector (Sentinel-2 + U-Net)",
        layout="wide",
    )
    st.title("Deforestation Detector — Sentinel-2 + U-Net")
    st.caption(
        "Free Sentinel-2 L2A imagery, MobileNetV2 U-Net forest segmentation, "
        "cloud-masked change detection, and interactive deforestation alerts."
    )

    cfg = load_config()

    with st.sidebar:
        st.header("1. Area of Interest (AOI)")
        preset = st.selectbox("Preset Region", list(AOI_PRESETS.keys()) + ["Custom"])
        if preset == "Custom":
            default_bbox = cfg["aoi"]["bbox"]
            min_lon = st.number_input("Min Lon", value=float(default_bbox[0]), format="%.4f")
            min_lat = st.number_input("Min Lat", value=float(default_bbox[1]), format="%.4f")
            max_lon = st.number_input("Max Lon", value=float(default_bbox[2]), format="%.4f")
            max_lat = st.number_input("Max Lat", value=float(default_bbox[3]), format="%.4f")
            bbox = [min_lon, min_lat, max_lon, max_lat]
        else:
            bbox = AOI_PRESETS[preset]
            st.code(f"bbox = {bbox}")

        st.header("2. Date Range & Scenes")
        start_date = st.text_input("Start Date (YYYY-MM-DD)", value="2023-01-01")
        end_date = st.text_input("End Date (YYYY-MM-DD)", value="2024-04-30")
        max_scenes = st.slider("Max Cloud-Free Scenes", min_value=2, max_value=6, value=3)

        st.header("3. Change Detection")
        forest_thr = st.slider(
            "Forest Threshold (T1)",
            0.30,
            0.85,
            float(cfg["change_detection"]["forest_threshold"]),
            0.05,
        )
        non_forest_thr = st.slider(
            "Non-Forest Threshold (T2)",
            0.15,
            0.60,
            float(cfg["change_detection"]["non_forest_threshold"]),
            0.05,
        )
        min_px = st.slider(
            "Min Cleared Patch (pixels, 1 px = 0.01 ha)",
            1,
            50,
            int(cfg["change_detection"]["min_cleared_pixels"]),
        )

        run_btn = st.button("Run Deforestation Analysis", type="primary", use_container_width=True)

    cfg["change_detection"]["forest_threshold"] = forest_thr
    cfg["change_detection"]["non_forest_threshold"] = non_forest_thr
    cfg["change_detection"]["min_cleared_pixels"] = min_px

    if run_btn:
        with st.spinner("Querying Sentinel-2 STAC, running U-Net & detecting changes on CPU..."):
            try:
                snapshots, steps = run_multi_date_pipeline(
                    cfg,
                    start_date=start_date,
                    end_date=end_date,
                    max_scenes=max_scenes,
                    bbox_override=bbox,
                )
                st.session_state["snapshots"] = snapshots
                st.session_state["steps"] = steps
                st.session_state["bbox"] = bbox
            except Exception as exc:
                st.error(f"Pipeline error: {exc}")
                return

    if "steps" not in st.session_state:
        st.info(
            "Configure your AOI and date range in the sidebar, then click "
            "**Run Deforestation Analysis**."
        )
        return

    snapshots = st.session_state["snapshots"]
    steps = st.session_state["steps"]
    active_bbox = st.session_state["bbox"]

    step_labels = [f"{s.t1_date} → {s.t2_date}" for s in steps]
    selected_idx = st.selectbox(
        "Select Comparison Pair",
        range(len(steps)),
        format_func=lambda i: step_labels[i],
        index=len(steps) - 1,
    )
    step = steps[selected_idx]
    baseline_snap = snapshots[0]
    later_snap = snapshots[selected_idx + 1]
    stats = step.change.stats

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric(f"Forest ({step.t1_date})", f"{stats['forest_t1_ha']:,.1f} ha")
    col2.metric(f"Forest ({step.t2_date})", f"{stats['forest_t2_ha']:,.1f} ha")
    col3.metric("Newly Cleared", f"{stats['cleared_ha']:,.2f} ha")
    col4.metric("Forest Loss", f"{stats['loss_pct']:.2f}%")
    col5.metric("Alert Polygons", f"{len(step.polygons_wgs84)}")

    center_lat = (active_bbox[1] + active_bbox[3]) / 2.0
    center_lon = (active_bbox[0] + active_bbox[2]) / 2.0
    bounds = [[active_bbox[1], active_bbox[0]], [active_bbox[3], active_bbox[2]]]

    m = folium.Map(location=[center_lat, center_lon], zoom_start=12, tiles="OpenStreetMap")
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery",
        name="Esri Satellite Basemap",
    ).add_to(m)

    folium.raster_layers.ImageOverlay(
        image=baseline_snap.aoi.rgb,
        bounds=bounds,
        name=f"Sentinel-2 RGB ({step.t1_date})",
        opacity=0.85,
        show=False,
    ).add_to(m)

    folium.raster_layers.ImageOverlay(
        image=later_snap.aoi.rgb,
        bounds=bounds,
        name=f"Sentinel-2 RGB ({step.t2_date})",
        opacity=0.85,
        show=True,
    ).add_to(m)

    forest_rgba = _forest_mask_rgba(
        later_snap.forest_prob, later_snap.aoi.valid_mask, forest_thr
    )
    folium.raster_layers.ImageOverlay(
        image=forest_rgba,
        bounds=bounds,
        name=f"U-Net Forest Cover ({step.t2_date})",
        opacity=0.75,
        show=False,
    ).add_to(m)

    if len(step.polygons_wgs84) > 0:
        folium.GeoJson(
            step.polygons_wgs84.to_json(),
            name="Newly Cleared Areas (Alerts)",
            style_function=lambda _: {
                "fillColor": "#ff2a2a",
                "color": "#ff0000",
                "weight": 2,
                "fillOpacity": 0.55,
            },
            tooltip=folium.GeoJsonTooltip(fields=["area_ha"], aliases=["Cleared (ha):"]),
        ).add_to(m)

    folium.LayerControl().add_to(m)
    st_folium(m, width=None, height=560, returned_objects=[])

    if len(steps) > 1:
        st.subheader("Cumulative Cleared Area Over Time")
        timeline_df = pd.DataFrame(
            {
                "Date": [s.t2_date for s in steps],
                "Cleared Area (ha)": [s.change.stats["cleared_ha"] for s in steps],
            }
        ).set_index("Date")
        st.bar_chart(timeline_df)

    if len(step.polygons_wgs84) > 0:
        st.download_button(
            label="Download Cleared Polygons (GeoJSON)",
            data=step.polygons_wgs84.to_json(),
            file_name=f"deforestation_{step.t1_date}_to_{step.t2_date}.geojson",
            mime="application/geo+json",
        )


if __name__ == "__main__":
    main()
