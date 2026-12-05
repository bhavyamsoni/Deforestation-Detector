"""Minimal dark-mode web UI (ThreadingHTTPServer + Folium) for deforestation detection."""

import csv
import html
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict
from urllib.parse import parse_qs, urlparse

ROOT_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import folium
import numpy as np

from src.config import load_config
from src.monitor import run_monitor_check
from src.pipeline import run_multi_date_pipeline

AOI_PRESETS = {
    "kodagu": ("Western Ghats — Kodagu", [75.65, 12.15, 75.80, 12.30]),
    "wayanad": ("Western Ghats — Wayanad", [76.00, 11.60, 76.15, 11.75]),
    "chikmagalur": ("Western Ghats — Chikmagalur", [75.60, 13.25, 75.75, 13.40]),
}

STATE: Dict[str, Any] = {}


def _forest_mask_rgba(prob: np.ndarray, valid: np.ndarray, threshold: float) -> np.ndarray:
    h, w = prob.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[valid & (prob >= threshold)] = [52, 211, 153, 145]
    return rgba


def _build_map_html(step_idx: int) -> str:
    snapshots = STATE["snapshots"]
    steps = STATE["steps"]
    bbox = STATE["bbox"]
    forest_thr = STATE["forest_thr"]

    step = steps[step_idx]
    baseline = snapshots[0]
    later = snapshots[step_idx + 1]

    center_lat = (bbox[1] + bbox[3]) / 2.0
    center_lon = (bbox[0] + bbox[2]) / 2.0
    bounds = [[bbox[1], bbox[0]], [bbox[3], bbox[2]]]

    m = folium.Map(location=[center_lat, center_lon], zoom_start=12, tiles="CartoDB dark_matter")
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery",
        name="Satellite",
    ).add_to(m)
    folium.TileLayer("OpenStreetMap", name="Streets").add_to(m)

    folium.raster_layers.ImageOverlay(
        image=baseline.aoi.rgb,
        bounds=bounds,
        name=f"RGB ({step.t1_date})",
        opacity=0.88,
        show=False,
    ).add_to(m)

    folium.raster_layers.ImageOverlay(
        image=later.aoi.rgb,
        bounds=bounds,
        name=f"RGB ({step.t2_date})",
        opacity=0.88,
        show=True,
    ).add_to(m)

    folium.raster_layers.ImageOverlay(
        image=_forest_mask_rgba(later.forest_prob, later.aoi.valid_mask, forest_thr),
        bounds=bounds,
        name=f"Forest Cover ({step.t2_date})",
        opacity=0.75,
        show=False,
    ).add_to(m)

    if len(step.polygons_wgs84) > 0:
        folium.GeoJson(
            step.polygons_wgs84.to_json(),
            name="Cleared Areas",
            style_function=lambda _: {
                "fillColor": "#f87171",
                "color": "#ef4444",
                "weight": 2,
                "fillOpacity": 0.55,
            },
            tooltip=folium.GeoJsonTooltip(fields=["area_ha"], aliases=["Cleared (ha):"]),
        ).add_to(m)

    folium.LayerControl().add_to(m)
    return m._repr_html_()


def _build_timeline_html(steps) -> str:
    if len(steps) < 2:
        return ""
    max_ha = max((s.change.stats["cleared_ha"] for s in steps), default=1.0)
    max_ha = max(max_ha, 1.0)
    bars = []
    for s in steps:
        ha = s.change.stats["cleared_ha"]
        pct = min(100.0, (ha / max_ha) * 100.0)
        bars.append(
            f'<div class="bar-row">'
            f'<span class="bar-label">{html.escape(s.t1_date)} &rarr; {html.escape(s.t2_date)}</span>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%"></div></div>'
            f'<span class="bar-val">{ha:,.2f} ha</span>'
            f"</div>"
        )
    return '<div class="panel fade-in"><h3 class="section-title">Cleared Area Over Time</h3>' + "".join(bars) + "</div>"


def _build_history_html() -> str:
    csv_path = ROOT_DIR / "outputs" / "alert_history.csv"
    if not csv_path.exists():
        return ""
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return ""
    trs = "\n".join(
        f"<tr><td>{html.escape(r['t1_date'])} &rarr; {html.escape(r['t2_date'])}</td>"
        f"<td>{html.escape(r['cleared_ha'])} ha</td>"
        f"<td>{html.escape(r['loss_pct'])}%</td>"
        f"<td>{html.escape(r['polygon_count'])}</td>"
        f"<td class='mono'>{html.escape(r['scene_id'])}</td></tr>"
        for r in reversed(rows[-10:])
    )
    return (
        '<div class="panel fade-in"><h3 class="section-title">Monitor Log</h3>'
        '<table class="table">'
        "<thead><tr><th>Period</th><th>Cleared</th><th>Loss</th><th>Polygons</th><th>Scene</th></tr></thead>"
        f"<tbody>{trs}</tbody></table></div>"
    )


def _render_page(
    preset: str = "kodagu",
    custom_bbox: str = "75.65, 12.15, 75.80, 12.30",
    start_date: str = "2023-01-01",
    end_date: str = "2024-04-30",
    max_scenes: int = 3,
    forest_thr: float = 0.55,
    non_forest_thr: float = 0.40,
    min_px: int = 10,
    step_idx: int = -1,
    error_msg: str = "",
    status_msg: str = "",
) -> str:
    options_html = "\n".join(
        f'<option value="{k}" {"selected" if k == preset else ""}>{label}</option>'
        for k, (label, _) in AOI_PRESETS.items()
    ) + f'\n<option value="custom" {"selected" if preset == "custom" else ""}>Custom</option>'

    banner = ""
    if error_msg:
        banner = f'<div class="msg error">{html.escape(error_msg)}</div>'
    elif status_msg:
        banner = f'<div class="msg ok">{html.escape(status_msg)}</div>'

    history_html = _build_history_html()

    if "steps" in STATE and STATE["steps"]:
        steps = STATE["steps"]
        idx = len(steps) - 1 if step_idx < 0 or step_idx >= len(steps) else step_idx
        step = steps[idx]
        stats = step.change.stats
        map_html = _build_map_html(idx)
        timeline_html = _build_timeline_html(steps)

        step_opts = "\n".join(
            f'<option value="{i}" {"selected" if i == idx else ""}>{s.t1_date} &rarr; {s.t2_date}</option>'
            for i, s in enumerate(steps)
        )

        main_html = f"""
        {banner}
        <div class="stats fade-in">
          <div class="stat">
            <span class="stat-label">{html.escape(step.t1_date)}</span>
            <span class="stat-value" data-count="{stats['forest_t1_ha']}" data-decimals="1" data-suffix=" ha">{stats['forest_t1_ha']:,.1f} ha</span>
          </div>
          <div class="stat">
            <span class="stat-label">{html.escape(step.t2_date)}</span>
            <span class="stat-value" data-count="{stats['forest_t2_ha']}" data-decimals="1" data-suffix=" ha">{stats['forest_t2_ha']:,.1f} ha</span>
          </div>
          <div class="stat">
            <span class="stat-label">Cleared</span>
            <span class="stat-value danger" data-count="{stats['cleared_ha']}" data-decimals="2" data-suffix=" ha">{stats['cleared_ha']:,.2f} ha</span>
          </div>
          <div class="stat">
            <span class="stat-label">Loss</span>
            <span class="stat-value" data-count="{stats['loss_pct']}" data-decimals="2" data-suffix="%">{stats['loss_pct']:.2f}%</span>
          </div>
          <div class="stat">
            <span class="stat-label">Polygons</span>
            <span class="stat-value" data-count="{len(step.polygons_wgs84)}" data-decimals="0">{len(step.polygons_wgs84)}</span>
          </div>
        </div>

        <div class="panel fade-in">
          <div class="map-toolbar">
            <form method="get" action="/">
              <select name="step_idx" onchange="this.form.submit()">{step_opts}</select>
            </form>
            <a class="btn btn-subtle" href="/download.geojson?step_idx={idx}">Download GeoJSON</a>
          </div>
          <div class="map-frame">{map_html}</div>
        </div>
        {timeline_html}
        {history_html}
        """
    else:
        main_html = f"""
        {banner}
        <div class="panel fade-in">
          <div class="empty-state">Choose a region and date range, then click Analyze.</div>
        </div>
        {history_html}
        """

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Deforestation Detector</title>
  <link rel="stylesheet" href="/static/styles.css" />
</head>
<body>
  <div class="loading-bar" id="loading-bar"></div>
  <canvas id="ambient-canvas"></canvas>

  <header class="header">
    <div class="brand">
      <span class="brand-dot"></span>
      <span>Deforestation Detector</span>
    </div>
    <div class="header-actions">
      <button type="button" class="btn btn-subtle" id="open-info">How it works</button>
    </div>
  </header>

  <main class="layout">
    <aside class="panel sidebar">
      <form method="post" action="/analyze" data-loading="true">
        <div class="field">
          <label>Region</label>
          <select name="preset" id="preset-select">{options_html}</select>
        </div>
        <div class="field">
          <label>Bounding box</label>
          <input type="text" class="mono" name="custom_bbox" id="custom-bbox-input" value="{html.escape(custom_bbox)}" />
        </div>
        <div class="row-2">
          <div class="field">
            <label>Start</label>
            <input type="text" class="mono" name="start_date" value="{html.escape(start_date)}" />
          </div>
          <div class="field">
            <label>End</label>
            <input type="text" class="mono" name="end_date" value="{html.escape(end_date)}" />
          </div>
        </div>
        <div class="field">
          <label>Scenes <span class="field-val" id="scenes-val">{max_scenes}</span></label>
          <input type="range" name="max_scenes" min="2" max="6" step="1" value="{max_scenes}" data-range-target="scenes-val" />
        </div>
        <div class="field">
          <label>Forest threshold <span class="field-val" id="ft-val">{forest_thr}</span></label>
          <input type="range" name="forest_thr" min="0.30" max="0.85" step="0.05" value="{forest_thr}" data-range-target="ft-val" />
        </div>
        <div class="field">
          <label>Non-forest threshold <span class="field-val" id="nft-val">{non_forest_thr}</span></label>
          <input type="range" name="non_forest_thr" min="0.15" max="0.60" step="0.05" value="{non_forest_thr}" data-range-target="nft-val" />
        </div>
        <div class="field">
          <label>Min patch (px)</label>
          <input type="number" name="min_px" min="1" max="100" value="{min_px}" />
        </div>
        <button type="submit" class="btn btn-primary" data-busy="Analyzing...">Analyze</button>
      </form>

      <div class="sep"></div>

      <form method="post" action="/monitor-run" data-loading="true">
        <button type="submit" class="btn btn-subtle btn-full" data-busy="Checking...">Run monitor check</button>
      </form>
    </aside>

    <section class="main-col">{main_html}</section>
  </main>

  <div class="modal" id="info-modal">
    <div class="modal-box">
      <div class="modal-head">
        <h3>Pipeline</h3>
        <button type="button" class="btn btn-subtle" id="close-info">Close</button>
      </div>
      <ul class="modal-list">
        <li>
          <strong>1. Sentinel-2 L2A via STAC</strong>
          Streams 10m bands (R, G, B, NIR) and Scene Classification Layer (SCL) only for the selected bounding box, evenly spaced across the date range.
        </li>
        <li>
          <strong>2. U-Net Forest Segmentation</strong>
          A 5-channel (RGB + NIR + NDVI) MobileNetV2 U-Net trained on ESA WorldCover 10m maps forest probability using overlapping sliding windows.
        </li>
        <li>
          <strong>3. Cloud-Masked Change Detection</strong>
          Pixels clear on both dates that drop from &ge; 0.55 to &le; 0.40 are filtered by patch size and exported as hectare-accurate GeoJSON polygons.
        </li>
      </ul>
    </div>
  </div>

  <script src="/static/motion.js"></script>
</body>
</html>"""


class DeforestationHandler(BaseHTTPRequestHandler):
    """Synchronous HTTP handler serving the UI, static assets, and analysis endpoints."""

    def _send(
        self,
        status: int,
        content_type: str,
        body: bytes,
        extra_headers: Dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)

        if parsed.path == "/health":
            self._send(200, "application/json", json.dumps({"status": "ok"}).encode("utf-8"))
            return

        if parsed.path.startswith("/static/"):
            rel = parsed.path[len("/static/"):]
            target = (STATIC_DIR / rel).resolve()
            if not str(target).startswith(str(STATIC_DIR.resolve())) or not target.is_file():
                self._send(404, "text/plain", b"Not Found")
                return
            mime = "text/css; charset=utf-8" if target.suffix == ".css" else "application/javascript; charset=utf-8"
            self._send(200, mime, target.read_bytes())
            return

        if parsed.path == "/download.geojson":
            if "steps" not in STATE or not STATE["steps"]:
                self._send(404, "application/json", json.dumps({"error": "No analysis run yet"}).encode("utf-8"))
                return
            idx = int(qs.get("step_idx", [str(len(STATE["steps"]) - 1)])[0])
            step = STATE["steps"][idx]
            self._send(
                200,
                "application/geo+json",
                step.polygons_wgs84.to_json().encode("utf-8"),
                {
                    "Content-Disposition": f'attachment; filename="deforestation_{step.t1_date}_to_{step.t2_date}.geojson"'
                },
            )
            return

        step_idx = int(qs.get("step_idx", ["-1"])[0])
        html_out = _render_page(step_idx=step_idx).encode("utf-8")
        self._send(200, "text/html; charset=utf-8", html_out)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(length).decode("utf-8")
        form = {k: v[0] for k, v in parse_qs(raw_body).items()}

        if path == "/monitor-run":
            cfg = load_config()
            try:
                checked = run_monitor_check(cfg)
                if checked:
                    msg = f"Logged {len(checked)} new scene(s) to outputs/alert_history.csv."
                else:
                    msg = "No new unprocessed scenes."
                html_out = _render_page(status_msg=msg)
            except Exception as exc:
                html_out = _render_page(error_msg=str(exc))
            self._send(200, "text/html; charset=utf-8", html_out.encode("utf-8"))
            return

        if path != "/analyze":
            self._send(404, "text/plain", b"Not Found")
            return

        preset = str(form.get("preset", "kodagu"))
        custom_bbox_str = str(form.get("custom_bbox", "75.65, 12.15, 75.80, 12.30"))
        start_date = str(form.get("start_date", "2023-01-01"))
        end_date = str(form.get("end_date", "2024-04-30"))
        max_scenes = int(form.get("max_scenes", 3))
        forest_thr = float(form.get("forest_thr", 0.55))
        non_forest_thr = float(form.get("non_forest_thr", 0.40))
        min_px = int(form.get("min_px", 10))

        cfg = load_config()
        cfg["change_detection"]["forest_threshold"] = forest_thr
        cfg["change_detection"]["non_forest_threshold"] = non_forest_thr
        cfg["change_detection"]["min_cleared_pixels"] = min_px

        try:
            if preset == "custom":
                bbox = [float(x.strip()) for x in custom_bbox_str.split(",")]
                if len(bbox) != 4:
                    raise ValueError(
                        "Bounding box must have 4 comma-separated coordinates."
                    )
            else:
                bbox = AOI_PRESETS.get(preset, AOI_PRESETS["kodagu"])[1]

            snapshots, steps = run_multi_date_pipeline(
                cfg,
                start_date=start_date,
                end_date=end_date,
                max_scenes=max_scenes,
                bbox_override=bbox,
            )
            STATE["snapshots"] = snapshots
            STATE["steps"] = steps
            STATE["bbox"] = bbox
            STATE["forest_thr"] = forest_thr

            out_dir = ROOT_DIR / "outputs"
            out_dir.mkdir(exist_ok=True)
            for s in steps:
                if len(s.polygons_wgs84) > 0:
                    (out_dir / f"deforestation_{s.t1_date}_to_{s.t2_date}.geojson").write_text(
                        s.polygons_wgs84.to_json(), encoding="utf-8"
                    )

            html_out = _render_page(
                preset=preset,
                custom_bbox=custom_bbox_str,
                start_date=start_date,
                end_date=end_date,
                max_scenes=max_scenes,
                forest_thr=forest_thr,
                non_forest_thr=non_forest_thr,
                min_px=min_px,
            )
        except Exception as exc:
            html_out = _render_page(
                preset=preset,
                custom_bbox=custom_bbox_str,
                start_date=start_date,
                end_date=end_date,
                max_scenes=max_scenes,
                forest_thr=forest_thr,
                non_forest_thr=non_forest_thr,
                min_px=min_px,
                error_msg=str(exc),
            )
        self._send(200, "text/html; charset=utf-8", html_out.encode("utf-8"))


class ReusableThreadingServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


if __name__ == "__main__":
    server = ReusableThreadingServer(("127.0.0.1", 8000), DeforestationHandler)
    print("Deforestation Detector running at http://127.0.0.1:8000", flush=True)
    server.serve_forever()
