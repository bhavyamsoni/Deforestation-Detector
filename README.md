# Deforestation Detector (Sentinel-2 + U-Net)

Detect newly cleared forest areas over time using free **Sentinel-2 L2A** satellite imagery, a **MobileNetV2 U-Net** segmentation model trained on **ESA WorldCover 10m** tree-cover labels, cloud-masked change detection, and an interactive **Streamlit + Folium** map.

## Quick Start

1. **Activate virtual environment & install dependencies**
   ```powershell
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. **Train the U-Net model (CPU-friendly, defaults to Western Ghats)**
   ```powershell
   .venv\Scripts\python.exe -m src.model.train
   ```

3. **Run the interactive map dashboard**
   ```powershell
   .venv\Scripts\python.exe app/web_app.py
   ```
   Then open **http://127.0.0.1:8000** in your browser.

4. **Run unit tests**
   ```powershell
   .venv\Scripts\python.exe -m pytest -v
   ```
