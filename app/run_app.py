"""Launcher for the Streamlit interactive map."""

import os
from pathlib import Path

os.environ["STREAMLIT_SERVER_FILE_WATCHER_TYPE"] = "none"
os.environ["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"

from streamlit.web import bootstrap

if __name__ == "__main__":
    app_path = str(Path(__file__).resolve().parent / "streamlit_app.py")
    bootstrap.run(
        app_path,
        False,
        [],
        {
            "server.fileWatcherType": "none",
            "browser.gatherUsageStats": False,
        },
    )
