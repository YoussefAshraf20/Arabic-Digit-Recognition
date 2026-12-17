
import os
import sys
import threading
import webbrowser
from pathlib import Path

import streamlit.web.cli as stcli

if getattr(sys, "frozen", False):
    BASE_DIR = Path(sys._MEIPASS)
else:
    BASE_DIR = Path(__file__).resolve().parent

os.chdir(BASE_DIR)

APP_FILE = BASE_DIR / "app.py"
URL = "http://localhost:8501"

def open_browser():
    webbrowser.open(URL)

threading.Timer(5, open_browser).start()

sys.argv = [
    "streamlit",
    "run",
    str(APP_FILE),
    "--server.port=8501",
    "--server.headless=true",
    "--global.developmentMode=false"
]

stcli.main()
