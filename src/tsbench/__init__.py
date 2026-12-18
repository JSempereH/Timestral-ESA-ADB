"""Timestral benchmark on ESA-ADB telemetry."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Model weights live in the project (models/hf), never re-downloaded at benchmark time.
os.environ.setdefault("HF_HOME", str(ROOT / "models" / "hf"))
