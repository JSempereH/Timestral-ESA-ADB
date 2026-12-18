#!/usr/bin/env python3
"""Ingest an ESA-ADB mission at the native sampling of every channel.

Usage: python scripts/ingest_native.py --mission 2
Reads data/raw/ESA-Mission<N>/, writes data/processed/Mission<N>/ (see tsbench.data).
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tsbench.data import ingest_native  # noqa: E402
from tsbench.profiling import ResourceMonitor  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--mission", type=int, default=2)
a = ap.parse_args()
with ResourceMonitor(interval_s=0.05) as m:
    ingest_native(ROOT / f"data/raw/ESA-Mission{a.mission}", ROOT / f"data/processed/Mission{a.mission}")
r = m.result
print(f"ingest: {r.wall_s:.0f} s wall, {r.cpu_s:.0f} s CPU, peak RSS {r.peak_rss_mb:.0f} MB")
