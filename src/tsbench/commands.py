"""Telecommands as context of an alarm: which unusual command was executed just before?

A command is unusual at time t if it was executed in the same time slot on at most one of the previous 28 days. Only the past is used."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

DAY = 86400.0
N_DAYS = 28


def load(folder: Path) -> dict[str, np.ndarray]:
    """{command: sorted execution times (s)} from the ESA-ADB archive (one zipped pickle per command)."""
    out = {}
    for f in sorted(Path(folder).glob("telecommand_*.zip"), key=lambda p: int(p.stem.split("_")[1])):
        with zipfile.ZipFile(f) as z:
            x = pd.read_pickle(io.BytesIO(z.read(z.namelist()[0])))
        on = x.iloc[:, 0].to_numpy() > 0
        out[f.stem] = np.sort(x.index.to_numpy()[on].astype("datetime64[us]").astype(np.int64) / 1e6)
    return out


def executed(times: dict[str, np.ndarray], t: np.ndarray, before: float, after: float = 0.0) -> np.ndarray:
    """(n, commands) True where the command was executed in [t - before, t + after)."""
    t = np.asarray(t, float)
    return np.stack([np.searchsorted(v, t + after) > np.searchsorted(v, t - before) for v in times.values()], 1)


def surprise(times: dict[str, np.ndarray], t: np.ndarray, before: float, after: float = 0.0) -> np.ndarray:
    """(n, commands) -log of the share of the previous 28 days with the command in the same slot; 0 if it was not executed now, or if
    it was on two or more of those days."""
    t = np.asarray(t, float)
    seen = sum(executed(times, t - k * DAY, before, after).astype(int) for k in range(1, N_DAYS + 1))
    return np.where(executed(times, t, before, after) & (seen <= 1), -np.log((seen + 1) / (N_DAYS + 1)), 0.0)


def similarity(S: np.ndarray, past: np.ndarray) -> np.ndarray:
    """Weighted Jaccard similarity of the unusual commands of every pair (0 if neither has any), NaN outside `past`."""
    total = S.sum(1)
    low = np.stack([np.minimum(s, S).sum(1) for s in S])
    high = total[:, None] + total - low
    return np.where(past, np.where(high > 0, low / np.maximum(high, 1e-12), 0.0), np.nan)
