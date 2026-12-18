"""ESA-ADB ingestion at the ORIGINAL sampling of every channel (no resampling grid).

Adapted from JSempereH/ESA-ADB-anomaly-detection (`io/channels.py`, `io/anomalies.py`,
`preprocessing/labeling.py`), with the zero-order-hold resampling step removed: each
channel is stored exactly as it was telemetered, with its own timestamps.

Output layout (``data/processed/Mission<N>/``):
    channels/<channel>.parquet   time [us], value float32, label_code int8
    channels.parquet             channel metadata (subsystem, group, target, categorical)
    events.parquet               annotated segments: ID, Channel, Category, StartTime, EndTime
    sampling.parquet             per-channel sampling statistics (median dt, gaps, ...)
"""
from __future__ import annotations

import io
import re
import zipfile
from enum import IntEnum
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from tqdm import tqdm


class CategoryCode(IntEnum):
    NOMINAL = 0
    ANOMALY = 1
    RARE_NOMINAL_EVENT = 2
    COMMUNICATION_GAP = 3
    INVALID_SEGMENT = 4


_CATEGORY_TO_CODE = {
    "anomaly": CategoryCode.ANOMALY,
    "rare nominal event": CategoryCode.RARE_NOMINAL_EVENT,
    "rare event": CategoryCode.RARE_NOMINAL_EVENT,
    "communication gap": CategoryCode.COMMUNICATION_GAP,
    "invalid segment": CategoryCode.INVALID_SEGMENT,
}


def channel_sort_key(name: str) -> int:
    m = re.search(r"channel_(\d+)", name)
    return int(m.group(1)) if m else 0


# ------------------------------------------------------------------ metadata / labels


def load_channel_metadata(path: Path) -> pl.DataFrame:
    """channels.csv -> channel, subsystem, unit, group, is_target, is_categorical."""
    df = pl.read_csv(str(path))
    rename = {}
    for col in df.columns:
        key = col.strip().lower().replace(" ", "_")
        rename[col] = {
            "channel": "channel", "group": "group", "target": "is_target", "categorical": "is_categorical",
            "subsystem": "subsystem", "physical_unit": "unit", "unit": "unit",
        }.get(key, key)
    df = df.rename(rename)
    for c in ("is_target", "is_categorical"):
        if c in df.columns and df[c].dtype != pl.Boolean:
            df = df.with_columns(pl.col(c).cast(pl.Utf8).str.to_lowercase().is_in(["true", "1", "yes"]).alias(c))
    return df


def build_events_table(raw_dir: Path) -> pl.DataFrame:
    """labels.csv (per-channel segments) joined with anomaly_types.csv (per-ID category)."""
    types = pl.read_csv(str(raw_dir / "anomaly_types.csv"))
    labels = pl.read_csv(str(raw_dir / "labels.csv"), try_parse_dates=True)
    for col in ("StartTime", "EndTime"):
        if labels[col].dtype == pl.Utf8:
            labels = labels.with_columns(pl.col(col).str.to_datetime(strict=False))
        dt = labels.schema[col]
        if isinstance(dt, pl.Datetime) and dt.time_zone is not None:
            labels = labels.with_columns(pl.col(col).dt.replace_time_zone(None))
        labels = labels.with_columns(pl.col(col).cast(pl.Datetime("us")))
    ev = labels.join(types, on="ID", how="inner").with_columns(
        pl.col("Category").str.strip_chars().str.to_lowercase()
    )
    ev = ev.with_columns(
        pl.col("Category").replace_strict(_CATEGORY_TO_CODE, default=None).cast(pl.Int8).alias("category_code")
    )
    if ev["category_code"].null_count():
        raise ValueError(f"unknown categories: {ev.filter(pl.col('category_code').is_null())['Category'].unique()}")
    return ev.sort(["Channel", "StartTime"])


def _attach_labels(df: pl.DataFrame, events: pl.DataFrame, channel: str) -> pl.DataFrame:
    """label_code per raw sample from this channel's own annotated intervals.

    Overlapping intervals: an interval-by-interval pass with priority to ANOMALY, so a
    rare-event segment can never mask an anomaly segment on the same sample.
    """
    iv = events.filter(pl.col("Channel") == channel)
    codes = np.zeros(df.height, dtype=np.int8)
    if iv.height:
        t = df["time"].to_numpy()
        for s, e, c in iv.select("StartTime", "EndTime", "category_code").iter_rows():
            lo, hi = np.searchsorted(t, np.datetime64(s), "left"), np.searchsorted(t, np.datetime64(e), "right")
            seg = codes[lo:hi]
            # ANOMALY (1) wins over anything; otherwise keep the first non-nominal code
            codes[lo:hi] = np.where((seg == 0) | (c == CategoryCode.ANOMALY), c, seg)
    return df.with_columns(pl.Series("label_code", codes, dtype=pl.Int8))


# ------------------------------------------------------------------ channels


def _read_pickle_bytes(blob: bytes) -> pl.DataFrame:
    s = pd.read_pickle(io.BytesIO(blob))
    if isinstance(s, pd.DataFrame):
        s = s.iloc[:, 0]
    df = pl.DataFrame({"time": pd.to_datetime(s.index).tz_localize(None) if getattr(s.index, "tz", None)
                       else pd.to_datetime(s.index), "value": s.to_numpy()})
    if df.schema["value"] in (pl.Utf8, pl.String, pl.Object):
        v = pl.col("value").cast(pl.Utf8)
        df = df.with_columns(
            pl.coalesce([v.str.extract(r"value_(\d+)$", 1).cast(pl.Float32, strict=False),
                         v.cast(pl.Float32, strict=False)]).alias("value")
        )
    else:
        df = df.with_columns(pl.col("value").cast(pl.Float32))
    return df.with_columns(pl.col("time").cast(pl.Datetime("us"))).sort("time")


def iter_channel_blobs(channels_dir: Path, skip_existing: Path | None = None):
    """Yield (channel_name, pickle bytes) from loose .pkl files or per-channel zips.

    With `skip_existing`, channels whose parquet already exists there yield None bytes.
    """
    files = sorted(channels_dir.iterdir(), key=lambda p: channel_sort_key(p.name))
    for p in files:
        if not p.name.startswith("channel_"):
            continue
        name = re.match(r"(channel_\d+)", p.name).group(1)
        if skip_existing is not None and (skip_existing / f"{name}.parquet").exists():
            yield name, None
            continue
        if p.suffix == ".zip":
            with zipfile.ZipFile(p) as zf:
                members = [m for m in zf.namelist() if not m.endswith("/")]
                assert len(members) == 1, (p, members)
                yield name, zf.read(members[0])
        else:
            yield name, p.read_bytes()


def sampling_stats(df: pl.DataFrame, channel: str) -> dict:
    t = df["time"].to_numpy().astype("datetime64[us]").astype(np.int64) / 1e6
    dt = np.diff(t)
    med = float(np.median(dt)) if dt.size else float("nan")
    v = df["value"].to_numpy()
    return {
        "channel": channel,
        "n_samples": df.height,
        "t_min": df["time"].min(),
        "t_max": df["time"].max(),
        "dt_median_s": med,
        "dt_p01_s": float(np.quantile(dt, 0.01)) if dt.size else np.nan,
        "dt_p99_s": float(np.quantile(dt, 0.99)) if dt.size else np.nan,
        "frac_dt_regular": float(np.mean(np.abs(dt - med) <= 0.05 * med)) if dt.size else np.nan,
        "n_gaps_gt_10x": int(np.sum(dt > 10 * med)) if dt.size else 0,
        "frac_time_in_gaps": float(dt[dt > 10 * med].sum() / dt.sum()) if dt.size else np.nan,
        "n_unique_values": int(np.unique(v[np.isfinite(v)]).size),
        "frac_repeated": float(np.mean(v[1:] == v[:-1])) if v.size > 1 else np.nan,
        "n_nan": int(np.sum(~np.isfinite(v))),
    }


def ingest_native(raw_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "channels").mkdir(exist_ok=True)
    meta = load_channel_metadata(raw_dir / "channels.csv")
    meta.write_parquet(out_dir / "channels.parquet")
    events = build_events_table(raw_dir)
    events.write_parquet(out_dir / "events.parquet")
    stats = []
    n_files = sum(1 for p in (raw_dir / "channels").iterdir() if p.name.startswith("channel_"))
    # Lazy iteration: one channel's bytes in memory at a time. Channels already written
    # by an interrupted run are reused (labels are re-attached in case events changed).
    for name, blob in tqdm(iter_channel_blobs(raw_dir / "channels", skip_existing=out_dir / "channels"),
                           total=n_files, desc="channels"):
        out = out_dir / "channels" / f"{name}.parquet"
        df = pl.read_parquet(out).drop("label_code") if blob is None else _read_pickle_bytes(blob)
        del blob
        df = _attach_labels(df, events, name)
        df.write_parquet(out)
        stats.append(sampling_stats(df, name))
        del df
    pl.DataFrame(stats).write_parquet(out_dir / "sampling.parquet")


# ------------------------------------------------------------------ loading


class Mission:
    """Read access to an ingested mission."""

    def __init__(self, processed_dir: Path) -> None:
        self.dir = Path(processed_dir)
        self.meta = pl.read_parquet(self.dir / "channels.parquet")
        self.events = pl.read_parquet(self.dir / "events.parquet")
        self.sampling = pl.read_parquet(self.dir / "sampling.parquet")

    @property
    def target_channels(self) -> list[str]:
        return self.meta.filter(pl.col("is_target"))["channel"].to_list()

    def channel(self, name: str, start=None, end=None) -> pl.DataFrame:
        lf = pl.scan_parquet(self.dir / "channels" / f"{name}.parquet")
        if start is not None:
            lf = lf.filter(pl.col("time") >= pd.Timestamp(start))
        if end is not None:
            lf = lf.filter(pl.col("time") < pd.Timestamp(end))
        return lf.collect()

    def channel_events(self, name: str, categories: tuple[str, ...] | None = None) -> pl.DataFrame:
        ev = self.events.filter(pl.col("Channel") == name)
        if categories:
            ev = ev.filter(pl.col("Category").is_in(list(categories)))
        return ev
