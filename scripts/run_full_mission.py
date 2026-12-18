#!/usr/bin/env python3
"""E3: continuous, unsupervised, online detection over the WHOLE of Mission 2.

E2 evaluated short episodes around anomalies plus random control days. E3 streams every
target channel from the start of the mission to its end, exactly as a production
monitor would: rolling forecasts at native sampling, an exceed98 score per sample, and a
causal per-channel threshold (k x rolling 99.9 % of the channel's own past, non-alarmed
scores over 12 h). The threshold warms up once, at the start of the mission; no label is
used anywhere except for the final scoring.

    run   : forecasts + scores for every target channel (resumable, one file per channel)
    score : online thresholds -> alarms -> corrected event-wise metrics, per channel and
            pooled; per year; system level (all channels together); detection delays;
            forecast quality (nMAE of the median, 98 % coverage) per channel and year

Configurations: the two best detectors of E2 (cost-quality): the context climatology
(adaptive limit check, lookback 4096, refreshed every 128 samples) and
Timestral-5M (context 2048, horizon 1024), plus their union (alarm if either alarms).

Outputs (results/full_mission/; per-sample arrays in results/raw/full_mission/):
    raw/<config>/<channel>.parquet   q01, q50, q99, score, valid: one row per sample of the
                                     channel file (rows before the first forecast are null)
    runs.jsonl                       cost per channel and config
    summary.parquet                  pooled metrics (config, k, postproc, events, year)
    per_channel.parquet              the same, per channel
    system.parquet                   system-level metrics (alarms of all channels merged)
    tables.md                        markdown tables of all of the above (report)
    delays.parquet                   per detected (channel, anomaly): delay from its start
    forecast_quality.parquet         per channel and year

Usage:
  python scripts/run_full_mission.py run [--configs climatology timestral-5M-ctx2048-h1024]
  python scripts/run_full_mission.py score [--workers 4]
  python scripts/run_full_mission.py report
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tsbench.data import Mission  # noqa: E402
from tsbench.metrics import (  # noqa: E402
    alarm_intervals, anomaly_scores, event_wise_corrected, merge_intervals, online_quantile_threshold,
    pool_event_wise,
)
from tsbench.models import QUANTILE_LEVELS  # noqa: E402
from tsbench.profiling import ResourceMonitor  # noqa: E402

DATA = ROOT / "data/processed/Mission2"
# FULL_MISSION_OUT (set by --out) also reaches the spawned scoring workers.
_ALT = os.environ.get("FULL_MISSION_OUT")
OUT = Path(_ALT) if _ALT else ROOT / "results" / "full_mission"
RAW = Path(_ALT) / "raw" if _ALT else ROOT / "results" / "raw" / "full_mission"
CONFIGS = {
    "climatology": {"model": "climatology", "ctx": 4096, "h": 128},
    "timestral-5M-ctx2048-h1024": {"model": "timestral-5M", "ctx": 2048, "h": 1024},
}
UNION = ("union", ("climatology", "timestral-5M-ctx2048-h1024"))
CTX_PAD = 8192        # history before the first evaluated sample (context + score scale)
CHUNK = 2**17         # samples per processing chunk (~25 days); bounds memory only
ONLINE_K = (1.5, 2.0, 3.0)
POSTPROC = {"none": 0.0, "merge30m": 1800.0}
# anomaly        : only anomalies are events; alarms on rare nominal events are false alarms
# all            : every annotation (anomalies + rare nominal events) is an event
# anomaly_masked : anomalies only, but alarms overlapping a rare nominal event are dropped, as
#                  an operator with a calendar of planned/known events would (uses those labels)
EVENT_SETS = ("anomaly", "all", "anomaly_masked")
WARMUP_S = 6 * 3600
LV = list(np.round(QUANTILE_LEVELS, 3))
I01, I50, I99 = LV.index(0.01), LV.index(0.5), LV.index(0.99)


def _times_s(df: pl.DataFrame) -> np.ndarray:
    return df["time"].to_numpy().astype("datetime64[us]").astype(np.int64) / 1e6


# ------------------------------------------------------------------ run

def run(names: list[str], batch: int, channels: list[str] | None = None, limit: int | None = None) -> None:
    from tsbench.engine import rolling_forecast
    from tsbench.models import build_model

    m = Mission(DATA)
    chans = channels or m.target_channels
    OUT.mkdir(parents=True, exist_ok=True)
    for name in names:
        cfg = CONFIGS[name]
        (RAW / name).mkdir(parents=True, exist_ok=True)
        todo = [c for c in chans if not (RAW / name / f"{c}.parquet").exists()]
        if not todo:
            continue
        mdl = build_model(cfg["model"], batch_size=batch, threads=4) if cfg["model"].startswith("timestral") \
            else build_model(cfg["model"])
        t_start = time.time()
        for n_done, c in enumerate(todo):
            df = pl.read_parquet(DATA / "channels" / f"{c}.parquet", columns=["time", "value"])
            if limit:
                df = df.head(limit)
            v, ts = df["value"].to_numpy().astype(np.float32), _times_s(df)
            n = len(v)
            q = np.full((n, 3), np.nan, np.float32)
            score = np.full(n, np.nan, np.float32)
            valid = np.zeros(n, bool)
            n_or = 0
            with ResourceMonitor(interval_s=0.2) as rm:
                for i0 in range(CTX_PAD, n, CHUNK):
                    i1, lo = min(n, i0 + CHUNK), i0 - CTX_PAD
                    r = rolling_forecast(mdl, v[lo:i1], ts[lo:i1], CTX_PAD, i1 - lo, context=cfg["ctx"],
                                         horizon=cfg["h"], batch=batch)
                    y = v[i0:i1]
                    scale = float(np.std(v[lo:i0])) or 1.0  # causal: the history before the chunk
                    s = np.where(r.valid, anomaly_scores(y, r.qf, "exceed98", scale), 0.0)
                    score[i0:i1] = np.nan_to_num(s, nan=0.0, posinf=1e6)
                    q[i0:i1] = r.qf[:, [I01, I50, I99]]
                    valid[i0:i1] = r.valid
                    n_or += r.n_origins
            pl.DataFrame({"q01": q[:, 0], "q50": q[:, 1], "q99": q[:, 2], "score": score, "valid": valid}) \
                .write_parquet(RAW / name / f"{c}.parquet", compression="zstd")
            res = rm.result
            days = float((ts[-1] - ts[CTX_PAD]) / 86400)
            rec = {"config": name, **cfg, "channel": c, "n_samples": n, "eval_start": CTX_PAD,
                   "channel_days": days, "wall_s": res.wall_s, "cpu_s": res.cpu_s, "peak_rss_mb": res.peak_rss_mb,
                   "n_origins": n_or, "s_per_channel_day": res.wall_s / days, "batch": batch,
                   "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
            with open(OUT / "runs.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            el = time.time() - t_start
            eta = el / (n_done + 1) * (len(todo) - n_done - 1)
            print(f"[{name}] {c} ({n_done + 1}/{len(todo)}): {res.wall_s:.0f} s, "
                  f"{res.wall_s / days:.2f} s/channel-day, peak {res.peak_rss_mb:.0f} MB, ETA {eta / 3600:.1f} h",
                  flush=True)
        del mdl


# ------------------------------------------------------------------ score

def _channel_events(m: Mission, c: str, evset: str):
    ev = m.channel_events(c, ("anomaly",) if evset == "anomaly" else None)
    if evset == "rare":
        ev = ev.filter(pl.col("Category") != "anomaly")
    if not ev.height:
        return np.zeros((0, 2)), np.array([])
    s = ev["StartTime"].to_numpy().astype("datetime64[us]").astype(np.int64) / 1e6
    e = ev["EndTime"].to_numpy().astype("datetime64[us]").astype(np.int64) / 1e6
    return np.stack([s, e], 1), ev["ID"].to_numpy()


def _drop_overlapping(al: np.ndarray, other: np.ndarray) -> np.ndarray:
    """Alarms that do not overlap any interval of `other` (e.g. a calendar of known events)."""
    if not len(al) or not len(other):
        return al
    o = merge_intervals(other)
    k = np.searchsorted(o[:, 0], al[:, 1], "right") - 1
    hit = (k >= 0) & (o[np.maximum(k, 0), 1] >= al[:, 0])
    return al[~hit]


def _in_span(ev: np.ndarray, ids: np.ndarray, a: float, b: float):
    """Events that overlap [a, b): others cannot be detected and must not count as missed."""
    if not len(ev):
        return ev, ids
    keep = np.isin(ids, np.unique(ids[(ev[:, 1] > a) & (ev[:, 0] < b)]))
    return ev[keep], ids[keep]


def _years(t0: float, t1: float) -> list[tuple[str, float, float]]:
    out = [("all", t0, t1)]
    y0 = int(str(np.datetime64(int(t0), "s").astype("datetime64[Y]")))
    y1 = int(str(np.datetime64(int(t1), "s").astype("datetime64[Y]")))
    for y in range(y0, y1 + 1):
        a = float(np.datetime64(f"{y}-01-01", "s").astype(np.int64))
        b = float(np.datetime64(f"{y + 1}-01-01", "s").astype(np.int64))
        out.append((str(y), max(a, t0), min(b, t1)))
    return out


def _delays(al: np.ndarray, events: np.ndarray, ids: np.ndarray) -> list[dict]:
    """Delay from the start of each annotated event (all its segments) to its first alarm."""
    out = []
    for i in np.unique(ids):
        seg = events[ids == i]
        st = float(seg[:, 0].min())
        first = np.inf
        for s, e in seg:
            k = np.where((al[:, 0] <= e) & (al[:, 1] >= s))[0] if len(al) else []
            if len(k):
                first = min(first, max(float(al[k[0], 0]), s))
        out.append({"ID": i, "detected": bool(np.isfinite(first)),
                    "delay_s": first - st if np.isfinite(first) else None,
                    "duration_s": float(seg[:, 1].max() - st)})
    return out


def _score_channel(c: str) -> dict:
    m = Mission(DATA)
    df = pl.read_parquet(DATA / "channels" / f"{c}.parquet")
    n = pl.scan_parquet(RAW / next(iter(CONFIGS)) / f"{c}.parquet").select(pl.len()).collect().item()
    df = df.head(n)  # --limit runs cover only a prefix of the channel
    ts = _times_s(df)
    y, lab = df["value"].to_numpy(), df["label_code"].to_numpy()
    i0 = CTX_PAD
    t, dt = ts[i0:], float(np.median(np.diff(ts)))
    span = (float(t[0]) + WARMUP_S, float(t[-1]) + dt)
    evs = {es: _channel_events(m, c, es) for es in ("anomaly", "all")}
    rare = _channel_events(m, c, "rare")[0]  # non-anomaly annotations (rare nominal events)
    rows, delays, quality, alarms_out = [], [], [], {}
    flags = {}
    for name in CONFIGS:
        z = pl.read_parquet(RAW / name / f"{c}.parquet")
        s = z["score"].to_numpy()[i0:]
        for kk in ONLINE_K:
            flags[(name, kk)] = s > online_quantile_threshold(s, t, k=kk, warmup_s=WARMUP_S)
        # forecast quality on nominal samples (label 0), per year
        q = z.select("q01", "q50", "q99").to_numpy()[i0:]
        ok = z["valid"].to_numpy()[i0:] & (lab[i0:] == 0)
        sd = float(np.std(y)) or 1.0
        for yr, a, b in _years(float(t[0]), float(t[-1])):
            w = ok & (t >= a) & (t < b)
            if w.sum() == 0:
                continue
            yy = y[i0:][w]
            quality.append({"config": name, "channel": c, "year": yr, "n": int(w.sum()),
                            "nmae_median": float(np.mean(np.abs(yy - q[w, 1]))) / sd,
                            "cov98": float(np.mean((yy >= q[w, 0]) & (yy <= q[w, 2])))})
    for kk in ONLINE_K:
        flags[(UNION[0], kk)] = flags[(UNION[1][0], kk)] | flags[(UNION[1][1], kk)]
    for (name, kk), f in flags.items():
        for pp, gap in POSTPROC.items():
            al = alarm_intervals(f, t, dt, merge_gap_s=gap)
            al = al[al[:, 1] > span[0]] if len(al) else al
            alarms_out[(name, kk, pp)] = al
            for es in EVENT_SETS:
                ev, ids = evs["all" if es == "all" else "anomaly"]
                a_use = _drop_overlapping(al, rare) if es == "anomaly_masked" else al
                for yr, a, b in _years(*span):
                    r = event_wise_corrected(a_use, *_in_span(ev, ids, a, b), (a, b))
                    rows.append({"config": name, "k": kk, "postproc": pp, "events": es, "year": yr,
                                 "channel": c, **r})
                ev_s, ids_s = _in_span(ev, ids, *span)
                if pp == "merge30m" and es == "anomaly" and len(ev_s):
                    for d in _delays(al, np.clip(ev_s, *span), ids_s):
                        delays.append({"config": name, "k": kk, "channel": c, **d})
    print(f"scored {c}", flush=True)
    return {"rows": rows, "delays": delays, "quality": quality, "alarms": alarms_out, "span": span}


def score(workers: int) -> None:
    import multiprocessing as mp

    m = Mission(DATA)
    chans = [c for c in m.target_channels if all((RAW / n / f"{c}.parquet").exists() for n in CONFIGS)]
    with mp.get_context("spawn").Pool(workers) as pool:
        res = pool.map(_score_channel, chans, chunksize=1)
    per = pl.DataFrame([r for x in res for r in x["rows"]])
    per.write_parquet(OUT / "per_channel.parquet")
    pl.DataFrame([r for x in res for r in x["delays"]]).write_parquet(OUT / "delays.parquet")
    pl.DataFrame([r for x in res for r in x["quality"]]).write_parquet(OUT / "forecast_quality.parquet")

    keys = ["config", "k", "postproc", "events", "year"]
    summ = []
    for g, d in per.group_by(keys, maintain_order=True):
        summ.append({**dict(zip(keys, g)), "n_channels": d.height, **pool_event_wise(d.to_dicts())})
    pl.DataFrame(summ).write_parquet(OUT / "summary.parquet")

    # System level: one alarm stream (all channels merged) against the anomaly IDs.
    an = m.events.filter(pl.col("Channel").is_in(chans))
    span = (max(x["span"][0] for x in res), min(x["span"][1] for x in res))
    sysrows = []
    rare_all = an.filter(pl.col("Category") != "anomaly")
    rare_iv = np.stack([rare_all["StartTime"].to_numpy().astype("datetime64[us]").astype(np.int64) / 1e6,
                        rare_all["EndTime"].to_numpy().astype("datetime64[us]").astype(np.int64) / 1e6], 1)
    for es in EVENT_SETS:
        e = an if es == "all" else an.filter(pl.col("Category") == "anomaly")
        ev = np.stack([e["StartTime"].to_numpy().astype("datetime64[us]").astype(np.int64) / 1e6,
                       e["EndTime"].to_numpy().astype("datetime64[us]").astype(np.int64) / 1e6], 1)
        ids = e["ID"].to_numpy()
        for key in res[0]["alarms"]:
            al = [x["alarms"][key] for x in res if len(x["alarms"][key])]
            al = merge_intervals(np.concatenate(al)) if al else np.zeros((0, 2))
            if es == "anomaly_masked":
                al = _drop_overlapping(al, rare_iv)
            for yr, a, b in _years(*span):
                r = event_wise_corrected(al, *_in_span(ev, ids, a, b), (a, b))
                sysrows.append({"config": key[0], "k": key[1], "postproc": key[2], "events": es, "year": yr, **r})
    pl.DataFrame(sysrows).write_parquet(OUT / "system.parquet")

    cols = ["config", "k", "f05", "precision", "recall", "false_alarms_per_day", "alarm_time_frac", "n_events",
            "n_detected"]
    with pl.Config(tbl_rows=40, tbl_cols=12, float_precision=3):
        print("per-channel pooled, anomalies only, merge30m, whole mission:")
        print(pl.DataFrame(summ).filter((pl.col("events") == "anomaly") & (pl.col("postproc") == "merge30m")
                                        & (pl.col("year") == "all")).select(cols))
        print("system level:")
        print(pl.DataFrame(sysrows).filter((pl.col("events") == "anomaly") & (pl.col("postproc") == "merge30m")
                                           & (pl.col("year") == "all")).select(cols))


def report() -> None:
    """Markdown tables of the scored run -> results/full_mission/tables.md."""
    def md(df: pl.DataFrame) -> str:
        cols = df.columns
        fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)  # noqa: E731
        return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
                         + ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.iter_rows()])

    cols = ["config", "k", "f05", "raw_precision", "recall", "n_detected", "n_events", "n_false_alarms",
            "false_alarms_per_day", "alarm_time_frac"]
    f = (pl.col("postproc") == "merge30m") & (pl.col("year") == "all")
    summ = pl.read_parquet(OUT / "summary.parquet")
    sysm = pl.read_parquet(OUT / "system.parquet")
    runs = pl.read_ndjson(OUT / "runs.jsonl")
    dl = pl.read_parquet(OUT / "delays.parquet")
    fq = pl.read_parquet(OUT / "forecast_quality.parquet")
    out = ["# E3 - full Mission 2 streaming (generated by scripts/run_full_mission.py report)", "",
           "Online threshold k x rolling 99.9 % of own past non-alarmed scores (12 h), exceed98, alarms merged "
           "< 30 min. Per-channel results are pooled over the 47 target channels; FA/day is per channel.", ""]
    out += ["## Cost", "", md(runs.group_by("config").agg(
        pl.len().alias("channels"), pl.col("channel_days").sum().round(0), (pl.col("wall_s").sum() / 3600).alias("wall_h"),
        (pl.col("cpu_s").sum() / 3600).alias("cpu_h"), pl.col("s_per_channel_day").median(),
        pl.col("peak_rss_mb").max(), pl.col("n_origins").sum()).sort("config")), ""]
    for es, title in (("anomaly", "anomalies only (alarms on rare nominal events are false alarms)"),
                      ("anomaly_masked", "anomalies only, alarms overlapping a known rare nominal event dropped"),
                      ("all", "all annotations (anomalies + rare nominal events) are events")):
        out += [f"## Per channel, {title}", "", md(summ.filter(f & (pl.col("events") == es)).select(cols)), ""]
        out += [f"## System level (all channels merged), {title}", "",
                md(sysm.filter(f & (pl.col("events") == es)).select(cols)), ""]
    out += ["## Per year, per channel, anomalies only with known rare events dropped, k = 3", "",
            md(summ.filter((pl.col("postproc") == "merge30m") & (pl.col("events") == "anomaly_masked")
                           & (pl.col("k") == 3) & (pl.col("year") != "all")).select(["year"] + cols).sort("config", "year")), ""]
    out += ["## Detection delay of detected (channel, anomaly) pairs, minutes from the anomaly start", "",
            md(dl.filter(pl.col("detected")).group_by("config", "k").agg(
                pl.len().alias("detected"), (pl.col("delay_s") / 60).median().alias("median_min"),
                (pl.col("delay_s") / 60).quantile(0.75).alias("p75_min"),
                (pl.col("delay_s") / 60).quantile(0.9).alias("p90_min")).sort("config", "k")), ""]
    out += ["## Forecast quality on nominal samples (median over channels)", "",
            md(fq.group_by("config", "year").agg(pl.col("nmae_median").median(), pl.col("cov98").median(),
                                                 pl.col("cov98").quantile(0.1).alias("cov98_p10_channels"))
               .sort("config", "year")), ""]
    (OUT / "tables.md").write_text("\n".join(out))
    print(f"wrote {OUT / 'tables.md'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "score", "report"])
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--channels", nargs="+", help="smoke test: only these channels")
    ap.add_argument("--limit", type=int, help="smoke test: only the first N samples of each channel")
    ap.add_argument("--out", help="smoke test: write results under this directory instead")
    a = ap.parse_args()
    if a.out:
        global OUT, RAW
        os.environ["FULL_MISSION_OUT"] = a.out
        OUT, RAW = Path(a.out), Path(a.out) / "raw"
    if a.cmd == "run":
        run(a.configs, a.batch, a.channels, a.limit)
    elif a.cmd == "score":
        score(a.workers)
    else:
        report()


if __name__ == "__main__":
    main()
