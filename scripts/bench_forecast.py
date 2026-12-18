#!/usr/bin/env python3
"""E1: forecast accuracy of Timestral variants vs baselines on nominal telemetry windows.

    build : sample forecast origins and extract every input needed into one .npz
    run   : forecast every origin with every configuration (resumable, cached per config)
    score : compute metrics per configuration / lead-time bucket / channel type

Every configuration is evaluated on exactly the same origins. Origins are drawn over
the whole mission (Timestral is zero-shot: no training split is needed) from the 47
target channels, requiring the forecast horizon to be free of any annotation, so this
measures how well "normal" behaviour is predicted, the quantity a forecast-residual
anomaly detector relies on.

Usage:
  python scripts/bench_forecast.py build [--per-channel 8]
  python scripts/bench_forecast.py run [--only 28M]
  python scripts/bench_forecast.py score
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tsbench.data import Mission  # noqa: E402
from tsbench.metrics import forecast_errors  # noqa: E402
from tsbench.profiling import ResourceMonitor  # noqa: E402

MAX_CTX = 32768
HMAX = 1024
GROUP_CTX = 2048
GMAX = 8
OUT = ROOT / "results" / "forecast"
SET = OUT / "forecast_set.npz"
LEAD_BUCKETS = [(1, 8), (9, 32), (33, 128), (129, 512), (513, 1024)]


def load_times(m: Mission) -> np.ndarray:
    ch = m.target_channels[0]
    t = pl.read_parquet(m.dir / "channels" / f"{ch}.parquet", columns=["time"])["time"].to_numpy()
    return t.astype("datetime64[us]").astype(np.int64) / 1e6


def load_values(m: Mission, ch: str) -> tuple[np.ndarray, np.ndarray]:
    df = pl.read_parquet(m.dir / "channels" / f"{ch}.parquet", columns=["value", "label_code"])
    return df["value"].to_numpy().astype(np.float32), df["label_code"].to_numpy()


def build(per_channel: int, seed: int) -> None:
    m = Mission(ROOT / "data/processed/Mission2")
    same = m.sampling.filter(pl.col("channel").is_in(m.target_channels))["n_samples"]
    assert same.n_unique() == 1, "target channels do not share timestamps"
    on_timeline = set(m.sampling.filter(pl.col("n_samples") == same[0])["channel"].to_list())
    t = load_times(m)
    dt = np.diff(t, prepend=t[0] - 18.0)
    logdt = np.log(np.clip(dt, 0.05, None)).astype(np.float32)
    rng = np.random.default_rng(seed)
    meta = m.meta
    targets = m.target_channels
    rec = {k: [] for k in ("ctx", "fut", "dt_ctx", "group_ctx", "group_size", "group_pos", "chan", "origin",
                           "scale", "categorical")}
    for ch in targets:
        v, lab = load_values(m, ch)
        # windows [i, i+HMAX) fully nominal: cumulative count of non-nominal samples
        bad = np.concatenate([[0], np.cumsum(lab != 0)])
        cand = np.arange(MAX_CTX, len(v) - HMAX)
        cand = cand[(bad[cand + HMAX] - bad[cand]) == 0]
        origins = np.sort(rng.choice(cand, size=per_channel, replace=False))
        nominal_vals = v[(lab == 0)][::97]
        scale = float(np.std(nominal_vals))
        row = meta.filter(pl.col("channel") == ch).row(0, named=True)
        group = [c for c in meta.filter(pl.col("group") == row["group"])["channel"].to_list() if c in on_timeline]
        group = sorted(group, key=lambda c: (c != ch, c))[:GMAX]  # target first
        gvals = {c: (v if c == ch else load_values(m, c)[0]) for c in group}
        for o in origins:
            rec["ctx"].append(v[o - MAX_CTX : o])
            rec["fut"].append(v[o : o + HMAX])
            rec["dt_ctx"].append(logdt[o - MAX_CTX : o])
            g = np.full((GMAX, GROUP_CTX), np.nan, np.float32)
            for k, c in enumerate(group):
                g[k] = gvals[c][o - GROUP_CTX : o]
            rec["group_ctx"].append(g)
            rec["group_size"].append(len(group))
            rec["group_pos"].append(0)
            rec["chan"].append(ch)
            rec["origin"].append(t[o])
            rec["scale"].append(scale)
            rec["categorical"].append(bool(row.get("is_categorical", False)))
        print(f"{ch}: group {len(group)}  scale {scale:.4g}", flush=True)
        del v, lab, gvals
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SET, **{k: np.asarray(x) for k, x in rec.items()})
    print(f"saved {len(rec['chan'])} origins to {SET}")


# ------------------------------------------------------------------ configs


def configs() -> list[dict]:
    cfgs = [{"name": "naive-empirical", "model": "naive-empirical", "ctx": 4096},
            {"name": "climatology", "model": "climatology", "ctx": 4096}]
    for size in ("5M", "28M", "123M", "209M"):
        ctxs = [128, 512, 2048, 8192] + ([32768] if size in ("5M", "28M") else [])
        for c in ctxs:
            cfgs.append({"name": f"timestral-{size}-ctx{c}", "model": f"timestral-{size}", "ctx": c})
    for size in ("5M", "28M", "123M", "209M"):
        cfgs.append({"name": f"timestral-{size}-ctx2048-nosym", "model": f"timestral-{size}-nosym", "ctx": 2048})
    for size in ("5M", "28M"):  # without input standardisation (documents the minimum_scale pitfall)
        cfgs.append({"name": f"timestral-{size}-ctx2048-raw", "model": f"timestral-{size}-raw", "ctx": 2048})
    for mode in ("multivariate", "groupcov", "dtcov"):
        cfgs.append({"name": f"timestral-28M-ctx2048-{mode}", "model": "timestral-28M", "ctx": 2048, "mode": mode})
    return cfgs


def run(only: str | None, batch: int) -> None:
    from tsbench.models import build_model

    d = np.load(SET)
    n = len(d["chan"])
    (OUT / "raw").mkdir(parents=True, exist_ok=True)
    log = OUT / "runs.jsonl"
    cur_model, mdl = None, None
    for cfg in configs():
        if only and only not in cfg["name"]:
            continue
        path = OUT / "raw" / f"{cfg['name']}.npy"
        if path.exists():
            continue
        if cfg["model"] != cur_model:
            mdl = None
            with ResourceMonitor() as lm:
                mdl = build_model(cfg["model"], batch_size=batch, threads=4) if cfg["model"].startswith("timestral") \
                    else build_model(cfg["model"])
            cur_model = cfg["model"]
            load_s = lm.result.wall_s
        mode = cfg.get("mode", "uni")
        c = cfg["ctx"]
        x = d["ctx"][:, None, -c:]
        kw = {}
        if mode == "dtcov":
            kw["past_covariates"] = d["dt_ctx"][:, None, -c:]
        elif mode == "groupcov":
            g = d["group_ctx"][:, 1:, -c:]  # other group members as past covariates
            kw["past_covariates"] = g
        elif mode == "multivariate":
            x = d["group_ctx"][:, :, -c:]
        print(f"running {cfg['name']} on {n} origins ...", flush=True)
        with ResourceMonitor() as rm:
            if mode == "uni" and not kw:
                qf = mdl.forecast(x, HMAX)
            elif mode == "multivariate":
                # variable group size: NaN rows are "absent" variates; run one group size at a time
                qf = np.empty((n, 1, HMAX, 21), np.float32)
                for gs in np.unique(d["group_size"]):
                    idx = np.where(d["group_size"] == gs)[0]
                    qf[idx] = mdl.forecast(x[idx, :gs], HMAX)[:, :1]
            else:
                qf = np.empty((n, 1, HMAX, 21), np.float32)
                if mode == "groupcov":
                    for gs in np.unique(d["group_size"]):
                        idx = np.where(d["group_size"] == gs)[0]
                        if gs == 1:
                            qf[idx] = mdl.forecast(x[idx], HMAX)
                        else:
                            qf[idx] = mdl.forecast(x[idx], HMAX, past_covariates=kw["past_covariates"][idx, : gs - 1])
                else:
                    qf = mdl.forecast(x, HMAX, **kw)
        np.save(path, qf[:, 0].astype(np.float32))
        r = rm.result
        rec = {**cfg, "n_origins": n, "wall_s": r.wall_s, "cpu_s": r.cpu_s, "peak_rss_mb": r.peak_rss_mb,
               "s_per_origin": r.wall_s / n, "model_load_s": load_s, "batch": batch,
               "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
        with open(log, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"  {r.wall_s:.0f}s ({1000*r.wall_s/n:.0f} ms/origin), peak {r.peak_rss_mb:.0f} MB", flush=True)


# ------------------------------------------------------------------ scoring


def score() -> None:
    d = np.load(SET)
    fut, scale, chan = d["fut"], d["scale"], d["chan"]
    ctx = d["ctx"]
    # "trivial" window: the target never changes over the horizon and equals the last value
    trivial = np.all(fut == ctx[:, -1:], axis=1)
    rows = []
    for cfg in configs():
        p = OUT / "raw" / f"{cfg['name']}.npy"
        if not p.exists():
            continue
        qf = np.load(p)
        for i in range(len(chan)):
            for lo, hi in LEAD_BUCKETS:
                e = forecast_errors(fut[i, lo - 1 : hi], qf[i, lo - 1 : hi], float(scale[i]))
                rows.append({"config": cfg["name"], "origin": i, "channel": chan[i], "lead": f"{lo}-{hi}",
                             "trivial": bool(trivial[i]), "categorical": bool(d["categorical"][i]), **e})
    df = pl.DataFrame(rows)
    df.write_parquet(OUT / "scores_long.parquet")
    print(f"{df['config'].n_unique()} configs, {len(chan)} origins ({trivial.mean():.0%} trivial windows)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run", "score"])
    ap.add_argument("--per-channel", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only")
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()
    {"build": lambda: build(a.per_channel, a.seed), "run": lambda: run(a.only, a.batch), "score": score}[a.cmd]()


if __name__ == "__main__":
    main()
