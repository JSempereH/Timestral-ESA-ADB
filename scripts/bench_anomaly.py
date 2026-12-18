#!/usr/bin/env python3
"""E2: forecast-residual anomaly detection with Timestral vs baselines.

    build : extract channel-episodes (around every annotated anomaly + random controls)
    run   : rolling-origin forecasts for every episode and configuration (cached)
    score : anomaly scores -> threshold sweeps -> pooled corrected event-wise metrics

Episodes (per channel, at native sampling):
  - anomaly episodes: for every anomaly ID, up to 4 of its annotated target channels,
    window [start - 12 h, end + 6 h], capped at 2 days (long anomalies are truncated:
    detection must happen early anyway).
  - control episodes: random 1-day windows on random target channels that contain no
    anomaly on that channel (rare nominal events stay in: they exist in operations).
Every episode carries `CTX_PAD` samples of history before its start, for the context.

Evaluation is per channel: a channel's alarms are matched against that channel's own
annotations. Two event sets: "anomaly" (only anomalies count as events; alarms on rare
nominal events are false positives, as in the paper's anomalies-only results) and "all"
(every annotation category counts).

Usage:
  python scripts/bench_anomaly.py build
  python scripts/bench_anomaly.py run [--only 5M]
  python scripts/bench_anomaly.py score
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
from tsbench.metrics import (  # noqa: E402
    alarm_intervals, anomaly_scores, event_wise_corrected, online_quantile_threshold, pool_event_wise,
    sample_auc_pr,
)
from tsbench.profiling import ResourceMonitor  # noqa: E402

CTX_PAD = 8192
OUT = ROOT / "results" / "anomaly"
SET = OUT / "episodes.npz"
H = 3600.0


def build(n_controls: int, max_ch_per_id: int, seed: int) -> None:
    m = Mission(ROOT / "data/processed/Mission2")
    rng = np.random.default_rng(seed)
    ev = m.events.filter(pl.col("Channel").is_in(m.target_channels))
    an = ev.filter(pl.col("Category") == "anomaly")
    t = pl.read_parquet(m.dir / "channels" / f"{m.target_channels[0]}.parquet", columns=["time"])["time"]
    ts = t.to_numpy().astype("datetime64[us]").astype(np.int64) / 1e6

    episodes = []  # (channel, t_start, t_end, kind, id)
    for (aid,), g in an.group_by(["ID"], maintain_order=True):
        chans = g["Channel"].unique().sort().to_list()
        chans = list(rng.choice(chans, size=min(max_ch_per_id, len(chans)), replace=False))
        s = g["StartTime"].min()
        e = g["EndTime"].max()
        t0 = np.datetime64(s, "us").astype(np.int64) / 1e6 - 12 * H
        t1 = min(np.datetime64(e, "us").astype(np.int64) / 1e6 + 6 * H, t0 + 48 * H)
        for c in chans:
            episodes.append((c, t0, t1, "anomaly", aid))
    an_by_ch = {c: g for (c,), g in an.group_by(["Channel"])}
    lo_t, hi_t = ts[CTX_PAD] + H, ts[-1] - 25 * H
    while sum(e[3] == "control" for e in episodes) < n_controls:
        c = str(rng.choice(m.target_channels))
        t0 = float(rng.uniform(lo_t, hi_t))
        t1 = t0 + 24 * H
        g = an_by_ch.get(c)
        if g is not None:
            gs = g["StartTime"].to_numpy().astype("datetime64[us]").astype(np.int64) / 1e6
            ge = g["EndTime"].to_numpy().astype("datetime64[us]").astype(np.int64) / 1e6
            if np.any((gs <= t1 + 6 * H) & (ge >= t0 - 6 * H)):
                continue
        episodes.append((c, t0, t1, "control", ""))

    vals, times, labs, meta_rows, ev_rows = [], [], [], [], []
    offset = 0
    by_channel: dict[str, list] = {}
    for k, e in enumerate(episodes):
        by_channel.setdefault(e[0], []).append((k, e))
    chunks: dict[int, tuple] = {}
    for c, lst in by_channel.items():
        df = pl.read_parquet(m.dir / "channels" / f"{c}.parquet", columns=["value", "label_code"])
        v, lab = df["value"].to_numpy().astype(np.float32), df["label_code"].to_numpy()
        cev = ev.filter(pl.col("Channel") == c)
        for k, (ch, t0, t1, kind, aid) in lst:
            i0, i1 = int(np.searchsorted(ts, t0)), int(np.searchsorted(ts, t1))
            sl = slice(i0 - CTX_PAD, i1)
            sub = cev.filter((pl.col("EndTime") >= pl.lit(np.datetime64(int(t0 * 1e6), "us")))
                             & (pl.col("StartTime") <= pl.lit(np.datetime64(int(t1 * 1e6), "us"))))
            chunks[k] = (v[sl], ts[sl], lab[sl], i0, i1, sub)
        del v, lab, df
    for k, (c, t0, t1, kind, aid) in enumerate(episodes):
        v, tt, lab, i0, i1, sub = chunks[k]
        vals.append(v)
        times.append(tt)
        labs.append(lab)
        meta_rows.append({"episode": k, "channel": c, "kind": kind, "anomaly_id": aid, "offset": offset,
                          "length": len(v), "eval_start": CTX_PAD, "t0": float(tt[CTX_PAD]), "t1": float(tt[-1]),
                          "days": float((tt[-1] - tt[CTX_PAD]) / 86400)})
        for r in sub.iter_rows(named=True):
            ev_rows.append({"episode": k, "ID": r["ID"], "Category": r["Category"],
                            "start": np.datetime64(r["StartTime"], "us").astype(np.int64) / 1e6,
                            "end": np.datetime64(r["EndTime"], "us").astype(np.int64) / 1e6})
        offset += len(v)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SET, values=np.concatenate(vals), times=np.concatenate(times), labels=np.concatenate(labs))
    pl.DataFrame(meta_rows).write_parquet(OUT / "episodes.parquet")
    pl.DataFrame(ev_rows).write_parquet(OUT / "episode_events.parquet")
    em = pl.DataFrame(meta_rows)
    print(em.group_by("kind").agg(pl.len(), pl.col("days").sum(), pl.col("length").sum()))


def configs() -> list[dict]:
    c = [{"name": "naive-empirical", "model": "naive-empirical", "ctx": 4096, "h": 128},
         {"name": "climatology", "model": "climatology", "ctx": 4096, "h": 128}]
    for size in ("5M", "28M", "123M"):
        c.append({"name": f"timestral-{size}-ctx2048-h128", "model": f"timestral-{size}", "ctx": 2048, "h": 128})
    # 209M without symmetric averaging (half the cost; E1: <= 0.01 skill difference for every size,
    # and the 28M sym/nosym pair below checks the same holds for detection)
    c.append({"name": "timestral-209M-nosym-ctx2048-h128", "model": "timestral-209M-nosym", "ctx": 2048, "h": 128})
    c += [
        {"name": "timestral-5M-ctx512-h128", "model": "timestral-5M", "ctx": 512, "h": 128},
        {"name": "timestral-5M-ctx8192-h128", "model": "timestral-5M", "ctx": 8192, "h": 128},
        {"name": "timestral-5M-ctx2048-h32", "model": "timestral-5M", "ctx": 2048, "h": 32},
        {"name": "timestral-5M-ctx2048-h1024", "model": "timestral-5M", "ctx": 2048, "h": 1024},
        {"name": "timestral-5M-nosym-ctx2048-h128", "model": "timestral-5M-nosym", "ctx": 2048, "h": 128},
        {"name": "timestral-28M-ctx2048-h1024", "model": "timestral-28M", "ctx": 2048, "h": 1024},
        {"name": "timestral-28M-nosym-ctx2048-h128", "model": "timestral-28M-nosym", "ctx": 2048, "h": 128},
        # multivariate: each channel is forecast jointly with its metadata `group` (label-free,
        # target channels only, same timeline); only that channel is scored
        {"name": "timestral-5M-mv-ctx2048-h1024", "model": "timestral-5M", "ctx": 2048, "h": 1024, "mv": True},
        {"name": "timestral-28M-mv-ctx2048-h1024", "model": "timestral-28M", "ctx": 2048, "h": 1024, "mv": True},
        {"name": "timestral-28M-mv-ctx2048-h128", "model": "timestral-28M", "ctx": 2048, "h": 128, "mv": True},
    ]
    order = {"naive": 0, "clima": 0, "5M": 1, "28M": 2, "123M": 3, "209M": 4}
    return sorted(c, key=lambda x: next(v for k, v in order.items() if k in x["name"]))


def run(only: str | None, batch: int, kinds: tuple[str, ...]) -> None:
    from tsbench.engine import rolling_forecast
    from tsbench.models import build_model

    d = np.load(SET)
    values, times = d["values"], d["times"]
    eps = pl.read_parquet(OUT / "episodes.parquet").filter(pl.col("kind").is_in(list(kinds)))
    (OUT / "raw").mkdir(exist_ok=True)
    cur, mdl = None, None
    m = Mission(ROOT / "data/processed/Mission2")
    meta = m.meta.filter(pl.col("is_target"))
    group_of = dict(zip(meta["channel"], meta["group"]))
    full_t = None
    ch_cache: dict[str, np.ndarray] = {}

    def group_values(ch: str, t_ep: np.ndarray) -> tuple[np.ndarray, int]:
        """(V, n) values of `ch` (row 0) and its group members over the episode's samples."""
        nonlocal full_t
        if full_t is None:  # every target channel shares this timeline
            full_t = pl.read_parquet(m.dir / "channels" / f"{ch}.parquet", columns=["time"])["time"] \
                .to_numpy().astype("datetime64[us]").astype(np.int64) / 1e6
        i0 = int(np.searchsorted(full_t, t_ep[0]))
        assert np.allclose(full_t[i0 : i0 + len(t_ep)], t_ep), "episode not on the shared timeline"
        grp = sorted(meta.filter(pl.col("group") == group_of[ch])["channel"].to_list(), key=lambda c: (c != ch, c))
        rows = []
        for c in grp:
            if c not in ch_cache:
                ch_cache[c] = pl.read_parquet(m.dir / "channels" / f"{c}.parquet", columns=["value"])["value"] \
                    .to_numpy().astype(np.float32)
            rows.append(ch_cache[c][i0 : i0 + len(t_ep)])
        return np.stack(rows), len(grp)
    for cfg in configs():
        if only and only not in cfg["name"]:
            continue
        path = OUT / "raw" / f"{cfg['name']}.npz"
        if path.exists():
            continue
        if cfg["model"] != cur:
            mdl = None
            mdl = build_model(cfg["model"], batch_size=batch, threads=4) if cfg["model"].startswith("timestral") \
                else build_model(cfg["model"])
            cur = cfg["model"]
        qfs, valid, steps, n_or, gsizes = [], [], 0, 0, []
        print(f"running {cfg['name']} on {eps.height} episodes ...", flush=True)
        with ResourceMonitor(interval_s=0.05) as rm:
            for e in eps.iter_rows(named=True):
                sl = slice(e["offset"], e["offset"] + e["length"])
                v, t = values[sl], times[sl]
                if cfg.get("mv"):
                    gv, gs = group_values(e["channel"], t)
                    assert np.allclose(gv[0], v, equal_nan=True)
                    v = gv
                    gsizes.append(gs)
                r = rolling_forecast(mdl, v, t, e["eval_start"], v.shape[-1], context=cfg["ctx"], horizon=cfg["h"],
                                     batch=batch)
                qfs.append(r.qf.astype(np.float32))
                valid.append(r.valid)
                steps += r.n_model_steps
                n_or += r.n_origins
        np.savez(path, qf=np.concatenate(qfs), valid=np.concatenate(valid),
                 episodes=eps["episode"].to_numpy())
        res = rm.result
        days = float(eps["days"].sum())
        rec = {**cfg, "n_episodes": eps.height, "channel_days": days, "wall_s": res.wall_s, "cpu_s": res.cpu_s,
               "peak_rss_mb": res.peak_rss_mb, "n_origins": n_or, "model_steps": steps,
               "s_per_channel_day": res.wall_s / days, "realtime_factor_per_channel": days * 86400 / res.wall_s,
               "batch": batch, "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
               "mean_group_size": float(np.mean(gsizes)) if gsizes else 1.0}
        with open(OUT / "runs.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"  {res.wall_s:.0f}s = {res.wall_s/days:.1f} s per channel-day, peak {res.peak_rss_mb:.0f} MB",
              flush=True)


# ------------------------------------------------------------------ scoring

SCORE_KINDS = ("exceed98", "exceed80", "zmed", "crps")
ONLINE_K = (1.0, 1.5, 2.0, 3.0)  # fixed a priori, all reported: no label-based selection
WARMUP_S = 6 * 3600
POSTPROC = {"none": 0.0, "merge30m": 1800.0}


def _episode_arrays():
    d = np.load(SET)
    eps = pl.read_parquet(OUT / "episodes.parquet")
    evs = pl.read_parquet(OUT / "episode_events.parquet")
    return d, eps, evs


_G: dict = {}


def _score_one(cfg: dict):
    """Score one configuration (runs in a worker; inputs come from the forked parent)."""
    values, times, labels, eps, ev_cache, calib_ctrl = _G["values"], _G["times"], _G["labels"], _G["eps"], \
        _G["ev_cache"], _G["calib_ctrl"]
    rows, sweeps, per_episode = [], [], []
    p = OUT / "raw" / f"{cfg['name']}.npz"
    if not p.exists():
        return [], [], []
    z = np.load(p)
    qf_all, valid_all, ep_ids = z["qf"], z["valid"], z["episodes"]
    # slice per episode
    per_ep, pos = {}, 0
    for k in ep_ids:
        e = eps.row(int(k), named=True)
        n_eval = e["length"] - e["eval_start"]
        per_ep[int(k)] = (qf_all[pos : pos + n_eval], valid_all[pos : pos + n_eval])
        pos += n_eval
    for kind in SCORE_KINDS:
        S, meta = {}, {}
        for k, (qf, valid) in per_ep.items():
            e = eps.row(k, named=True)
            sl = slice(e["offset"] + e["eval_start"], e["offset"] + e["length"])
            y, t, lab = values[sl], times[sl], labels[sl]
            ctxv = values[e["offset"] : e["offset"] + e["eval_start"]]
            scale = float(np.std(ctxv)) or 1.0
            s = np.where(valid, anomaly_scores(y, qf, kind, scale), 0.0)
            s = np.nan_to_num(s, nan=0.0, posinf=1e6)
            S[k] = s
            dt = float(np.median(np.diff(t)))
            meta[k] = (t, lab, dt)
        thr_on = {(k, kk): online_quantile_threshold(S[k], meta[k][0], k=kk, warmup_s=WARMUP_S)
                  for k in S for kk in ONLINE_K}
        all_s = np.concatenate(list(S.values()))
        auc_anom = sample_auc_pr(all_s, np.concatenate([meta[k][1] == 1 for k in S]))
        auc_all = sample_auc_pr(all_s, np.concatenate([meta[k][1] != 0 for k in S]))
        hi = np.quantile(all_s, [0.99, 0.999, 0.9999])
        thr_grid = np.unique(np.concatenate([np.quantile(all_s, 1 - np.geomspace(2e-2, 1e-5, 40)), hi]))
        for pp, gap in POSTPROC.items():
            for evset in ("anomaly", "all"):
                sweep = []
                for thr in thr_grid:
                    res_test, res_cal = [], []
                    for k, s in S.items():
                        t, lab, dt = meta[k]
                        al = alarm_intervals(s > thr, t, dt, merge_gap_s=gap)
                        evarr, evid = ev_cache[(k, evset)]
                        r = event_wise_corrected(al, evarr, evid, (t[0], t[-1] + dt))
                        (res_cal if k in calib_ctrl else res_test).append(r)
                    pt = pool_event_wise(res_test)
                    pc = pool_event_wise(res_cal)
                    sweep.append({"thr": float(thr), **{f"test_{a}": b for a, b in pt.items()},
                                  "cal_fa_day": pc["false_alarms_per_day"]})
                sw = pl.DataFrame(sweep)
                best = sw.sort(["test_f05", "thr"], descending=True).row(0, named=True)
                row = {"config": cfg["name"], "score": kind, "postproc": pp, "events": evset,
                       "auc_pr_anomaly": auc_anom, "auc_pr_all": auc_all,
                       "oracle_f05": best["test_f05"], "oracle_recall": best["test_recall"],
                       "oracle_precision": best["test_precision"], "oracle_fa_day": best["test_false_alarms_per_day"],
                       "oracle_alarm_frac": best["test_alarm_time_frac"]}
                for b in (0.1, 0.5, 1.0, 5.0):
                    ok = sw.filter(pl.col("test_false_alarms_per_day") <= b)
                    row[f"recall_at_{b:g}fa"] = float(ok["test_recall"].max()) if ok.height else 0.0
                # deployable: lowest threshold with <= 1 FA/day on calibration controls
                ok = sw.filter(pl.col("cal_fa_day") <= 1.0).sort("thr")
                if ok.height:
                    dep = ok.row(0, named=True)
                    row.update(deploy_thr=dep["thr"], deploy_f05=dep["test_f05"], deploy_recall=dep["test_recall"],
                               deploy_precision=dep["test_precision"], deploy_fa_day=dep["test_false_alarms_per_day"],
                               deploy_alarm_frac=dep["test_alarm_time_frac"])
                # L2: fully unsupervised, online, per-channel adaptive threshold
                for kk in ONLINE_K:
                    res_on = []
                    for k, sc_ in S.items():
                        t, lab, dt = meta[k]
                        al = alarm_intervals(sc_ > thr_on[(k, kk)], t, dt, merge_gap_s=gap)
                        evarr, evid = ev_cache[(k, evset)]
                        r = event_wise_corrected(al, evarr, evid, (t[0] + WARMUP_S, t[-1] + dt))
                        if k not in calib_ctrl:
                            res_on.append(r)
                        if kind == "exceed98" and pp == "merge30m":
                            per_episode.append({"config": cfg["name"], "events": evset, "point": f"online_k{kk:g}",
                                                "episode": k, "calib": k in calib_ctrl, **r})
                    po = pool_event_wise(res_on)
                    row.update({f"online_k{kk:g}_f05": po["f05"], f"online_k{kk:g}_recall": po["recall"],
                                f"online_k{kk:g}_precision": po["precision"],
                                f"online_k{kk:g}_fa_day": po["false_alarms_per_day"],
                                f"online_k{kk:g}_alarm_frac": po["alarm_time_frac"]})
                rows.append(row)
                if kind == "exceed98" and pp == "merge30m":
                    for label, thr in (("oracle", best["thr"]), ("deploy", row.get("deploy_thr"))):
                        if thr is None:
                            continue
                        for k, sc_ in S.items():
                            t, lab, dt = meta[k]
                            al = alarm_intervals(sc_ > thr, t, dt, merge_gap_s=gap)
                            evarr, evid = ev_cache[(k, evset)]
                            r = event_wise_corrected(al, evarr, evid, (t[0], t[-1] + dt))
                            per_episode.append({"config": cfg["name"], "events": evset, "point": label,
                                                "episode": k, "calib": k in calib_ctrl, **r})
                sweeps.append(sw.with_columns(pl.lit(cfg["name"]).alias("config"), pl.lit(kind).alias("score"),
                                              pl.lit(pp).alias("postproc"), pl.lit(evset).alias("events")))
    print(f"scored {cfg['name']}", flush=True)
    return rows, sweeps, per_episode


def _setup_globals() -> None:
    """Load episode data, event cache and calibration split into _G (parent or worker)."""
    d, eps, evs = _episode_arrays()
    rng = np.random.default_rng(0)
    ctrl = eps.filter(pl.col("kind") == "control")["episode"].to_numpy()
    calib_ctrl = set(rng.choice(ctrl, size=len(ctrl) // 2, replace=False).tolist())
    ev_cache = {}
    for k in eps["episode"].to_list():
        ee = evs.filter(pl.col("episode") == k)
        for evset in ("anomaly", "all"):
            e2 = ee.filter(pl.col("Category") == "anomaly") if evset == "anomaly" else ee
            ev_cache[(k, evset)] = (e2.select("start", "end").to_numpy() if e2.height else np.zeros((0, 2)),
                                    e2["ID"].to_numpy() if e2.height else np.array([]))
    _G.update(values=d["values"], times=d["times"], labels=d["labels"], eps=eps, ev_cache=ev_cache,
              calib_ctrl=calib_ctrl)


def score(names: list[str] | None = None, workers: int = 4) -> None:
    todo = [c for c in configs() if (OUT / "raw" / f"{c['name']}.npz").exists()
            and (names is None or c["name"] in names)]
    import multiprocessing as mp
    # "spawn", not "fork": forking after numpy/OpenBLAS started its threads deadlocks the workers.
    with mp.get_context("spawn").Pool(min(workers, len(todo)), initializer=_setup_globals) as pool:
        results = pool.map(_score_one, todo, chunksize=1)
    rows = [r for res in results for r in res[0]]
    sweeps = [r for res in results for r in res[1]]
    per_episode = [r for res in results for r in res[2]]
    pl.DataFrame(rows).write_parquet(OUT / "summary.parquet")
    pl.DataFrame(per_episode).write_parquet(OUT / "per_episode.parquet")
    pl.concat(sweeps, how="diagonal_relaxed").write_parquet(OUT / "sweeps.parquet")
    print(pl.DataFrame(rows).filter((pl.col("events") == "anomaly") & (pl.col("postproc") == "merge30m"))
          .select("config", "score", "auc_pr_anomaly", "oracle_f05", "recall_at_1fa", "deploy_f05", "deploy_recall",
                  "deploy_fa_day").sort("oracle_f05", descending=True).head(30))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run", "score"])
    ap.add_argument("--controls", type=int, default=60)
    ap.add_argument("--max-ch-per-id", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--names", nargs="+", help="score only these configurations")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.controls, a.max_ch_per_id, a.seed)
    elif a.cmd == "run":
        run(a.only, a.batch, ("anomaly", "control"))
    else:
        score(a.names, a.workers)


if __name__ == "__main__":
    main()
