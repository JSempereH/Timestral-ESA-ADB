"""E4: can Timestral catch subtle, persistent changes early (predictive maintenance)?

    build  : pick real host windows (Mission 2 target channels, 21+ days, no labelled
             anomaly), measure their reference statistics, and define the change grid
             (ramp, level, variance, seasonal amplitude/period/phase, several magnitudes)
             plus one null (unchanged) scenario per host and the two slow real anomalies
             (id_633, id_635) as case studies.
    run    : forecasts for every scenario and configuration (resolution x context x
             model, rolling or daily long-horizon origins), with context embeddings.
             Resumable per (configuration, host); one model process at a time.
    score  : online, unsupervised detectors (CUSUM with restart on lagged-standardised
             residuals / embedding distances; classical baselines without any model),
             thresholds calibrated on null hosts only, then detection probability, delay,
             minimum detectable magnitude, false alarms on held-out null hosts,
             prognostics on ramps, and the real case studies.
    report : results/change/tables.md and figures.

Timeline of a host (t0 = onset; nothing after t0 is used to set anything up):
    [t0 - 121 d, t0 - 35 d)  context history only (85 d = 2048 hourly bins)
    [t0 - 35 d,  t0 - 27 d)  first lagged references (7-day window, 1-day lag)
    [t0 - 27 d,  t0 + 7 d)   null hosts: false-alarm monitoring (34 days)
    [t0 - 1 d,   t0 + 7 d)   injected scenarios: monitoring (1 day warm, 7 days after onset)

Usage:
    python scripts/bench_change.py build
    python scripts/bench_change.py run [--only 5M] [--hosts 2]
    python scripts/bench_change.py score
    python scripts/bench_change.py report
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from tsbench import ROOT  # noqa: E402
from tsbench.changepoint import (  # noqa: E402
    DAY, alpha_lambda, crossing_time, cusum_batch, embedding_scores, increments, residual_z, standardise,
    theil_sen_crossing,
)
from tsbench.data import Mission  # noqa: E402
from tsbench.engine import aggregate, forecast_at, rolling_forecast  # noqa: E402
from tsbench.inject import CHANGES, PERIODIC_KINDS, host_stats, inject  # noqa: E402
from tsbench.models import build_model  # noqa: E402
from tsbench.profiling import ResourceMonitor  # noqa: E402

DATA = ROOT / "data/processed/Mission2"
OUT = Path(os.environ.get("CHANGE_OUT", ROOT / "results" / "change"))
RAW = OUT / "raw"
HIST_D, PRE_D, POST_D = 121, 35, 7
NULL_MON_D = 27          # null monitoring starts at t0 - 27 d
WARM_D = 1               # injected monitoring starts at t0 - 1 d
QIDX = (0, 5, 10, 15, 20)  # stored quantile levels: 0.01, 0.25, 0.5, 0.75, 0.99
RES = {"native": 0, "1min": 60, "5min": 300, "1h": 3600}
REAL_IDS = ("id_633", "id_635")

# name, model, resolution, context, horizon, stride (steps), mode
CONFIGS = [
    {"name": "clim-1min", "model": "climatology", "res": "1min", "ctx": 2048, "h": 128, "stride": 128, "mode": "roll"},
    {"name": "clim-5min", "model": "climatology", "res": "5min", "ctx": 2048, "h": 48, "stride": 48, "mode": "roll"},
    {"name": "clim-1h", "model": "climatology", "res": "1h", "ctx": 2048, "h": 24, "stride": 6, "mode": "roll"},
    {"name": "5M-native", "model": "timestral-5M", "res": "native", "ctx": 2048, "h": 1024, "stride": 1024, "mode": "roll"},
    {"name": "5M-1min", "model": "timestral-5M", "res": "1min", "ctx": 2048, "h": 128, "stride": 128, "mode": "roll"},
    {"name": "5M-5min", "model": "timestral-5M", "res": "5min", "ctx": 2048, "h": 48, "stride": 48, "mode": "roll"},
    {"name": "5M-1h", "model": "timestral-5M", "res": "1h", "ctx": 2048, "h": 24, "stride": 6, "mode": "roll"},
    {"name": "5M-1min-c512", "model": "timestral-5M", "res": "1min", "ctx": 512, "h": 128, "stride": 128, "mode": "roll"},
    {"name": "5M-5min-c512", "model": "timestral-5M", "res": "5min", "ctx": 512, "h": 48, "stride": 48, "mode": "roll"},
    {"name": "5M-1h-c512", "model": "timestral-5M", "res": "1h", "ctx": 512, "h": 24, "stride": 6, "mode": "roll"},
    {"name": "5M-5min-lag", "model": "timestral-5M", "res": "5min", "ctx": 2048, "h": 8 * 288, "stride": 288, "mode": "lag"},
    {"name": "5M-1h-lag", "model": "timestral-5M", "res": "1h", "ctx": 2048, "h": 8 * 24, "stride": 24, "mode": "lag"},
    # 28M at 1 min dropped: ~6x the 5M cost (~6 h on this laptop) for the resolution least suited to slow drifts
    {"name": "28M-5min", "model": "timestral-28M", "res": "5min", "ctx": 2048, "h": 48, "stride": 48, "mode": "roll"},
    {"name": "28M-1h", "model": "timestral-28M", "res": "1h", "ctx": 2048, "h": 24, "stride": 6, "mode": "roll"},
    {"name": "28M-5min-lag", "model": "timestral-28M", "res": "5min", "ctx": 2048, "h": 8 * 288, "stride": 288, "mode": "lag"},
    {"name": "28M-1h-lag", "model": "timestral-28M", "res": "1h", "ctx": 2048, "h": 8 * 24, "stride": 24, "mode": "lag"},
    # larger models, added after E4 showed the embedding detector is Timestral's best variant: do bigger embeddings help?
    {"name": "123M-5min", "model": "timestral-123M", "res": "5min", "ctx": 2048, "h": 48, "stride": 48, "mode": "roll"},
    {"name": "209M-5min", "model": "timestral-209M", "res": "5min", "ctx": 2048, "h": 48, "stride": 48, "mode": "roll"},
]
CFG = {c["name"]: c for c in CONFIGS}


def _epoch(ts) -> float:
    return pd.Timestamp(ts).value / 1e9


# ---------------------------------------------------------------- build

def build(n_periodic: int, n_other: int, seed: int, max_real: int | None = None) -> None:
    rng = np.random.default_rng(seed)
    m = Mission(DATA)
    targets = m.target_channels
    ev = m.events.with_columns(pl.col("StartTime").dt.epoch("s").alias("s"), pl.col("EndTime").dt.epoch("s").alias("e"))
    anom = ev.filter(pl.col("Category") == "anomaly")
    t_lo = _epoch(m.sampling["t_min"].min()) + HIST_D * DAY
    t_hi = _epoch(m.sampling["t_max"].max()) - POST_D * DAY - DAY
    samp = {r["channel"]: r["n_samples"] / (_epoch(r["t_max"]) - _epoch(r["t_min"])) for r in m.sampling.iter_rows(named=True)}
    (RAW / "hosts").mkdir(parents=True, exist_ok=True)

    hosts, profiles = [], {}

    def take(ch: str, t0: float, kind: str, real_id: str | None = None):
        df = m.channel(ch, pd.Timestamp(t0 - HIST_D * DAY, unit="s"), pd.Timestamp(t0 + POST_D * DAY, unit="s"))
        if df.height < 0.9 * samp[ch] * (HIST_D + POST_D) * DAY:
            return None
        t = df["time"].dt.epoch("us").to_numpy() / 1e6
        x = df["value"].to_numpy().astype(np.float32)
        if np.diff(t).max() > DAY or not np.isfinite(x).all():
            return None
        st = host_stats(t, x, t0)
        if not st["sigma"] > 0:
            return None
        hid = f"h{len(hosts):03d}"
        np.savez(RAW / "hosts" / f"{hid}.npz", t=t, x=x)
        profiles[hid] = st["profile"]
        hosts.append({"host": hid, "channel": ch, "t0": t0, "kind": kind, "real_id": real_id,
                      "sigma": st["sigma"], "period_s": st["period_s"], "amp": st["amp"], "ac_peak": st["ac_peak"],
                      "periodic": bool(st["period_s"] > 0)})
        return hosts[-1]

    # real slow anomalies: every labelled target channel, onset = its labelled start
    for rid in REAL_IDS:
        rows = anom.filter((pl.col("ID") == rid) & pl.col("Channel").is_in(targets)).group_by("Channel").agg(pl.col("s").min())
        for ch, s in sorted(rows.iter_rows())[:max_real]:
            take(ch, float(s), "real", rid)

    # synthetic hosts: random (channel, t0) with no labelled anomaly within [t0 - 37 d, t0 + 9 d]
    want = {True: n_periodic, False: n_other}
    got = {True: 0, False: 0}
    per_ch: dict[str, int] = {}
    tries = 0
    while (got[True] < want[True] or got[False] < want[False]) and tries < 5000:
        tries += 1
        ch = targets[rng.integers(len(targets))]
        if per_ch.get(ch, 0) >= 2:
            continue
        t0 = float(np.floor(rng.uniform(t_lo, t_hi)))
        a = anom.filter((pl.col("Channel") == ch) & (pl.col("e") > t0 - 37 * DAY) & (pl.col("s") < t0 + 9 * DAY))
        if a.height:
            continue
        n_before = len(hosts)
        h = take(ch, t0, "synthetic")
        if h is None:
            continue
        if got[h["periodic"]] >= want[h["periodic"]]:  # bucket full: undo
            hosts.pop()
            profiles.pop(h["host"])
            (RAW / "hosts" / f"{h['host']}.npz").unlink()
            assert len(hosts) == n_before
            continue
        got[h["periodic"]] += 1
        per_ch[ch] = per_ch.get(ch, 0) + 1
    H = pd.DataFrame(hosts)
    # calibration / test split of synthetic hosts, alternating within each class
    H["split"] = "real"
    for per in (True, False):
        idx = H.index[(H.kind == "synthetic") & (H.periodic == per)]
        H.loc[idx, "split"] = np.where(np.arange(len(idx)) % 2 == 0, "calib", "test")
    H.to_parquet(OUT / "hosts.parquet")
    np.savez(OUT / "profiles.npz", **profiles)

    sc = []
    for h in H.itertuples():
        if h.kind == "real":
            sc.append({"sid": f"{h.host}-real", "host": h.host, "kind": "real", "mag": 0.0, "sign": 0.0})
            continue
        sc.append({"sid": f"{h.host}-null", "host": h.host, "kind": "null", "mag": 0.0, "sign": 0.0})
        for kind, mags in CHANGES.items():
            if kind in PERIODIC_KINDS and not h.periodic:
                continue
            for mag in mags:
                sign = 1.0 if kind == "variance" else float(rng.choice([-1.0, 1.0]))
                sc.append({"sid": f"{h.host}-{kind}-{mag:g}", "host": h.host, "kind": kind, "mag": mag, "sign": sign})
    S = pd.DataFrame(sc)
    S.to_parquet(OUT / "scenarios.parquet")
    print(f"{len(H)} hosts ({(H.kind == 'real').sum()} real, {got[True]} periodic, {got[False]} other), "
          f"{(S.kind.isin(list(CHANGES))).sum()} injected scenarios, {(S.kind == 'null').sum()} null")
    print(H.groupby(["kind", "periodic"]).channel.agg(lambda s: ", ".join(sorted(set(s), key=lambda c: int(c.split('_')[1])))))


def load_host(h) -> tuple[np.ndarray, np.ndarray, dict]:
    z = np.load(RAW / "hosts" / f"{h.host}.npz")
    prof = np.load(OUT / "profiles.npz")[h.host]
    return z["t"], z["x"], {"sigma": h.sigma, "period_s": h.period_s, "profile": prof}


def scenario_series(h, s, t, x, st) -> np.ndarray:
    if s.kind in ("null", "real"):
        return x.astype(np.float64)
    return inject(t, x, h.t0, s.kind, s.mag, s.sign, st)


# ---------------------------------------------------------------- run

def _span(s, t0: float) -> tuple[float, float]:
    lo = t0 - PRE_D * DAY if s.kind in ("null", "real") else t0
    return lo, t0 + POST_D * DAY


def run_one(cfg: dict, model, h, scen: pd.DataFrame) -> dict:
    t, x, st = load_host(h)
    out = {}
    bin_s = RES[cfg["res"]]
    for s in scen.itertuples():
        y = scenario_series(h, s, t, x, st)
        lo_t, hi_t = _span(s, h.t0)
        if bin_s == 0:
            i0, i1 = np.searchsorted(t, lo_t), np.searchsorted(t, hi_t)
            r = rolling_forecast(model, y, t, i0, i1, cfg["ctx"], cfg["h"], batch=32)
            out[f"{s.sid}|t"] = t[i0:i1]
            out[f"{s.sid}|q"] = r.qf[:, QIDX].astype(np.float32)
            if r.emb is not None:
                out[f"{s.sid}|et"] = t[r.origin_index]
                out[f"{s.sid}|e"] = r.emb
            continue
        bidx, mean, _, _ = aggregate(t, y, bin_s)
        b_lo = int(np.ceil(lo_t / bin_s)) - int(bidx[0])
        b_hi = int(np.ceil(hi_t / bin_s)) - int(bidx[0])
        if cfg["mode"] == "roll":
            origins = np.arange(b_lo, b_hi, cfg["stride"])
            F, E = forecast_at(model, mean, origins, cfg["ctx"], cfg["h"], batch=32)
            j = np.arange(b_lo, b_hi)
            k = (j - b_lo) // cfg["stride"]
            q = F[k, j - origins[k]][:, QIDX]
            out[f"{s.sid}|t"] = (bidx[0] + j + 1) * float(bin_s)  # bin end = when it is known
            out[f"{s.sid}|q"] = q.astype(np.float32)
            if E is not None:
                out[f"{s.sid}|et"] = (bidx[0] + origins) * float(bin_s)
                out[f"{s.sid}|e"] = E
        else:  # lag: daily origins at day boundaries, long horizon
            per_day = int(DAY // bin_s)
            d_lo = int(np.ceil((lo_t - (8 * DAY if s.kind in ("null", "real") else 0)) / DAY))
            d_hi = int(np.ceil(hi_t / DAY))
            origins = np.arange(d_lo, d_hi) * per_day - int(bidx[0])
            origins = origins[(origins > 0) & (origins < len(mean))]
            F, _ = forecast_at(model, mean, origins, cfg["ctx"], cfg["h"], batch=8)
            out[f"{s.sid}|ot"] = (bidx[0] + origins) * float(bin_s)
            out[f"{s.sid}|F"] = F[:, :, QIDX].astype(np.float32)
    return out


INJECT_KEY, INJECT_VERSION = "__inject_version", 2  # 2: injected delta keeps the sample-and-hold runs


def _fc_current(p: Path) -> bool:
    if not p.exists():
        return False
    try:
        with np.load(p) as z:
            return INJECT_KEY in z.files and int(z[INJECT_KEY]) == INJECT_VERSION
    except Exception:  # truncated file from an interrupted write: redo the host
        return False


def run(only: str | None, n_hosts: int | None) -> None:
    H = pd.read_parquet(OUT / "hosts.parquet")
    S = pd.read_parquet(OUT / "scenarios.parquet")
    if n_hosts:
        keep = list(H[H.kind == "synthetic"].groupby("periodic").head(n_hosts // 2 or 1).host) + \
            list(H[H.kind == "real"].host[:1])
        H = H[H.host.isin(keep)]
    for cfg in CONFIGS:
        if only and only not in cfg["name"]:
            continue
        d = RAW / "fc" / cfg["name"]
        d.mkdir(parents=True, exist_ok=True)
        todo = [h for h in H.itertuples() if not _fc_current(d / f"{h.host}.npz")]
        if not todo:
            continue
        partial = all((d / f"{h.host}.npz").exists() for h in todo)
        print(f"[{cfg['name']}] {len(todo)} hosts ...", flush=True)
        with ResourceMonitor(interval_s=0.2) as rm:
            model = build_model(cfg["model"])
            if cfg["model"].startswith("timestral"):
                model.batch_size = 32
                if cfg["mode"] == "roll":
                    model.enable_embeddings()
            ch_days = 0.0
            for i, h in enumerate(todo):
                t1 = time.time()
                sc = S[S.host == h.host]
                p = d / f"{h.host}.npz"
                keep = {}
                try:
                    old = dict(np.load(p)) if p.exists() else None
                except Exception:
                    old = None
                if old is not None:  # forecasts from before the hold-preserving injection: redo injected only
                    base = set(sc.sid[sc.kind.isin(["null", "real"])])
                    keep = {k: v for k, v in old.items() if k.split("|")[0] in base}
                    sc = sc[~sc.kind.isin(["null", "real"])]
                res = run_one(cfg, model, h, sc)
                tmp = p.with_name(p.stem + ".tmp.npz")  # atomic: an interrupted run never leaves a broken file
                np.savez(tmp, **keep, **res, **{INJECT_KEY: np.array(INJECT_VERSION)})
                tmp.rename(p)
                days = sum((PRE_D + POST_D) if k in ("null", "real") else POST_D for k in sc.kind)
                ch_days += days
                print(f"  {h.host} ({i + 1}/{len(todo)}): {len(sc)} scenarios, {days} ch-days, "
                      f"{time.time() - t1:.0f} s", flush=True)
        r = rm.result
        rec = {"config": cfg["name"], **cfg, "partial": partial, "hosts": len(todo), "channel_days": ch_days, "wall_s": r.wall_s,
               "cpu_s": r.cpu_s, "peak_rss_mb": r.peak_rss_mb, "cpu_s_per_channel_day": r.cpu_s / max(ch_days, 1e-9)}
        with open(OUT / "runs.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"  {r.wall_s:.0f} s wall, {rec['cpu_s_per_channel_day']:.2f} CPU s per channel-day, "
              f"peak {r.peak_rss_mb:.0f} MB", flush=True)


# ---------------------------------------------------------------- score

def _agg_series(h, s, t, x, st, res: str):
    y = scenario_series(h, s, t, x, st)
    if RES[res] == 0:
        return t, y, None
    bidx, mean, std, _ = aggregate(t, y, RES[res])
    return (bidx + 1) * float(RES[res]), mean, std


def _composite(fc: dict, sid_null: str, sid: str, t0: float, key_t: str, key_v: str):
    """Null forecasts before t0 + scenario forecasts from t0 (injected scenarios)."""
    tn, vn = fc[f"{sid_null}|{key_t}"], fc[f"{sid_null}|{key_v}"]
    if sid == sid_null:
        return tn, vn
    ts, vs = fc[f"{sid}|{key_t}"], fc[f"{sid}|{key_v}"]
    keep = tn < t0
    return np.concatenate([tn[keep], ts[ts >= t0]]), np.concatenate([vn[keep], vs[ts >= t0]])


def detector_streams(det: dict, H: pd.DataFrame, S: pd.DataFrame) -> dict:
    """sid -> (times, increments (n, K)) for one detector."""
    out = {}
    for h in H.itertuples():
        t, x, st = load_host(h)
        sc = S[S.host == h.host]
        sid_base = f"{h.host}-real" if h.kind == "real" else f"{h.host}-null"
        fc = None
        if det["type"] != "ref":
            p = RAW / "fc" / det["config"] / f"{h.host}.npz"
            if not p.exists():
                return {}
            fc = dict(np.load(p))
        for s in sc.itertuples():
            tb, y, ystd = _agg_series(h, s, t, x, st, det["res"])
            if det["type"] == "ref":
                z1 = standardise(tb, y)
                inc = [increments(z1)]
                if ystd is not None:
                    z2 = standardise(tb, np.log(ystd + 1e-12 + 1e-6 * h.sigma))
                    inc.append(increments(z2, ("up", "down")))
                tt, inc = tb, np.concatenate(inc, -1)
            elif det["type"] == "res":
                tt, q = _composite(fc, sid_base, s.sid, h.t0, "t", "q")
                yy = np.interp(tt, tb, y) if RES[det["res"]] else y[np.searchsorted(tb, tt)]
                r = residual_z(yy, q[:, 1], q[:, 2], q[:, 3])
                inc = increments(standardise(tt, r))
            elif det["type"] == "emb":
                tt, E = _composite(fc, sid_base, s.sid, h.t0, "et", "e")
                inc = increments(embedding_scores(tt, E), ("pos",))
            elif det["type"] == "lag":
                ot, F = _composite(fc, sid_base, s.sid, h.t0, "ot", "F")
                bin_s = RES[det["res"]]
                L = int(det["lag_d"] * DAY // bin_s)
                tt = tb[tb >= h.t0 - PRE_D * DAY + DAY]
                yy = y[tb >= h.t0 - PRE_D * DAY + DAY]
                bin_start = tt - bin_s
                k = np.searchsorted(ot, bin_start - L * bin_s, "right") - 1
                lead = np.round((bin_start - ot[np.maximum(k, 0)]) / bin_s).astype(int)
                ok = (k >= 0) & (lead >= 0) & (lead < F.shape[1])
                q = np.full((len(tt), 5), np.nan)
                q[ok] = F[k[ok], lead[ok]]
                r = residual_z(yy, q[:, 1], q[:, 2], q[:, 3])
                inc = increments(standardise(tt, r))
            out[s.sid] = (tt, inc)
    return out


def detectors() -> list[dict]:
    dets = [{"name": f"ref-{r}", "type": "ref", "res": r, "config": None} for r in ("1min", "5min", "1h")]
    for c in CONFIGS:
        if c["mode"] == "roll":
            dets.append({"name": f"{c['name']}:res", "type": "res", "res": c["res"], "config": c["name"]})
            if c["model"].startswith("timestral"):
                dets.append({"name": f"{c['name']}:emb", "type": "emb", "res": c["res"], "config": c["name"]})
        else:
            for L in (1, 7):
                dets.append({"name": f"{c['name']}:{L}d", "type": "lag", "res": c["res"], "config": c["name"],
                             "lag_d": L})
    return dets


THRESHOLDS = np.geomspace(2.0, 1e5, 56)


CALIB_D = (NULL_MON_D, WARM_D)  # per-channel calibration window: [t0 - 27 d, t0 - 1 d), nominal past only


def _pack(items):
    """Stack (tsel, inc) segments into a zero-padded (S, T, K) array."""
    n = max(len(tt) for tt, _ in items)
    K = items[0][1].shape[1]
    inc = np.zeros((len(items), max(n, 1), K), np.float32)
    for i, (_, ic) in enumerate(items):
        inc[i, : len(ic)] = ic
    return inc


def score_detector(det: dict, H: pd.DataFrame, S: pd.DataFrame):
    """CUSUM alarms for one detector over the whole threshold grid.

    Every channel calibrates its own threshold on its nominal past, as it would in production:
      calib window  [t0 - 27 d, t0 - 1 d)  null/real streams: alarms per threshold
      monitor       [t0 - 1 d, t0 + 7 d)   fresh CUSUM; alarms counted from t0
    Null streams give the test-week false alarms, injected and real streams the delay after t0.
    """
    streams = detector_streams(det, H, S)
    if not streams:
        return None
    hmap = H.set_index("host")
    sidx = S.set_index("sid")
    cal, mon = [], []
    for sid, (tt, inc) in streams.items():
        s = sidx.loc[sid]
        h = hmap.loc[s.host]
        if s.kind in ("null", "real"):
            sel = (tt >= h.t0 - CALIB_D[0] * DAY) & (tt < h.t0 - CALIB_D[1] * DAY)
            cal.append((sid, h, tt[sel], inc[sel]))
        sel = tt >= h.t0 - WARM_D * DAY
        mon.append((sid, s.kind, h, tt[sel], inc[sel]))
    rows_cal, rows_mon = [], []
    if cal:
        n_alarm, _ = cusum_batch(_pack([(c[2], c[3]) for c in cal]), THRESHOLDS, np.zeros(len(cal), np.int64))
        for i, (sid, h, tsel, _) in enumerate(cal):
            days = float(CALIB_D[0] - CALIB_D[1])
            for j in range(len(THRESHOLDS)):
                rows_cal.append({"detector": det["name"], "sid": sid, "host": h.name, "j": j,
                                 "alarms": int(n_alarm[i, j]), "days": float(days)})
    onset = np.array([np.searchsorted(m[3], m[2].t0) for m in mon], np.int64)
    n_alarm, first = cusum_batch(_pack([(m[3], m[4]) for m in mon]), THRESHOLDS, np.zeros(len(mon), np.int64),
                                 onset, count_from=onset)
    for i, (sid, kind, h, tsel, _) in enumerate(mon):
        days = (tsel[-1] - h.t0) / DAY if len(tsel) else 0.0
        for j in range(len(THRESHOLDS)):
            f = first[i, j]
            rows_mon.append({"detector": det["name"], "sid": sid, "host": h.name, "kind": kind, "j": j,
                             "alarms": int(n_alarm[i, j]), "days": float(days),
                             "delay_s": float(tsel[f] - h.t0) if f >= 0 else np.nan})
    return rows_cal, rows_mon


def _score_one(det: dict) -> str:
    p = RAW / "score" / f"{det['name'].replace(':', '__')}.parquet"
    if p.exists():
        return f"cached {det['name']}"
    t1 = time.time()
    H = pd.read_parquet(OUT / "hosts.parquet")
    S = pd.read_parquet(OUT / "scenarios.parquet")
    r = score_detector(det, H, S)
    if r is None:
        return f"skip {det['name']} (no forecasts)"
    df = pd.concat([pd.DataFrame(r[0]).assign(window="calib"), pd.DataFrame(r[1]).assign(window="monitor")])
    tmp = p.with_suffix(".tmp")
    df.to_parquet(tmp)
    tmp.rename(p)
    return f"scored {det['name']} in {time.time() - t1:.0f} s"


def score(names: list[str] | None, workers: int = 4) -> None:
    from concurrent.futures import ProcessPoolExecutor, as_completed
    (RAW / "score").mkdir(parents=True, exist_ok=True)
    dets = [d for d in detectors() if not names or d["name"] in names]
    # longest first (native and 1-min streams), so the pool stays busy
    dets.sort(key=lambda d: RES[d["res"]])
    with ProcessPoolExecutor(workers) as ex:
        for fut in as_completed([ex.submit(_score_one, d) for d in dets]):
            print(fut.result(), flush=True)
    parts = [pd.read_parquet(p) for p in sorted((RAW / "score").glob("*.parquet"))]
    A = pd.concat(parts, ignore_index=True)
    A[A.window == "calib"].drop(columns=["window", "kind", "delay_s"]).to_parquet(OUT / "calib_alarms.parquet")
    A[A.window == "monitor"].drop(columns=["window"]).to_parquet(OUT / "monitor.parquet")
    H = pd.read_parquet(OUT / "hosts.parquet")
    S = pd.read_parquet(OUT / "scenarios.parquet")
    prognostics(H, S)


def prognostics(H: pd.DataFrame, S: pd.DataFrame) -> None:
    """Ramps: lead time to the reference limit and accuracy of the predicted crossing time."""
    rows = []
    hmap = H.set_index("host")
    for s in S[S.kind == "ramp"].itertuples():
        h = hmap.loc[s.host]
        hh = H[H.host == s.host].iloc[0]
        t, x, st = load_host(hh)
        tb, y, _ = _agg_series(hh, s, t, x, st, "1h")
        ref = (tb > h.t0 - 29 * DAY) & (tb <= h.t0 - DAY) & np.isfinite(y)
        limit = np.percentile(y[ref], 99.9 if s.sign > 0 else 0.1)
        tc = crossing_time(tb, y, limit, s.sign, h.t0)
        base = {"sid": s.sid, "host": s.host, "mag": s.mag, "limit": limit, "t_cross": tc,
                "cross_h": (tc - h.t0) / 3600 if np.isfinite(tc) else np.nan}
        if not np.isfinite(tc):
            rows.append({**base, "method": "none"})
            continue
        origins = np.arange(np.ceil((h.t0 + DAY) / DAY) * DAY, tc, DAY)
        methods = {}
        for cname in ("5M-1h-lag", "28M-1h-lag"):
            p = RAW / "fc" / cname / f"{s.host}.npz"
            if not p.exists():
                continue
            fc = dict(np.load(p))
            ot, F = _composite(fc, f"{s.host}-null", s.sid, h.t0, "ot", "F")
            preds = []
            for o in origins:
                k = np.searchsorted(ot, o)
                if k >= len(ot) or ot[k] != o:
                    preds.append(np.nan)
                    continue
                med = F[k, :, 2]
                hit = np.flatnonzero(s.sign * (med - limit) > 0)
                preds.append(o + (hit[0] + 1) * 3600.0 if hit.size else np.nan)
            methods[cname] = preds
        lin = []
        for o in origins:
            w = (tb > o - 3 * DAY) & (tb <= o)
            lin.append(theil_sen_crossing(tb[w], y[w], limit, s.sign))
        methods["theil-sen-3d"] = lin
        for name, preds in methods.items():
            preds = np.asarray(preds, float)
            true_rul = (tc - origins) / 3600
            pred_rul = (preds - origins) / 3600
            ok = alpha_lambda(pred_rul, true_rul)
            # prognostic horizon: time before crossing from which every later prediction is within alpha
            ph = np.nan
            for i in range(len(origins)):
                if ok[i:].all():
                    ph = true_rul[i]
                    break
            lam = np.argmin(np.abs(origins - (h.t0 + 0.5 * (tc - h.t0)))) if len(origins) else None
            rows.append({**base, "method": name, "n_origins": len(origins),
                         "alpha_lambda_05": bool(ok[lam]) if lam is not None else np.nan,
                         "prognostic_horizon_h": ph,
                         "median_abs_err_h": float(np.nanmedian(np.abs(pred_rul - true_rul))) if len(origins) else np.nan})
    pd.DataFrame(rows).to_parquet(OUT / "prognostics.parquet")


# ---------------------------------------------------------------- report

FA_TARGETS = {"1/30d": 1 / 30, "1/100d": 1 / 100}
K_MAX = 24  # margin steps above each channel's base threshold (x1.22 per step)


def monitor_table() -> pd.DataFrame:
    """Monitor rows with kk = threshold index relative to the channel's own base threshold.

    base = smallest grid threshold that stays silent over the channel's 26 nominal calibration
    days. Channels with no silent threshold in the grid are muted (never alarm).
    """
    C = pd.read_parquet(OUT / "calib_alarms.parquet")
    base = C[C.alarms == 0].groupby(["detector", "host"]).j.min().rename("base").reset_index()
    M = pd.read_parquet(OUT / "monitor.parquet").merge(base, on=["detector", "host"], how="inner")
    M["kk"] = M.j - M.base
    return M[M.kk.between(0, K_MAX)]


def _fa_curve(M: pd.DataFrame, S: pd.DataFrame, H: pd.DataFrame) -> pd.DataFrame:
    """False alarms per channel-day in the null test week, by detector, margin and host split."""
    split = H.set_index("host").split
    nulls = S[S.kind == "null"][["sid", "host"]].assign(split=lambda d: d.host.map(split))
    days = 7.0
    n = nulls.groupby("split").size()
    a = M[M.kind == "null"].assign(split=lambda d: d.host.map(split)).groupby(["detector", "kk", "split"]).alarms.sum()
    a = a.unstack("split").reindex(columns=n.index).fillna(0)
    return (a / (n * days)).reset_index()


def operating_points(M: pd.DataFrame, S: pd.DataFrame, H: pd.DataFrame) -> pd.DataFrame:
    """Per detector and FA target: smallest margin whose calibration-host FA rate <= target."""
    fa = _fa_curve(M, S, H)
    rows = []
    for det, d in fa.groupby("detector"):
        d = d.set_index("kk").reindex(range(K_MAX + 1)).fillna(0).sort_index()
        for lab, target in FA_TARGETS.items():
            ok = d[d.calib <= target]
            if ok.empty:
                continue
            k = int(ok.index[0])
            rows.append({"detector": det, "target": lab, "k": k, "fa_calib": d.calib[k], "fa_test": d.test[k]})
    return pd.DataFrame(rows)


def detection_rates(M: pd.DataFrame, S: pd.DataFrame, det: str, k: int, kinds=None, hosts=None) -> pd.DataFrame:
    """Detection within 24 h / 7 d and median delay per (kind, mag); muted channels count as missed."""
    inj = S[S.kind.isin(kinds or list(CHANGES))]
    if hosts is not None:
        inj = inj[inj.host.isin(hosts)]
    m = M[(M.detector == det) & (M.kk == k)]
    # paired attribution: an alarm counts only if it comes before the null twin's first alarm
    # (same channel, same threshold, identical data before t0); coincident nominal alarms are not detections
    twin = m[m.kind == "null"].set_index("host").delay_s.rename("null_delay_s")
    d = inj[["sid", "host", "kind", "mag"]].merge(m[["sid", "delay_s"]], on="sid", how="left")
    d["null_delay_s"] = d.host.map(twin)
    d.loc[d.delay_s >= d.null_delay_s, "delay_s"] = np.nan
    dh = d.delay_s / 3600
    d = d.assign(d24=dh <= 24, d7=dh.notna(), dh=dh)
    return d.groupby(["kind", "mag"]).agg(n=("sid", "size"), p_24h=("d24", "mean"), p_7d=("d7", "mean"),
                                         median_delay_h=("dh", "median")).reset_index()


def nominal_wander(H: pd.DataFrame) -> pd.DataFrame:
    """How far nominal 1-h means stray from the lagged 7-day reference, in units of the host sigma."""
    from tsbench.changepoint import daily_reference
    rows = []
    for h in H[H.kind == "synthetic"].itertuples():
        t, x, _ = load_host(h)
        bidx, mean, _, _ = aggregate(t, x.astype(np.float64), 3600)
        tb = (bidx + 1) * 3600.0
        m, _ = daily_reference(tb, mean)
        r = (mean - m)[(tb < h.t0) & np.isfinite(m)]
        w = 1.4826 * np.nanmedian(np.abs(r - np.nanmedian(r)))
        rows.append({"host": h.host, "channel": h.channel, "periodic": h.periodic, "wander_sigma": w / h.sigma})
    return pd.DataFrame(rows)


def md(df: pd.DataFrame, index: bool = True) -> str:
    """Markdown table without extra dependencies (flattens MultiIndex columns)."""
    d = df.reset_index() if index else df
    cols = [" ".join(str(c) for c in col if str(c) != "") if isinstance(col, tuple) else str(col) for col in d.columns]

    def f(v):
        if isinstance(v, float):
            return "" if np.isnan(v) else f"{v:g}"
        return str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(f(v) for v in row) + " |" for row in d.itertuples(index=False)]
    return "\n".join(lines)


FAMILIES = [  # label, colour (reference palette), membership test
    ("Classical CUSUM (no model)", "#555555", lambda d: d.startswith("ref-")),
    ("Climatology residual", "#9c9c9c", lambda d: d.startswith("clim-")),
    ("Timestral residual", "#257de0", lambda d: d.endswith(":res") and not d.startswith("clim-")),
    ("Timestral lagged forecast", "#f47230", lambda d: "-lag:" in d),
    ("Timestral embedding drift", "#00b894", lambda d: d.endswith(":emb")),
]


def best_per_family(R: pd.DataFrame, target: str = "1/30d") -> dict:
    """Detector with the highest mean 7-day detection probability in each family."""
    m = R[R.target == target].groupby("detector").p_7d.mean()
    out = {}
    for lab, col, test in FAMILIES:
        cand = m[[test(d) for d in m.index]]
        if len(cand):
            out[lab] = (cand.idxmax(), col)
    return out


def figures(R: pd.DataFrame, M: pd.DataFrame, S: pd.DataFrame, H: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid, axis = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": axis, "axes.labelcolor": ink2, "xtick.color": ink2, "ytick.color": ink2,
        "axes.grid": True, "grid.color": grid, "grid.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": ink,
        "lines.linewidth": 2, "lines.markersize": 6, "figure.dpi": 130, "savefig.bbox": "tight",
    })
    fig_dir = OUT / "figures"
    fig_dir.mkdir(exist_ok=True)
    best = best_per_family(R)
    units = {"ramp": "sigma per day", "level": "sigma", "variance": "x spread", "amplitude": "x seasonal amp.",
             "period": "relative period", "phase": "fraction of period"}
    kinds = [k for k in CHANGES if k in set(R.kind)]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharey=True)
    for ax, kind in zip(axes.flat, kinds):
        mags = CHANGES[kind]
        for lab, (det, col) in best.items():
            d = R[(R.target == "1/30d") & (R.detector == det) & (R.kind == kind)].set_index("mag").reindex(mags)
            ax.plot(range(len(mags)), d.p_7d, "o-", color=col, label=f"{lab} ({det})")
        ax.set_xticks(range(len(mags)), [f"{m:g}" for m in mags])
        ax.set_title(kind)
        ax.set_xlabel(units[kind])
        ax.set_ylim(-0.03, 1.03)
    for ax in axes[:, 0]:
        ax.set_ylabel("detected within 7 days")
    for ax in axes.flat[len(kinds):]:
        ax.axis("off")
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.suptitle("Subtle changes detected within 7 days, at 1 false alarm per 30 channel-days", fontweight="bold",
                 color=ink)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(fig_dir / "detection_by_magnitude.png")
    plt.close(fig)

    # detection probability vs false-alarm rate (margin sweep), three representative subtle changes
    fa = _fa_curve(M, S, H)
    cases = [("level", 0.5), ("ramp", 0.5), ("variance", 1.5)]
    fig, axes = plt.subplots(1, len(cases), figsize=(11, 3.4), sharey=True)
    for ax, (kind, mag) in zip(axes, cases):
        for lab, (det, col) in best.items():
            pts = []
            for k in range(K_MAX + 1):
                f = fa[(fa.detector == det) & (fa.kk == k)]
                r = detection_rates(M, S, det, k, [kind])
                r = r[r.mag == mag]
                if len(f) and len(r) and f.calib.iloc[0] > 0:
                    pts.append((f.calib.iloc[0], r.p_7d.iloc[0]))
            if pts:
                x, y = zip(*sorted(pts))
                ax.plot(x, y, "-", color=col, label=lab)
        ax.axvline(1 / 30, color=axis, lw=1, ls="--")
        ax.set_xscale("log")
        ax.set_title(f"{kind} {mag:g}")
        ax.set_xlabel("false alarms per channel-day (calibration nulls)")
    axes[0].set_ylabel("detected within 7 days")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "detection_vs_false_alarms.png")
    plt.close(fig)


def report() -> None:
    S = pd.read_parquet(OUT / "scenarios.parquet")
    H = pd.read_parquet(OUT / "hosts.parquet")
    M = monitor_table()
    op = operating_points(M, S, H)
    lines = ["# E4: subtle-change detection (predictive maintenance)\n"]
    lines.append(f"{(H.kind == 'synthetic').sum()} synthetic hosts ({H[H.kind == 'synthetic'].periodic.sum()} periodic), "
                 f"{(S.kind.isin(list(CHANGES))).sum()} injected scenarios, {(H.kind == 'real').sum()} real-case channels.\n")
    lines.append("Thresholds: each channel takes the smallest CUSUM threshold that stays silent over its own 26 nominal "
                 "days before monitoring; one margin k (x1.22 per step) per detector is fitted on the calibration hosts' "
                 "null test week. A detection counts only if it precedes the first alarm of the scenario's null twin "
                 "(same channel and threshold, identical data before onset). FA = alarms per channel-day in the null test week (calib: 20 hosts, test: 20 hosts, "
                 "140 channel-days each, so 1/100d is resolved only to about one alarm).\n")
    W = nominal_wander(H)
    W.to_parquet(OUT / "wander.parquet")
    lines.append("Nominal wander of 1-h means around the lagged 7-day reference, in host sigma (median [IQR]): "
                 + "; ".join(f"{'periodic' if p else 'other'} {g.wander_sigma.median():.2f} "
                             f"[{g.wander_sigma.quantile(.25):.2f}, {g.wander_sigma.quantile(.75):.2f}]"
                             for p, g in W.groupby("periodic")) + "\n")
    lines.append("## Operating points\n")
    lines.append(md(op.round(4), index=False))
    out_rows = []
    for o in op.itertuples():
        r = detection_rates(M, S, o.detector, o.k)
        out_rows.append(r.assign(detector=o.detector, target=o.target))
    R = pd.concat(out_rows, ignore_index=True)
    R.to_parquet(OUT / "detection.parquet")
    figures(R, M, S, H)
    lines.append("\nBest detector per family (mean 7-day detection at FA 1/30d): " +
                 "; ".join(f"{k}: `{v[0]}`" for k, v in best_per_family(R).items()) + "\n")
    for lab in FA_TARGETS:
        lines.append(f"\n## Detection probability within 7 days at FA {lab}\n")
        x = R[R.target == lab].pivot_table(index="detector", columns=["kind", "mag"], values="p_7d")
        lines.append(md(x.round(2)))
        if lab == "1/30d":
            steady = set(W.host[W.wander_sigma <= 1.0])
            lines.append(f"\n## Detection within 7 days at FA 1/30d, by channel behaviour\n")
            lines.append(f"steady: nominal wander <= 1 sigma ({len(steady)} hosts); wandering: > 1 sigma "
                         f"({len(W) - len(steady)} hosts: sawtooth trends, quantised steps, counters)\n")
            rows = []
            for o in op[op.target == lab].itertuples():
                for gname, hs in (("steady", steady), ("wandering", set(W.host) - steady)):
                    r = detection_rates(M, S, o.detector, o.k, hosts=hs)
                    rows.append(r.assign(detector=o.detector, group=gname))
            G = pd.concat(rows, ignore_index=True)
            G.to_parquet(OUT / "detection_by_behaviour.parquet")
            lines.append(md(G.pivot_table(index=["group", "detector"], columns=["kind", "mag"], values="p_7d").round(2)))
        lines.append(f"\n## Detection probability within 24 h at FA {lab}\n")
        x = R[R.target == lab].pivot_table(index="detector", columns=["kind", "mag"], values="p_24h")
        lines.append(md(x.round(2)))
        lines.append(f"\n## Minimum detectable magnitude (>= 80 % within 7 d) at FA {lab}\n")
        mdm = (R[(R.target == lab) & (R.p_7d >= 0.8)].groupby(["detector", "kind"]).mag.min().unstack())
        lines.append(md(mdm))
        lines.append(f"\n## Median delay (h) at FA {lab}\n")
        x = R[R.target == lab].pivot_table(index="detector", columns=["kind", "mag"], values="median_delay_h")
        lines.append(md(x.round(1)))
    # real cases: each channel calibrated on its own 26 days before the labelled start
    hr = H.set_index("host")
    rr = []
    for o in op[op.target == "1/30d"].itertuples():
        d = M[(M.detector == o.detector) & (M.kk == o.k) & (M.kind == "real")]
        allr = S[S.kind == "real"][["sid", "host"]].assign(real_id=lambda x: x.host.map(hr.real_id))
        d = allr.merge(d[["sid", "delay_s"]], on="sid", how="left")
        for rid, g in d.groupby("real_id"):
            dh = g.delay_s / 3600
            rr.append({"detector": o.detector, "real_id": rid, "channels": len(g), "detected": int(dh.notna().sum()),
                       "within_24h": int((dh <= 24).sum()), "median_delay_h": float(dh.median()),
                       "first_delay_h": float(dh.min())})
    lines.append("\n## Real slow anomalies at FA 1/30d (delay from the labelled start)\n")
    lines.append(md(pd.DataFrame(rr).round(2), index=False))
    pr = pd.read_parquet(OUT / "prognostics.parquet")
    lines.append("\n## Prognostics on ramps (1-h resolution, reference p99.9 limit)\n")
    pg = pr[pr.method != "none"].groupby(["method", "mag"]).agg(
        n=("sid", "size"), cross_h=("cross_h", "median"), alpha_lambda=("alpha_lambda_05", "mean"),
        ph_h=("prognostic_horizon_h", "median"), abs_err_h=("median_abs_err_h", "median")).reset_index()
    lines.append(md(pg.round(2), index=False))
    runs = [r for r in (json.loads(line) for line in open(OUT / "runs.jsonl")) if not r.get("partial")]
    lines.append("\n## Cost\n")
    lines.append(md(pd.DataFrame(runs)[["config", "hosts", "channel_days", "wall_s", "cpu_s_per_channel_day",
                                        "peak_rss_mb"]].round(2), index=False))
    (OUT / "tables.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT / 'tables.md'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run", "score", "report"])
    ap.add_argument("--periodic", type=int, default=20)
    ap.add_argument("--other", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only")
    ap.add_argument("--hosts", type=int, help="smoke test: only this many synthetic hosts (+1 real)")
    ap.add_argument("--names", nargs="+")
    ap.add_argument("--workers", type=int, default=4, help="score: parallel detector processes")
    ap.add_argument("--max-real", type=int, help="smoke test: at most this many channels per real anomaly")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "build":
        build(a.periodic, a.other, a.seed, a.max_real)
    elif a.cmd == "run":
        run(a.only, a.hosts)
    elif a.cmd == "score":
        score(a.names, a.workers)
    else:
        report()


if __name__ == "__main__":
    main()
