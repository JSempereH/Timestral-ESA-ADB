"""E4 baselines: non-Timestral detectors scored with the same E4 pipeline.

Every detector turns one scenario series into a score stream, then goes through the same per-channel
CUSUM calibration, paired attribution and false-alarm accounting as the Timestral detectors
(`bench_change.score_detector`), so the tables are directly comparable.

Detectors (all online and unsupervised, 1-h bins unless noted; each host is one channel):
    pca-w{B}-r{R}   PCA monitoring (Hotelling T^2 + SPE) of the last 24 hourly values, bank = last B days,
                    refitted every R days (R=1: daily sliding refit; lag 1 day). Anchored at t0 - 27 d.
    pca-fixed{B}    same, fitted once on the B days before t0 - 27 d and never refitted (train-size study).
    pca-w7-r1:5min  same at 5-min bins (window 48 = 4 h).
    mp-m24          left matrix profile (stumpy.stumpi, m = 24 h): discord distance to the channel's own past.
    hst / loda      PySAD streaming Half-Space Trees / LODA on 12 standardised hourly values.

Install (not in the lock: pysad needs Python >= 3.11 and the project allows 3.10):
    uv pip install --python .venv/bin/python stumpy pysad chronos-forecasting

Usage:
    python scripts/bench_change_baselines.py run [--workers 3] [--smoke]
    python scripts/bench_change_baselines.py status
    python scripts/bench_change_baselines.py report
Progress: results/change/baselines/progress.json (and baselines.log); `run` is resumable per detector.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one core per worker: the E4 scoring runs alongside

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_change as bc  # noqa: E402
from tsbench.changepoint import DAY, increments, standardise  # noqa: E402

BOUT = bc.OUT / "baselines"
BRAW = BOUT / "raw"
H_RES = "1h"
W_PCA = 24     # hourly window length for PCA
ANCHOR_D = 27  # scores start at t0 - 27 d (start of the per-channel calibration window)

DETS = (
    [{"name": f"base-pca-w{b}-r{r}:1h", "kind": "pca", "res": "1h", "bank": b, "refit": r} for b, r in
     ((7, 1), (7, 7), (14, 7), (26, 7))] +
    [{"name": f"base-pca-fixed{b}:1h", "kind": "pca", "res": "1h", "bank": b, "refit": 10_000} for b in (7, 14, 26, 60)] +
    [{"name": "base-ar-short-fixed26:1h", "kind": "ar", "res": "1h", "bank": 26, "lags": [1, 2, 3, 24, 48]},
     {"name": "base-ar-day-fixed26:1h", "kind": "ar", "res": "1h", "bank": 26, "lags": [24, 48, 72, 168]},
     {"name": "base-kf-q1e-2:1h", "kind": "kf", "res": "1h", "bank": 26, "qr": 1e-2},
     {"name": "base-kf-q1e-3:1h", "kind": "kf", "res": "1h", "bank": 26, "qr": 1e-3},
     {"name": "base-kf-q1e-4:1h", "kind": "kf", "res": "1h", "bank": 26, "qr": 1e-4}] +
    [{"name": "base-pca-w7-r1:5min", "kind": "pca", "res": "5min", "bank": 7, "refit": 1},
     {"name": "base-mp-m24:1h", "kind": "mp", "res": "1h"},
     {"name": "base-hst:1h", "kind": "hst", "res": "1h"},
     {"name": "base-loda:1h", "kind": "loda", "res": "1h"}]
)


# ---------------------------------------------------------------- score streams

def _ffill(y: np.ndarray) -> np.ndarray:
    y = y.copy()
    ok = np.isfinite(y)
    if not ok.any():
        return np.zeros_like(y)
    idx = np.where(ok, np.arange(len(y)), 0)
    np.maximum.accumulate(idx, out=idx)
    y = y[idx]
    y[: np.argmax(ok)] = y[np.argmax(ok)]
    return y


def windows(y: np.ndarray, w: int) -> np.ndarray:
    """(n, w) matrix of the last w values at every step; NaN rows until w values exist."""
    n = len(y)
    E = np.full((n, w), np.nan)
    for j in range(w):
        E[j:, w - 1 - j] = y[: n - j]
    return E


def pca_scores(t: np.ndarray, E: np.ndarray, anchor_day: int, bank_d: int, refit_d: int, lag_d: int = 1,
               min_n: int = 12, n_pc: int = 5) -> np.ndarray:
    """T^2 + SPE of each window against a PCA bank refitted every `refit_d` days (robust z, NaN before anchor)."""
    out = np.full(len(t), np.nan)
    ok = np.isfinite(E).all(1)
    day = np.floor(t / DAY).astype(np.int64)
    for d0 in range(anchor_day, int(day.max()) + 1, refit_d):
        cur = ok & (day >= d0) & (day < d0 + refit_d)
        bank = ok & (day >= d0 - lag_d - bank_d) & (day < d0 - lag_d)
        if not cur.any() or bank.sum() < min_n:
            continue
        B = E[bank].astype(np.float64)
        mu, sd = B.mean(0), B.std(0)
        sd[sd == 0] = 1.0
        Bz = (B - mu) / sd
        ev, U = np.linalg.eigh(Bz.T @ Bz)  # same spectrum as the SVD of Bz, on a (w, w) matrix
        o = np.argsort(ev)[::-1]
        sv, Vt = np.sqrt(np.maximum(ev[o], 0.0)), U[:, o].T
        k = min(n_pc, len(sv) - 1)
        V = Vt[:k]
        lam = np.maximum(sv[:k] ** 2 / (len(Bz) - 1), 1e-12)

        def parts(X):
            P = X @ V.T
            return (P * P / lam).sum(1), (X * X).sum(1) - (P * P).sum(1)

        t2b, speb = parts(Bz)
        t2x, spex = parts((E[cur].astype(np.float64) - mu) / sd)
        mt, ms = max(t2b.mean(), 1e-12), max(speb.mean(), 1e-12)
        db, dx = t2b / mt + speb / ms, t2x / mt + spex / ms
        m = np.median(db)
        s = 1.4826 * np.median(np.abs(db - m)) or (np.std(db) or 1.0)
        out[cur] = (dx - m) / s
    return out


def _left_profile(y: np.ndarray, start: int, m: int, sc: np.ndarray) -> np.ndarray:
    """Causal left matrix profile (z-normalised Euclidean distance to the nearest earlier subsequence).

    Subsequence ending at step i is compared with earlier ones outside the ceil(m/4) exclusion zone. Equals
    `stumpy.stumpi(...).left_P_` (checked in tests) but is one matrix product instead of one update per step.
    """
    seg = y[start:]
    n = len(seg)
    if n < 3 * m:
        return sc
    W = np.lib.stride_tricks.sliding_window_view(seg, m)  # (n - m + 1, m), row r ends at step start + r + m - 1
    mu, sd = W.mean(1, keepdims=True), W.std(1, keepdims=True)
    const = sd[:, 0] < 1e-9 * (1 + np.abs(mu[:, 0]))
    Wn = (W - mu) / np.where(const[:, None], 1.0, sd)
    Wn[const] = 0.0
    corr = (Wn @ Wn.T) / m
    d = np.sqrt(np.maximum(2 * m * (1 - corr), 0.0))
    d[const[:, None] & const[None, :]] = 0.0
    r = np.arange(len(W))
    d[r[None, :] >= r[:, None] - int(np.ceil(m / 4))] = np.inf  # stumpy's exclusion zone: |i - j| > ceil(m/4)
    left = d.min(1)
    left[~np.isfinite(left)] = np.nan
    sc[start + m - 1:start + m - 1 + len(W)] = left
    return sc


def _bank_mask(tb: np.ndarray, anchor_day: int, bank_d: int, lag_d: int = 1) -> np.ndarray:
    day = np.floor(tb / DAY).astype(np.int64)
    return (day >= anchor_day - lag_d - bank_d) & (day < anchor_day - lag_d)


def ar_scores(tb: np.ndarray, y: np.ndarray, anchor_day: int, bank_d: int, lags: list[int]) -> np.ndarray:
    """One-step residual of an AR model with fixed coefficients (intercept + the given lags, SARIMAX-like seasonal
    lags included), fitted by least squares on the bank only, z-scored by the bank residual scale."""
    n = len(y)
    X = np.column_stack([np.ones(n)] + [np.concatenate([np.full(l, np.nan), y[:-l]]) for l in lags])
    bank = _bank_mask(tb, anchor_day, bank_d) & np.isfinite(X).all(1)
    z = np.full(n, np.nan)
    if bank.sum() < 5 * X.shape[1]:
        return z
    beta, *_ = np.linalg.lstsq(X[bank], y[bank], rcond=None)
    res = y - X @ beta
    sc = 1.4826 * np.median(np.abs(res[bank] - np.median(res[bank]))) or (np.std(res[bank]) or 1.0)
    z = res / sc
    z[np.floor(tb / DAY) < anchor_day] = np.nan
    return z


def kf_scores(tb: np.ndarray, y: np.ndarray, anchor_day: int, bank_d: int, qr: float) -> np.ndarray:
    """Standardised innovations of a local-level Kalman filter on the series minus a fixed hour-of-day profile.

    Profile and observation noise r come from the bank; state noise q = qr * r (small qr = slow tracker, so a
    persistent change stays in the innovations longer). The filter runs over the whole series."""
    n = len(y)
    bank = _bank_mask(tb, anchor_day, bank_d)
    z = np.full(n, np.nan)
    if bank.sum() < 48:
        return z
    hod = ((tb // 3600) % 24).astype(int)
    prof = np.array([y[bank & (hod == h)].mean() if (bank & (hod == h)).any() else y[bank].mean() for h in range(24)])
    yd = y - prof[hod]
    r = max(0.5 * np.var(np.diff(yd[bank])), 1e-12)
    q = qr * r
    m, P = yd[0], 10 * r
    for t in range(n):
        Pp = P + q
        v = yd[t] - m
        F = Pp + r
        z[t] = v / np.sqrt(F)
        K = Pp / F
        m += K * v
        P = (1 - K) * Pp
    z[np.floor(tb / DAY) < anchor_day] = np.nan
    return z


def _stream_scores(kind: str, tb: np.ndarray, y: np.ndarray, t0: float) -> np.ndarray:
    """Online per-step anomaly scores for the streaming detectors (warm start at t0 - 60 d)."""
    n = len(tb)
    sc = np.full(n, np.nan)
    start = int(np.searchsorted(tb, t0 - 60 * DAY))
    yf = _ffill(y)
    if kind == "mp":
        return _left_profile(yf, start, 24, sc)
    z = np.clip(standardise(tb, yf), -6, 6)
    E = windows(z, 12)
    if kind == "hst":
        from pysad.models import HalfSpaceTrees
        model = HalfSpaceTrees(feature_mins=[-6.0] * 12, feature_maxes=[6.0] * 12, window_size=250, num_trees=25,
                               max_depth=10, random_state=0)
    else:
        from pysad.models import LODA
        model = LODA(num_bins=10, num_random_cuts=100, window_size=256, random_state=0)
    for i in range(start, n):
        if not np.isfinite(E[i]).all():
            continue
        # PySAD convention: higher score = more anomalous
        sc[i] = float(model.fit_score_partial(E[i]))
    return sc


def detector_streams_base(det: dict, H: pd.DataFrame, S: pd.DataFrame) -> dict:
    out = {}
    for h in H.itertuples():
        t, x, st = bc.load_host(h)
        for s in S[S.host == h.host].itertuples():
            tb, y, _ = bc._agg_series(h, s, t, x, st, det["res"])
            if det["kind"] == "pca":
                w = W_PCA if det["res"] == "1h" else 48
                E = windows(_ffill(y), w)
                anchor = int(np.floor((h.t0 - ANCHOR_D * DAY) / DAY))
                z = pca_scores(tb, E, anchor, det["bank"], det["refit"])
                inc = increments(z, ("pos",))
            elif det["kind"] in ("ar", "kf"):
                anchor = int(np.floor((h.t0 - ANCHOR_D * DAY) / DAY))
                yf = _ffill(y)
                z = (ar_scores(tb, yf, anchor, det["bank"], det["lags"]) if det["kind"] == "ar"
                     else kf_scores(tb, yf, anchor, det["bank"], det["qr"]))
                inc = increments(z, ("up", "down", "spread"))
            else:
                raw = _stream_scores(det["kind"], tb, y, h.t0)
                inc = increments(standardise(tb, raw), ("pos",))
            out[s.sid] = (tb, inc)
    return out


_orig_streams = bc.detector_streams
bc.detector_streams = lambda det, H, S: detector_streams_base(det, H, S) if det.get("kind") else _orig_streams(det, H, S)


# ---------------------------------------------------------------- run / status

def _log(msg: str) -> None:
    with open(BOUT / "baselines.log", "a") as f:
        f.write(f"{time.strftime('%F %T')} {msg}\n")
    print(msg, flush=True)


def _progress(state: dict) -> None:
    tmp = BOUT / "progress.tmp"
    tmp.write_text(json.dumps(state, indent=1))
    tmp.rename(BOUT / "progress.json")


def _score_one(det: dict, smoke: bool) -> str:
    p = BRAW / f"{det['name'].replace(':', '__')}.parquet"
    if p.exists():
        return f"cached {det['name']}"
    t1 = time.time()
    H = pd.read_parquet(bc.OUT / "hosts.parquet")
    S = pd.read_parquet(bc.OUT / "scenarios.parquet")
    if smoke:
        keep = list(H[H.kind == "synthetic"].host[:3]) + list(H[H.kind == "real"].host[:1])
        H, S = H[H.host.isin(keep)], S[S.host.isin(keep)]
    r = bc.score_detector(det, H, S)
    df = pd.concat([pd.DataFrame(r[0]).assign(window="calib"), pd.DataFrame(r[1]).assign(window="monitor")])
    tmp = p.with_suffix(".tmp")
    df.to_parquet(tmp)
    tmp.rename(p)
    return f"scored {det['name']} in {time.time() - t1:.0f} s"


def run(workers: int, only: list[str] | None, smoke: bool) -> None:
    from concurrent.futures import ProcessPoolExecutor, as_completed
    global BOUT, BRAW
    if smoke:
        BOUT, BRAW = bc.OUT / "baselines_smoke", bc.OUT / "baselines_smoke" / "raw"
    BRAW.mkdir(parents=True, exist_ok=True)
    dets = [d for d in DETS if not only or any(o in d["name"] for o in only)]
    t0 = time.time()
    done, results = 0, []
    state = {"total": len(dets), "done": 0, "started": time.strftime("%F %T"), "finished": None, "running": [d["name"] for d in dets],
             "last": None, "elapsed_s": 0}
    _progress(state)
    _log(f"start {len(dets)} detectors, {workers} workers")
    with ProcessPoolExecutor(workers) as ex:
        futs = {ex.submit(_score_one, d, smoke): d["name"] for d in dets}
        for fut in as_completed(futs):
            name = futs[fut]
            try:
                msg = fut.result()
            except Exception as e:  # keep going: report the failure in the progress file
                msg = f"FAILED {name}: {type(e).__name__}: {e}"
            done += 1
            state["running"].remove(name)
            state.update(done=done, last=msg, elapsed_s=round(time.time() - t0))
            _progress(state)
            _log(f"[{done}/{len(dets)}] {msg}")
    state["finished"] = time.strftime("%F %T")
    _progress(state)
    _log("finished")


def status() -> None:
    p = BOUT / "progress.json"
    if not p.exists():
        print("no baselines run yet")
        return
    s = json.loads(p.read_text())
    eta = ""
    if s["done"] and not s["finished"]:
        eta = f", ETA ~{s['elapsed_s'] / s['done'] * (s['total'] - s['done']) / 60:.0f} min (rough)"
    print(f"{s['done']}/{s['total']} detectors done in {s['elapsed_s'] / 60:.0f} min{eta}; finished={s['finished']}")
    print("last:", s["last"])
    print("running/pending:", ", ".join(s["running"]) or "-")
    print("raw files:", len(list(BRAW.glob('*.parquet'))))


# ---------------------------------------------------------------- report

COMPARE = ["ref-1h", "ref-5min", "clim-1h:res", "clim-5min:res", "5M-1h:res", "5M-5min:res", "28M-1h:res",
           "28M-5min:res", "5M-5min:emb", "28M-5min:emb"]


def report() -> None:
    S = pd.read_parquet(bc.OUT / "scenarios.parquet")
    H = pd.read_parquet(bc.OUT / "hosts.parquet")
    parts = [pd.read_parquet(p) for p in sorted(BRAW.glob("*.parquet"))]
    if not parts:
        raise SystemExit("no baseline results yet")
    A = pd.concat(parts, ignore_index=True)
    C = [A[A.window == "calib"].drop(columns=["window", "kind", "delay_s"])]
    Mo = [A[A.window == "monitor"].drop(columns=["window"])]
    have_main = (bc.OUT / "monitor.parquet").exists()
    if have_main:
        C.append(pd.read_parquet(bc.OUT / "calib_alarms.parquet"))
        Mo.append(pd.read_parquet(bc.OUT / "monitor.parquet"))
    C, Mo = pd.concat(C, ignore_index=True), pd.concat(Mo, ignore_index=True)
    names = sorted(set(A.detector)) + [c for c in COMPARE if c in set(Mo.detector)]
    C, Mo = C[C.detector.isin(names)], Mo[Mo.detector.isin(names)]
    base = C[C.alarms == 0].groupby(["detector", "host"]).j.min().rename("base").reset_index()
    M = Mo.merge(base, on=["detector", "host"], how="inner")
    M["kk"] = M.j - M.base
    M = M[M.kk.between(0, bc.K_MAX)]
    op = bc.operating_points(M, S, H)
    rows = []
    for o in op.itertuples():
        rows.append(bc.detection_rates(M, S, o.detector, o.k).assign(detector=o.detector, target=o.target))
    R = pd.concat(rows, ignore_index=True)
    R.to_parquet(BOUT / "detection.parquet")
    lines = ["# E4 baselines vs Timestral\n",
             "Same pipeline as `results/change/tables.md` (per-channel CUSUM calibration, paired attribution). "
             "Baselines are `base-*`; comparison rows come from the main run" + ("." if have_main else " (not scored yet).") + "\n",
             "## Operating points\n", bc.md(op.round(4), index=False)]
    for lab in bc.FA_TARGETS:
        sub = R[R.target == lab]
        lines.append(f"\n## Detection within 7 days at FA {lab}, mean by change type\n")
        lines.append(bc.md(sub.pivot_table(index="detector", columns="kind", values="p_7d").round(2)))
        lines.append(f"\n## Detection within 7 days at FA {lab}, by kind and magnitude\n")
        lines.append(bc.md(sub.pivot_table(index="detector", columns=["kind", "mag"], values="p_7d").round(2)))
        lines.append(f"\n## Median delay (h) at FA {lab}\n")
        lines.append(bc.md(sub.pivot_table(index="detector", columns="kind", values="median_delay_h").round(1)))
    fixed = op[op.detector.str.contains("pca-fixed|pca-w")]
    lines.append("\n## PCA training-data and refit study (1-h bins)\n")
    lines.append(bc.md(fixed.round(4), index=False))
    (BOUT / "tables.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {BOUT / 'tables.md'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "status", "report"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--smoke", action="store_true", help="3 synthetic hosts + 1 real, separate output dir")
    a = ap.parse_args()
    BOUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "run":
        run(a.workers, a.only, a.smoke)
    elif a.cmd == "status":
        status()
    else:
        report()


if __name__ == "__main__":
    main()
