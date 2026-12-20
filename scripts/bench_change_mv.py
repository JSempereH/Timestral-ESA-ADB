"""E4 multichannel: PCA over all 47 target channels with per-channel contributions (fault diagnosis).

The univariate E4 hosts are one channel each. Here the 40 synthetic hosts are rebuilt with all 47 target
channels of Mission 2 in the same window (1-h means on one grid); the change is injected into the host
channel only and every other channel stays nominal. Two questions:
  1. detection: does a joint PCA (Hotelling T^2 + SPE over 47 channels) beat the one-channel detectors?
  2. attribution: do the per-channel contributions point at the injected channel?
     contribution_j = SPE_j / mean_SPE + max(T2_j, 0) / mean_T2 (T2_j: complete decomposition of T^2),
     robust-z'd per channel against the training bank. Rank of the injected channel among 47 (chance = 1/47).

Detectors mvpca-fixed{7,26,60}: fitted once on the 7/26/60 days before t0 - 27 d (as base-pca-fixed*), never refitted.
Real anomaly hosts (id_633, id_635) are not rebuilt.

    python scripts/bench_change_mv.py run       # matrices -> CUSUM scoring -> attribution (resumable)
    python scripts/bench_change_mv.py status
    python scripts/bench_change_mv.py report    # results/change/mv/tables.md
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_change as bc  # noqa: E402
import bench_change_baselines as bb  # noqa: E402
from tsbench.changepoint import DAY, increments, standardise  # noqa: E402
from tsbench.data import Mission  # noqa: E402
from tsbench.engine import aggregate  # noqa: E402

MV = bc.OUT / "mv"
MVRAW = MV / "raw"
BIN = 3600
BACK_D, FWD_D = 62, 8     # matrix window [t0 - 62 d, t0 + 8 d)
ANCHOR_D = 27
DETS = ([{"name": f"mvpca-fixed{b}:1h", "kind": "mvpca", "res": "1h", "bank": b} for b in (7, 26, 60)] +
        [{"name": f"mvpca-lag-fixed{b}:1h", "kind": "mvpca", "res": "1h", "bank": b, "lagref": True} for b in (7, 26)])
ATTR_BANK = 26
VARIANTS = {"raw": False, "lag": True}  # lag: every channel standardised by its lagged 7-day median/MAD first


# ---------------------------------------------------------------- data

def host_matrix(m: Mission, chans: list[str], h) -> tuple[np.ndarray, np.ndarray]:
    """(bin-end times (T,), X (T, C)) nominal 1-h means of every target channel around the host window."""
    p = MV / "mat" / f"{h.host}.npz"
    if p.exists():
        z = np.load(p)
        return z["tb"], z["X"]
    lo, hi = h.t0 - BACK_D * DAY, h.t0 + FWD_D * DAY
    b0, b1 = int(lo // BIN), int(hi // BIN)
    X = np.full((b1 - b0, len(chans)), np.nan)
    for j, c in enumerate(chans):
        d = m.channel(c, pd.Timestamp(lo, unit="s"), pd.Timestamp(hi, unit="s"))
        if d.height == 0:
            continue
        t = d["time"].dt.epoch("us").to_numpy() / 1e6
        bidx, mean, _, _ = aggregate(t, d["value"].to_numpy().astype(np.float64), BIN)
        k = bidx - b0
        ok = (k >= 0) & (k < len(X))
        X[k[ok], j] = mean[ok]
    X = np.stack([bb._ffill(X[:, j]) if np.isfinite(X[:, j]).any() else np.zeros(len(X)) for j in range(X.shape[1])], 1)
    tb = (b0 + np.arange(len(X)) + 1) * float(BIN)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, tb=tb, X=X)
    return tb, X


def scenario_matrix(h, s, tb, X, j_host) -> np.ndarray:
    """X with the host channel replaced by the injected series (1-h means on the same grid)."""
    if s.kind == "null":
        return X
    t, x, st = bc.load_host(h)
    y = bc.scenario_series(h, s, t, x, st)
    bidx, mean, _, _ = aggregate(t, y, BIN)
    k = bidx - (int(round(tb[0] / BIN)) - 1)
    ok = (k >= 0) & (k < len(X))
    col = X[:, j_host].copy()
    col[k[ok]] = mean[ok]
    Xs = X.copy()
    Xs[:, j_host] = bb._ffill(np.where(np.isfinite(col), col, np.nan))
    return Xs


def prep(tb: np.ndarray, X: np.ndarray, lagref: bool) -> np.ndarray:
    """Optionally replace each channel by its z-score against the lagged 7-day reference (removes slow nominal drift)."""
    if not lagref:
        return X
    Z = np.stack([standardise(tb, X[:, j]) for j in range(X.shape[1])], 1)
    return np.nan_to_num(Z, nan=0.0)


# ---------------------------------------------------------------- PCA with contributions

def mv_pca(tb: np.ndarray, X: np.ndarray, anchor_day: int, bank_d: int, lag_d: int = 1, var: float = 0.95,
           want_contrib: bool = False):
    """Fixed-bank PCA monitoring: robust z of T^2/mean + SPE/mean (NaN before the anchor) and, optionally,
    per-channel contribution z-scores (n, C)."""
    n, C = X.shape
    day = np.floor(tb / DAY).astype(np.int64)
    bank = (day >= anchor_day - lag_d - bank_d) & (day < anchor_day - lag_d)
    cur = day >= anchor_day
    z_out = np.full(n, np.nan)
    A = np.full((n, C), np.nan, np.float32) if want_contrib else None
    if bank.sum() < 2 * C or not cur.any():
        return z_out, A
    B = X[bank]
    mu, sd = B.mean(0), B.std(0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    Bz = Z[bank]
    ev, U = np.linalg.eigh(Bz.T @ Bz)
    o = np.argsort(ev)[::-1]
    ev, U = np.maximum(ev[o], 0.0), U[:, o]
    k = int(np.clip(np.searchsorted(np.cumsum(ev) / ev.sum(), var) + 1, 2, 15))
    V, lam = U[:, :k], np.maximum(ev[:k] / (len(Bz) - 1), 1e-12)

    def parts(Zs):
        P = Zs @ V
        R = Zs - P @ V.T
        t2 = (P * P / lam).sum(1)
        spe = (R * R).sum(1)
        return P, R, t2, spe

    Pb, Rb, t2b, speb = parts(Bz)
    mt, ms = max(t2b.mean(), 1e-12), max(speb.mean(), 1e-12)
    db = t2b / mt + speb / ms
    m = np.median(db)
    s = 1.4826 * np.median(np.abs(db - m)) or (np.std(db) or 1.0)
    P, R, t2, spe = parts(Z[cur])
    z_out[cur] = (t2 / mt + spe / ms - m) / s
    if want_contrib:
        def contrib(Zs, P_, R_):
            ct2 = Zs * ((P_ / lam) @ V.T)  # complete decomposition: sums to T^2
            return R_ * R_ / ms + np.maximum(ct2, 0.0) / mt

        cb = contrib(Bz, Pb, Rb)
        med = np.median(cb, 0)
        sc = np.maximum.reduce([1.4826 * np.median(np.abs(cb - med), 0), cb.std(0), np.full(C, 1e-3)])
        A[cur] = ((contrib(Z[cur], P, R) - med) / sc).astype(np.float32)
    return z_out, A


# ---------------------------------------------------------------- streams for the shared scoring pipeline

_CTX: dict = {}


def _ctx():
    if not _CTX:
        m = Mission(bc.DATA)
        _CTX.update(m=m, chans=m.target_channels)
    return _CTX["m"], _CTX["chans"]


def detector_streams_mv(det: dict, H: pd.DataFrame, S: pd.DataFrame) -> dict:
    m, chans = _ctx()
    out = {}
    for h in H.itertuples():
        tb, X = host_matrix(m, chans, h)
        j = chans.index(h.channel)
        anchor = int(np.floor((h.t0 - ANCHOR_D * DAY) / DAY))
        for s in S[S.host == h.host].itertuples():
            z, _ = mv_pca(tb, prep(tb, scenario_matrix(h, s, tb, X, j), det.get("lagref", False)), anchor, det["bank"])
            out[s.sid] = (tb, increments(z, ("pos",)))
    return out


_orig = bc.detector_streams
bc.detector_streams = lambda det, H, S: (detector_streams_mv(det, H, S) if det.get("kind") == "mvpca"
                                         else bb.detector_streams_base(det, H, S) if det.get("kind")
                                         else _orig(det, H, S))


# ---------------------------------------------------------------- run

def _log(msg: str) -> None:
    with open(MV / "mv.log", "a") as f:
        f.write(f"{time.strftime('%F %T')} {msg}\n")
    print(msg, flush=True)


def _progress(**kw) -> None:
    p = MV / "progress.json"
    st = json.loads(p.read_text()) if p.exists() else {}
    st.update(kw)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1))
    tmp.rename(p)


def _subset() -> tuple[pd.DataFrame, pd.DataFrame]:
    H = pd.read_parquet(bc.OUT / "hosts.parquet")
    S = pd.read_parquet(bc.OUT / "scenarios.parquet")
    H = H[H.kind == "synthetic"]
    return H, S[S.host.isin(H.host)]


def attribution(H: pd.DataFrame, S: pd.DataFrame) -> None:
    m, chans = _ctx()
    rows, t_start = [], time.time()
    store = {}
    for i, h in enumerate(H.itertuples()):
        tb, X = host_matrix(m, chans, h)
        j = chans.index(h.channel)
        anchor = int(np.floor((h.t0 - ANCHOR_D * DAY) / DAY))
        for s in S[S.host == h.host].itertuples():
            Xs = scenario_matrix(h, s, tb, X, j)
            for var, lagref in VARIANTS.items():
                _, A = mv_pca(tb, prep(tb, Xs, lagref), anchor, ATTR_BANK, want_contrib=True)
                sel = (tb > h.t0 - DAY) & (tb <= h.t0 + 7 * DAY)
                store[f"{var}|{s.sid}|t"], store[f"{var}|{s.sid}|a"] = tb[sel], A[sel].astype(np.float16)
                for lab, hi in (("24h", DAY), ("7d", 7 * DAY)):
                    w = (tb > h.t0) & (tb <= h.t0 + hi)
                    score = np.nanmean(A[w], 0)
                    rank = int((score > score[j]).sum()) + 1
                    rows.append({"variant": var, "sid": s.sid, "host": s.host, "kind": s.kind, "mag": s.mag, "window": lab,
                                 "rank": rank, "top1": rank == 1, "top3": rank <= 3, "n_channels": len(chans)})
        _progress(phase="attribution", hosts_done=i + 1, hosts_total=len(H), elapsed_s=round(time.time() - t_start))
        _log(f"attribution {h.host} ({i + 1}/{len(H)})")
    pd.DataFrame(rows).to_parquet(MV / "attribution.parquet")
    np.savez_compressed(MV / "attribution_windows.npz", **store)


def run() -> None:
    MVRAW.mkdir(parents=True, exist_ok=True)
    H, S = _subset()
    _progress(phase="matrices", started=time.strftime("%F %T"), finished=None, hosts_total=len(H), hosts_done=0)
    m, chans = _ctx()
    t0 = time.time()
    for i, h in enumerate(H.itertuples()):
        host_matrix(m, chans, h)
        _progress(hosts_done=i + 1, elapsed_s=round(time.time() - t0))
        _log(f"matrix {h.host} ({i + 1}/{len(H)}) {time.time() - t0:.0f} s")
    _progress(phase="scoring", dets_total=len(DETS), dets_done=0)
    for k, det in enumerate(DETS):
        p = MVRAW / f"{det['name'].replace(':', '__')}.parquet"
        if not p.exists():
            t1 = time.time()
            r = bc.score_detector(det, H, S)
            df = pd.concat([pd.DataFrame(r[0]).assign(window="calib"), pd.DataFrame(r[1]).assign(window="monitor")])
            tmp = p.with_suffix(".tmp")
            df.to_parquet(tmp)
            tmp.rename(p)
            _log(f"scored {det['name']} in {time.time() - t1:.0f} s")
        _progress(dets_done=k + 1)
    if not (MV / "attribution.parquet").exists():
        attribution(H, S)
    _progress(phase="done", finished=time.strftime("%F %T"))
    _log("finished")


def status() -> None:
    p = MV / "progress.json"
    print(json.dumps(json.loads(p.read_text()), indent=1) if p.exists() else "no multichannel run yet")


# ---------------------------------------------------------------- report

COMPARE = ["base-pca-fixed7:1h", "base-pca-fixed26:1h", "base-pca-fixed60:1h", "ref-1h", "clim-1h:res", "5M-5min:emb"]


def report() -> None:
    H, S = _subset()
    parts = [pd.read_parquet(p) for p in sorted(MVRAW.glob("*.parquet"))]
    A = pd.concat(parts, ignore_index=True)
    C, Mo = [A[A.window == "calib"].drop(columns=["window", "kind", "delay_s"])], [A[A.window == "monitor"].drop(columns=["window"])]
    for d in (pd.concat([pd.read_parquet(p) for p in sorted(bb.BRAW.glob("*.parquet"))], ignore_index=True),):
        C.append(d[d.window == "calib"].drop(columns=["window", "kind", "delay_s"]))
        Mo.append(d[d.window == "monitor"].drop(columns=["window"]))
    C.append(pd.read_parquet(bc.OUT / "calib_alarms.parquet"))
    Mo.append(pd.read_parquet(bc.OUT / "monitor.parquet"))
    names = [d["name"] for d in DETS] + COMPARE
    C = pd.concat(C, ignore_index=True)
    Mo = pd.concat(Mo, ignore_index=True)
    C, Mo = C[C.detector.isin(names) & C.host.isin(H.host)], Mo[Mo.detector.isin(names) & Mo.host.isin(H.host)]
    base = C[C.alarms == 0].groupby(["detector", "host"]).j.min().rename("base").reset_index()
    M = Mo.merge(base, on=["detector", "host"], how="inner")
    M["kk"] = M.j - M.base
    M = M[M.kk.between(0, bc.K_MAX)]
    op = bc.operating_points(M, S, H)
    R = pd.concat([bc.detection_rates(M, S, o.detector, o.k).assign(detector=o.detector, target=o.target)
                   for o in op.itertuples()], ignore_index=True)
    lines = ["# E4 multichannel PCA (47 target channels) vs one-channel detectors\n",
             f"{len(H)} synthetic hosts (20 calibration, 20 test), change injected in the host channel only; same calibration "
             "and paired attribution as the main E4. Comparison rows are the univariate detectors on the same hosts.\n",
             "## Operating points\n", bc.md(op.round(4), index=False)]
    for lab in bc.FA_TARGETS:
        sub = R[R.target == lab]
        lines.append(f"\n## Detection within 7 days at FA {lab} (by change type)\n")
        t = sub.pivot_table(index="detector", columns="kind", values="p_7d")
        t["mean"] = sub.groupby("detector").p_7d.mean()
        lines.append(bc.md(t.round(2)))
    # attribution
    at = pd.read_parquet(MV / "attribution.parquet")
    W = np.load(MV / "attribution_windows.npz")
    chans = Mission(bc.DATA).target_channels
    hmap = H.set_index("host")
    for var in VARIANTS:
        a_ = at[at.variant == var]
        inj = a_[a_.kind != "null"]
        lines.append(f"\n## Attribution ({var}): rank of the injected channel among 47, after the change\n")
        lines.append(f"chance: top-1 = {1 / 47:.3f}, top-3 = {3 / 47:.3f}. Null twins (no change) give the empirical baseline. "
                     "Mean contribution over the whole window, whether or not an alarm fired.\n")
        g = a_.assign(group=np.where(a_.kind == "null", "null twin", "injected")).groupby(["group", "window"]).agg(
            n=("sid", "size"), top1=("top1", "mean"), top3=("top3", "mean"), median_rank=("rank", "median")).reset_index()
        lines.append(bc.md(g.round(3), index=False))
        x = inj[inj.window == "7d"].groupby(["kind", "mag"]).agg(n=("sid", "size"), top1=("top1", "mean"), top3=("top3", "mean"),
                                                                median_rank=("rank", "median")).reset_index()
        lines.append(f"\n### {var}: by change type and magnitude (7-day window)\n")
        lines.append(bc.md(x.round(3), index=False))
    rows = []
    for o in op[(op.target == "1/30d") & op.detector.str.startswith("mvpca")].itertuples():
        var = "lag" if "-lag-" in o.detector else "raw"
        if not o.detector.endswith("fixed26:1h"):
            continue
        m_ = M[(M.detector == o.detector) & (M.kk == o.k)]
        twin = m_[m_.kind == "null"].set_index("host").delay_s
        d = m_[~m_.kind.isin(["null", "real"])].copy()
        d["null_delay_s"] = d.host.map(twin)
        d = d[d.delay_s.notna() & ~(d.delay_s >= d.null_delay_s)]
        for r in d.itertuples():
            h = hmap.loc[r.host]
            tt, a = W[f"{var}|{r.sid}|t"], W[f"{var}|{r.sid}|a"].astype(np.float32)
            w = (tt > h.t0 + r.delay_s - 6 * 3600) & (tt <= h.t0 + r.delay_s + 3600)
            if not w.any():
                continue
            score = np.nanmean(a[w], 0)
            rows.append({"detector": o.detector, "kind": r.kind, "rank": int((score > score[chans.index(h.channel)]).sum()) + 1})
    if rows:
        D = pd.DataFrame(rows)
        lines.append("\n## Attribution at detection time (FA 1/30d, mean contribution over the 6 h before the first alarm)\n")
        lines.append(bc.md(D.groupby(["detector", "kind"]).agg(n=("rank", "size"), top1=("rank", lambda v: (v == 1).mean()),
                                                              top3=("rank", lambda v: (v <= 3).mean()),
                                                              median_rank=("rank", "median")).reset_index().round(3), index=False))
    (MV / "tables.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {MV / 'tables.md'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "status", "report"])
    a = ap.parse_args()
    MV.mkdir(parents=True, exist_ok=True)
    {"run": run, "status": status, "report": report}[a.cmd]()


if __name__ == "__main__":
    main()
