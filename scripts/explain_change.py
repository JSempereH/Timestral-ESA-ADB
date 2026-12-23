"""E4: how much context does each detector give the operator when it raises an alarm?

For every injected change that a detector catches (same thresholds and paired attribution as the main E4), the
alarm is replayed and three questions are asked, with data up to the alarm only:

- what changed: "up", "down" (level, ramp) or "shape" (variance, amplitude, phase, period).
  native     what the detector itself says: the CUSUM branch that fired (residual detectors) or the signed per-hour
             deviations of the last window from the PCA bank ("up"/"down" if a constant offset explains at least half
             of the squared deviation). Detectors that only give a score have no native answer.
  card       a context card that does not depend on the detector: four descriptors of the last 24 h (level,
             short-term noise, cycle amplitude, cycle timing) as robust z-scores against the 27 nominal days before
             monitoring; the largest one names the change.
- which kind (card only): level, noise, cycle amplitude or cycle timing.
- since when: last time the CUSUM branch that fired was at zero, compared with the true onset.

No rule was tuned on the results. Writes results/change/explain/{alarms.parquet,tables.md}.

    python scripts/explain_change.py [--workers 3]
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_change as bc  # noqa: E402
import bench_change_baselines as bb  # noqa: E402
import bench_change_dmd as bd  # noqa: E402

DAY, HOUR = bc.DAY, 3600.0
EOUT = bc.OUT / "explain"
DMD = "dmd-fix-d48h-b7-h6h:1h"
NAMES = ["base-pca-fixed26:1h", "base-pca-fixed7:1h", "base-ar-short-fixed26:1h", "base-kf-q1e-2:1h", DMD, "ref-1h",
         "clim-1h:res", "5M-1h:res", "28M-1h:res", "5M-1h:emb", "28M-1h:emb", "base-mp-m24:1h"]
# half-space trees and LODA are left out: they only give a score and need the optional package PySAD
BRANCH = ("up", "down", "shape", "shape", "shape")  # ref-1h adds two branches on the within-hour spread
FINE = {"level": "level", "ramp": "level", "variance": "noise", "amplitude": "cycle amplitude",
        "phase": "cycle timing", "period": "cycle timing"}


def scores(name: str) -> pd.DataFrame:
    f = name.replace(":", "__") + ".parquet"
    if name == DMD:
        D = pd.concat([pd.read_parquet(p) for p in sorted((bd.DRAW / "fix-1h").glob("*.parquet"))])
        return D[D.detector == DMD]
    return pd.read_parquet((bb.BRAW if name.startswith("base-") else bc.RAW / "score") / f)


def caught(name: str, H, S) -> pd.DataFrame:
    """Detected injected scenarios at 1 false alarm / 30 d: sid, threshold index and alarm delay."""
    A = scores(name)
    A = A[A.host.isin(H.host)]
    c = A[(A.window == "calib") & (A.alarms == 0)]
    base = c.groupby(["detector", "host"]).j.min().rename("base").reset_index()
    M = A[A.window == "monitor"].merge(base, on=["detector", "host"])
    M["kk"] = M.j - M.base
    op = bc.operating_points(M[M.kk.between(0, bc.K_MAX)], S, H)
    m = M[M.kk == int(op[op.target == "1/30d"].k.iloc[0])]
    twin = m[m.kind == "null"].set_index("host").delay_s
    m = m[m.kind.isin(list(FINE)) & m.delay_s.notna()]
    return m[~(m.delay_s >= m.host.map(twin))][["sid", "host", "j", "delay_s"]]


def replay(tt, inc, start, onset, th):
    """(alarm step, branch, last step at which that branch was zero) of the first alarm at or after `onset`."""
    st, zero = np.zeros(inc.shape[1], np.float32), np.full(inc.shape[1], start - 1)
    for i in range(start, len(tt)):
        st = np.maximum(0.0, st + inc[i])
        zero[st == 0] = i
        if st.max() > np.float32(th):
            if i >= onset:
                b = int(st.argmax())
                return i, b, int(zero[b])
            st[:], zero[:] = 0.0, i
    return None


def pca_native(tb, y, h, bank_d, i) -> str:
    w = bb.windows(y, bb.W_PCA)
    m = bb._bank_mask(tb, int(np.floor((h.t0 - bb.ANCHOR_D * DAY) / DAY)), bank_d) & np.isfinite(w).all(1)
    sd = w[m].std(0)
    d = (w[i] - w[m].mean(0)) / np.where(sd > 0, sd, 1.0)
    if d.mean() ** 2 < 0.5 * (d ** 2).mean():
        return "shape"
    return "up" if d.mean() > 0 else "down"


def descriptors(t5, y5, sd5, period):
    """Trailing 24-h level, log noise and complex cycle coefficient at every 5-min step."""
    n = 288

    def trail(v):
        c = np.concatenate([[0], np.cumsum(v)])
        return np.concatenate([np.full(n - 1, np.nan), (c[n:] - c[:-n]) / n])

    y = y5 - np.median(y5)
    fast = y - pd.Series(y).rolling(6, min_periods=1).mean().to_numpy()
    level, noise = trail(y), 0.5 * np.log(trail(fast ** 2 + np.nan_to_num(sd5) ** 2) + 1e-30)
    cyc = None
    if period > 0:
        e = np.exp(-2j * np.pi * (t5 - t5[0]) / period)
        cyc = trail(y * e) - trail(y) * trail(e)
    return level, noise, cyc


def card(D, t5, h, ta, onset) -> dict:
    """Robust z of each descriptor at `ta` against the nominal days [t0 - 28 d, t0 - 1 d)."""
    level, noise, cyc = D
    i = np.searchsorted(t5, ta, "right") - 1
    ref = np.where((t5 >= h.t0 - 28 * DAY) & (t5 < h.t0 - DAY))[0]

    def z(v):
        r = v[ref][np.isfinite(v[ref])]
        med = np.median(r)
        s = 1.4826 * np.median(np.abs(r - med)) or r.std() or 1.0
        return float((v[i] - med) / s)

    out = {"level": z(level), "noise": z(noise)}
    if cyc is not None:
        out["cycle amplitude"] = z(np.log(np.abs(cyc) + 1e-30))
        lag = max(288, i - int(np.searchsorted(t5, onset)))     # against the 24 h that ended at the estimated onset
        turn = np.angle(cyc * np.conj(np.concatenate([np.full(lag, np.nan), cyc[:-lag]])))
        out["cycle timing"] = z(turn)
    return out


def one_host(args) -> list[dict]:
    host, C = args
    H = pd.read_parquet(bc.OUT / "hosts.parquet")
    S = pd.read_parquet(bc.OUT / "scenarios.parquet")
    H, S = H[H.host == host], S[S.host == host]
    h = next(H.itertuples())
    data = bc.load_host(h)
    dets = {d["name"]: d for d in bc.detectors() + list(bb.DETS)}
    bd.GRID["1h"] = {**bd.GRID["1h"], "d": (48,), "b": (7,), "h": (6,)}
    rows, cache = [], {}
    for name, c in C.items():
        sub = S[S.sid.isin(c.sid) | (S.kind == "null")]
        streams = bd.fixed_streams(h, sub, data, "1h")[name] if name == DMD else bc.detector_streams(dets[name], H, sub)
        info = sub.set_index("sid")
        for r in c.itertuples():
            tt, inc = streams[r.sid]
            hit = replay(tt, inc, np.searchsorted(tt, h.t0 - DAY), np.searchsorted(tt, h.t0), bc.THRESHOLDS[r.j])
            s = info.loc[r.sid]
            same = hit is not None and abs(tt[hit[0]] - h.t0 - r.delay_s) < 1
            row = {"detector": name, "sid": r.sid, "host": host, "split": h.split, "kind": s.kind, "mag": s.mag,
                   "replayed": same, "periodic": bool(h.periodic)}
            if same:
                i, b, i0 = hit
                if r.sid not in cache:
                    sr = next(S[S.sid == r.sid].itertuples())
                    tb, y, _ = bc._agg_series(h, sr, *data, "1h")
                    t5, y5, s5 = bc._agg_series(h, sr, *data, "5min")
                    cache[r.sid] = tb, bb._ffill(y), t5, descriptors(t5, bb._ffill(y5), s5, h.period_s if h.periodic else 0)
                tb, y, t5, D = cache[r.sid]
                native = None
                if inc.shape[1] > 1:
                    native = BRANCH[b]
                elif name.startswith("base-pca"):
                    native = pca_native(tb, y, h, dets[name]["bank"], np.searchsorted(tb, tt[i]))
                z = card(D, t5, h, tt[i], tt[max(i0, 0)])
                top = max(z, key=lambda k: abs(z[k]) if np.isfinite(z[k]) else -1)
                row |= {"truth": ("up" if s.sign > 0 else "down") if FINE[s.kind] == "level" else "shape",
                        "native": native, "card": ("up" if z["level"] > 0 else "down") if top == "level" else "shape",
                        "fine_truth": FINE[s.kind], "fine_card": top, "delay_h": r.delay_s / HOUR,
                        "onset_err_h": (tt[max(i0, 0)] - h.t0) / HOUR, **{f"z {k}": v for k, v in z.items()}}
            rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    EOUT.mkdir(parents=True, exist_ok=True)
    H = pd.read_parquet(bc.OUT / "hosts.parquet")
    S = pd.read_parquet(bc.OUT / "scenarios.parquet")
    H = H[H.kind != "real"]
    S = S[S.host.isin(H.host)]
    C = {n: caught(n, H, S) for n in NAMES}
    jobs = [(x, {n: c[c.host == x] for n, c in C.items() if (c.host == x).any()}) for x in H.host]
    with ProcessPoolExecutor(a.workers) as ex:
        R = pd.DataFrame([r for rows in ex.map(one_host, jobs) for r in rows])
    R.to_parquet(EOUT / "alarms.parquet")
    print(f"{len(R)} caught changes, {int((~R.replayed).sum())} not replayed identically")
    R = R[R.replayed]

    def table(g):
        ok, dirn = g.native == g.truth, g[g.truth != "shape"]
        has = g.native.notna().any()
        return pd.Series({
            "caught": len(g), "most common answer": g.truth.value_counts(normalize=True).iloc[0],
            "native": ok.mean() if has else np.nan, "card": (g.card == g.truth).mean(),
            "native, level/ramp": (dirn.native == dirn.truth).mean() if has else np.nan,
            "card, level/ramp": (dirn.card == dirn.truth).mean(),
            "native, shape": (g.native == "shape")[g.truth == "shape"].mean() if has else np.nan,
            "card, shape": (g.card == "shape")[g.truth == "shape"].mean(),
            "onset error h (median abs)": g.onset_err_h.abs().median(), "onset within 24 h": (g.onset_err_h.abs() <= 24).mean(),
        })

    order = [n for n in NAMES if (R.detector == n).any()]
    T = R.groupby("detector")[R.columns.tolist()].apply(table).loc[order].round(2).reset_index()
    P = R.drop_duplicates("sid")
    X = pd.crosstab(P.fine_truth, P.fine_card)
    by = R.assign(ok=R.fine_card == R.fine_truth).groupby(["kind", "mag"]).ok.agg(["size", "mean"]).round(2).reset_index()
    (EOUT / "tables.md").write_text(
        "# E4: context given with each alarm\n\n40 synthetic hosts, changes caught within 7 days at 1 false alarm / 30 d "
        "(calibration and test hosts together: nothing here was tuned). See scripts/explain_change.py for the rules.\n\n"
        "## Share of alarms whose explanation names the change (up / down / shape)\n\n" + bc.md(T, index=False) +
        "\n\n## Context card: true kind (rows) against the named kind, one row per change (first detector that caught it)\n\n"
        + bc.md(X.reset_index(), index=False) + "\n\n## Context card: share with the right kind, all alarms\n\n"
        + bc.md(by, index=False) + "\n")
    print((EOUT / "tables.md").read_text())


if __name__ == "__main__":
    main()
