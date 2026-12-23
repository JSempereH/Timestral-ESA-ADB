"""E4 follow-up: does discounting the normal movement of a channel uncover more slow drifts?

Many channels wander by themselves, which hides the drifts (REPORT.md 7.12). Here the daily level of each channel is corrected with what is known about the
state of the spacecraft before the trend test:

    raw              no correction (reference)
    commands         telecommands of the day: 123 counts, and their 7-day average
    context          commands and the 53 channels that are not monitored, leaving out those of the group of the watched channel. PRIMARY, fixed in advance
    context, shared  the same, when the drift also reaches the auxiliary channels of the same subsystem, as a real degradation could
    no plan hours    the daily median without the hours of the mission plan (events.csv, operations of up to 3 days). Primary use of the plan, fixed in advance
    plan             linear correction with the hours per day of each of the 25 kinds of operation of the plan, long phases included, and their 7-day average
    last year        the level minus that of the same dates one year before (15-day median); only windows with enough history

The correction is linear, fitted once on all the days before the calibration (at least 60). It is estimated on 7-day differences: two series that wander on
their own look related if their levels are compared. Ridge penalty by cross-validation in contiguous blocks; no correction if it does not predict better than nothing.
Windows, drifts, thresholds and strict rule of bench_change_slow.py; the trend is Mann-Kendall on 28 daily medians.

    python scripts/bench_change_context.py build | run [--workers 6] | report
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_change_athmos as ba  # noqa: E402  (sets one BLAS thread per process)
import run_monitor as rm  # noqa: E402
from bench_change_slow import CAL_D, DAY, POST_D, bc  # noqa: E402
from tsbench.changepoint import increments  # noqa: E402

bs = ba.bs
OUT = bc.OUT / "context"
RAW = OUT / "raw"
ORIGIN, LAG, MIN_DAYS = rm.ORIGIN, 7, 60
ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0)


def _auxiliary(ch: str) -> tuple:
    """(name, daily mean, usual spread around a moving 24-h median) of a channel that is not monitored."""
    from tsbench.data import Mission
    from tsbench.engine import aggregate
    df = Mission(bc.DATA).channel(ch)
    b, m, _, _ = aggregate(df["time"].dt.epoch("us").to_numpy() / 1e6, df["value"].to_numpy().astype(float), 3600)
    n = len(rm.series(rm.channels()[0])[0]) * 24
    x, k = np.full(n, np.nan), b - int(ORIGIN // 3600)
    ok = (k >= 0) & (k < n)
    x[k[ok]] = m[ok]
    x = pd.Series(x).ffill().fillna(0).to_numpy()                       # before its first value a channel is constant: it explains nothing
    r = x - pd.Series(x).rolling(24, min_periods=1).median().to_numpy()
    return ch, x.reshape(-1, 24).mean(1), 1.4826 * np.median(np.abs(r - np.median(r)))


def build(workers: int) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    info = pd.read_csv(rm.ROOT / "data/raw/ESA-Mission2/channels.csv")
    aux = info[info.Target == "NO"].Channel.tolist()
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        A = list(ex.map(_auxiliary, aux))
    n = len(A[0][1])
    tc = rm.bp.telecommands()
    C = np.stack([np.log1p(np.bincount(np.clip(((v[v >= ORIGIN] - ORIGIN) // DAY).astype(int), 0, n), minlength=n + 1)[:n]) for v in tc.values()], 1)
    L = np.stack([np.median(rm.series(c)[0], 1) for c in rm.channels()], 1)
    np.savez(RAW / "daily.npz", level=L, aux=np.stack([a[1] for a in A], 1), spread=[a[2] for a in A], aux_names=aux, commands=C)


def mission_plan(n: int) -> tuple[np.ndarray, np.ndarray]:
    """(hours of the mission taken by an operation of up to 3 days, hours per day of each kind of operation)."""
    p = pd.read_csv(rm.ROOT / "data/raw/ESA-Mission2/events.csv")
    a, b = (((pd.to_datetime(p[c], utc=True).dt.tz_localize(None) - pd.Timestamp("2000-01-01")) / pd.Timedelta("1h")).to_numpy() for c in ("StartTime", "EndTime"))
    kinds, busy = {k: i for i, k in enumerate(sorted(p.Event.unique()))}, np.zeros((n * 24, p.Event.nunique()))
    for s, e, k in zip(a, b, p.Event):
        busy[max(int(s), 0): int(np.ceil(e)) + 1, kinds[k]] = 1             # and the hour in which it ends
    short = np.zeros(n * 24, bool)
    for s, e in zip(a, b):
        if e - s <= 72:
            short[max(int(s), 0): int(np.ceil(e)) + 1] = True
    return short, busy.reshape(n, 24, -1).sum(1)


def correction(y: np.ndarray, X: np.ndarray, end: int) -> tuple[np.ndarray, float]:
    """(coefficients, cross-validated share of the 7-day changes explained) from days [0, end)."""
    none = np.zeros(X.shape[1]), 0.0
    if end < MIN_DAYS + LAG:
        return none
    dy, D = y[LAG:end] - y[: end - LAG], X[LAG:end] - X[: end - LAG]
    lim = 5 * (1.4826 * np.median(np.abs(dy - np.median(dy))) or dy.std() or 1.0)
    dy, sd = np.clip(dy, -lim, lim), D.std(0)                          # one jump must not decide the fit
    use = sd > 1e-12
    if not use.any() or not dy.std() > 0:
        return none
    Z, folds = D[:, use] / sd[use], np.array_split(np.arange(len(dy)), 5)

    def ridge(i, a):                                                    # dual form: more columns than days
        K = Z[i] @ Z[i].T
        return Z[i].T @ np.linalg.solve(K + a * np.trace(K) / len(i) * np.eye(len(i)), dy[i])

    def cv(a):
        e = 0.0
        for f in folds:
            far = np.setdiff1d(np.arange(len(dy)), np.arange(f[0] - LAG, f[-1] + LAG + 1))      # overlapping differences are left out
            e += ((dy[f] - Z[f] @ ridge(far, a)) ** 2).sum()
        return e
    E = {a: cv(a) for a in ALPHAS}
    a = min(E, key=E.get)
    r2 = 1 - E[a] / (dy ** 2).sum()
    if r2 <= 0:
        return none
    b = np.zeros(X.shape[1])
    b[use] = ridge(np.arange(len(dy)), a) / sd[use]
    return b, float(r2)


def smooth(C: np.ndarray) -> np.ndarray:
    return np.concatenate([C, pd.DataFrame(C).rolling(7, min_periods=1).mean().to_numpy()], 1)


def one_channel(ch: str) -> tuple[pd.DataFrame, list[dict]]:
    z, info = np.load(RAW / "daily.npz"), pd.read_csv(rm.ROOT / "data/raw/ESA-Mission2/channels.csv").set_index("Channel")
    y0, C, names = z["level"][:, rm.channels().index(ch)], smooth(z["commands"]), [str(c) for c in z["aux_names"]]
    far = np.array([info.Group[c] != info.Group[ch] for c in names])
    same = np.array([info.Subsystem[c] == info.Subsystem[ch] for c in names])[far]
    A, spread = z["aux"][:, far], z["spread"][far]
    short, ops = mission_plan(len(y0))
    hours = pd.DataFrame(np.where(short.reshape(-1, 24), np.nan, rm.series(ch)[0]))
    quiet = hours.median(axis=1).where(hours.notna().sum(axis=1) >= 6).ffill().bfill().to_numpy()      # a day with under 6 free hours repeats the last level
    H = pd.read_parquet(bs.SOUT / "hosts.parquet")
    H, out, facts = H[H.channel == ch], {}, []
    bc.CALIB_D, bc.WARM_D = (CAL_D, 1), 1
    frames = []
    for h in H.itertuples():
        t0, S = int((h.t0 - ORIGIN) // DAY), bs.scenarios(H[H.host == h.host])
        first = t0 - CAL_D
        X = {"commands": C, "context": np.concatenate([C, A], 1), "plan": smooth(ops)}
        B = {n: correction(y0, x, first - 28) for n, x in X.items()}      # the 28 days of the first trend window are not used either
        year = first - 28 - 372 >= 0
        d, out = np.arange(first - 27, t0 + POST_D), {}
        for s in S.itertuples():
            ramp = np.maximum(np.arange(len(y0)) - t0 + 0.5, 0) * s.mag * s.sign
            y = y0 + ramp * h.sigma
            V = {"raw": y, **{n: y - X[n] @ B[n][0] for n in X}}
            V["context, shared"] = y - np.concatenate([C, A + np.where(same, spread, 0) * ramp[:, None]], 1) @ B["context"][0]
            V["no plan hours"] = quiet + ramp * h.sigma
            if year:
                V["last year"] = y - np.array([np.median(y0[max(k - 372, 0): k - 357]) if k >= 372 else np.nan for k in range(len(y))])
            for n, v in V.items():
                q = ba.trend(v[d])
                k = d >= first
                out.setdefault(n, {})[s.sid] = ORIGIN + (d[k] + 1) * DAY + 60.0, increments(q[k], ("up", "down"))
            if s.kind == "null":
                for n, v in V.items():
                    w = v[first: t0 + POST_D]
                    facts.append({"host": h.host, "split": h.split, "year": year, "method": n, "explained": B.get(n, (0, np.nan))[1],
                                  "movement": np.ptp(pd.Series(w).rolling(7).median().dropna()) / h.sigma})
        for n, st in out.items():
            bc.detector_streams = lambda det, H_, S_, st=st: st
            r = bc.score_detector({"name": n}, H[H.host == h.host], S)
            frames += [pd.DataFrame(r[0]).assign(window="calib"), pd.DataFrame(r[1]).assign(window="monitor")]
    return pd.concat(frames, ignore_index=True), facts


def run(workers: int) -> None:
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        R = list(ex.map(one_channel, rm.channels()))
    pd.concat([r[0] for r in R], ignore_index=True).to_parquet(RAW / "scores.parquet")
    pd.DataFrame([f for r in R for f in r[1]]).to_parquet(RAW / "facts.parquet")


def report() -> None:
    H, A, F = pd.read_parquet(bs.SOUT / "hosts.parquet"), pd.read_parquet(RAW / "scores.parquet"), pd.read_parquet(RAW / "facts.parquet")
    S = pd.concat([bs.scenarios(H[H.host == h]) for h in H.host], ignore_index=True)
    base = A[(A.window == "calib") & (A.alarms == 0)].groupby(["detector", "host"]).j.min().rename("base").reset_index()
    M = A[A.window == "monitor"].drop(columns=["window"]).merge(base, on=["detector", "host"])
    M["kk"] = M.j - M.base
    M, txt = M[M.kk.between(0, bc.K_MAX)], ["# E4: discounting the normal movement of a channel\n\n" + __doc__.split("\n\n    python")[0] + "\n"]
    year = set(F[F.year].host)
    for title, HH in (("All windows", H), ("Windows with history for last year", H[H.host.isin(year)])):
        for lab, target in bs.TARGETS.items():
            MM = M if title != "All windows" else M[M.detector != "last year"]
            R, hits = ba.operating(MM, HH, S, target)
            R = R[[c for c in R if "growth" not in c]].sort_values("level: test", ascending=False)
            txt.append(f"## {title}: {len(HH)}, target {lab} per channel\n\n{bc.md(R.round(2), index=False)}\n\nDifference on test channels:\n\n"
                       f"{bc.md(bs.difference(hits, 'raw'), index=False)}\n")
    # Margins fitted without the scored channel or its near-copies (scripts/audit_checks.py). This is the table to read: the split above leaks.
    from audit_checks import crossfit, interval
    for title, HH in (("all windows", H), ("windows with history for last year", H[H.host.isin(year)])):
        rows, R = [], {}
        for lab, target in bs.TARGETS.items():
            for n in ("raw", "commands", "context", "context, shared", "no plan hours", "plan") + (("last year",) if title != "all windows" else ()):
                R[n], fa = crossfit(M[(M.detector == n) & M.host.isin(HH.host)], HH, S, target, POST_D, True)
                rows.append({"target": lab, "method": n, "drifts found": R[n].hit.mean(), "minus raw": interval(R[n], R["raw"]), "FA / 30 d": fa,
                             "windows without a usable threshold": 1 - M[(M.detector == n) & M.host.isin(HH.host)].host.nunique() / len(HH)})
        txt.insert(1, f"## Cross-fitted, {title}: {len(HH)}\n\n{bc.md(pd.DataFrame(rows).round(2), index=False)}\n")
    raw = F[F.method == "raw"].set_index("host").movement
    F["ratio"] = F.movement / F.host.map(raw)
    G = F.groupby("method").agg(windows=("host", "size"), corrected=("explained", lambda v: (v > 0).mean()), explained=("explained", "median"),
                                movement=("ratio", "median"), less=("ratio", lambda v: (v < 1).mean())).round(2).reset_index()
    G.columns = ["method", "windows", "share with a correction", "7-day changes explained (cross-validated, median)", "movement left, median ratio to raw",
                 "windows that move less"]
    txt.append("## How much of the movement goes away without any drift (calibration and watched days)\n\n" + bc.md(G, index=False) + "\n")
    (OUT / "tables.md").write_text("\n".join(txt))
    print("\n".join(txt[1:]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build", "run", "report"))
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    {"build": lambda: build(a.workers), "run": lambda: run(a.workers), "report": report}[a.cmd]()
