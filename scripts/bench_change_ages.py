"""E4 follow-up: does it help to look at slow drifts from references of several ages?

Windows, ramps and strict rule of bench_change_slow.py (REPORT.md 7.12); margins fitted without the scored channel or its near-copies (7.18); target 1 / 100 d.

PART 1, Timestral 5M. Each daily median is compared with the forecasts issued 1, 7, 30 and 60 days before. A forecast sees only the days before it was issued,
drift included. One forecast per day serves the four ages.

    pilot   daily or hourly steps? Decided by the error of the forecast on 2000-2001 of eight channels, without looking at any detection
    z       (value - median) / (interquartile range / 1.349) of the forecast at its own horizon, clipped to +-5 so that no age decides alone
    ages    PRIMARY, fixed in advance: mean of the z of the four ages, one CUSUM, one threshold. An age without 30 days of earlier data is left out of the mean
    others  exploratory: each age alone; the z furthest from zero; old minus recent (mean z of 30 and 60 d minus mean z of 1 and 7 d); forecast gap (forecast of
            1 day before minus that of 60 days before, over the uncertainty of the latter); and the primary one with NaiveEmpirical instead of Timestral (last value plus
            the quantiles of the past h-day changes, median included), or with exactly the last value and the same spread

PART 2, PCA of 24-h windows fitted once on 26 days that ended 1, 3, 6, 12 or 24 months before the calibration of the threshold (which takes the 61 days before the
drift), on the first 26 days of the mission, or refitted every 7 or 28 days without the latest 60 days. Always compared on the same windows.

PART 3 (added on 2026-12-23 after an external audit). In part 2 the threshold is always recent. Here the model and its threshold are both set 0 to 24 months before and
never touched again, without the common margin, which for the PCA often falls outside the grid of thresholds. False alarms are an outcome, not a target. Windows where no threshold was silent are counted
apart, and differences use only the windows with a threshold on both dates. Mann-Kendall has no model: only its threshold ages.

Recommended only if the primary beats Mann-Kendall with a 95 % interval that excludes 0 and similar false alarms. No label is used, except to leave labelled
anomalies out of the windows.

    python scripts/bench_change_ages.py pilot | timestral [--hosts N] | naive | pca | frozen | cost | report [--workers 4]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_change_athmos as ba  # noqa: E402  (sets one BLAS thread per process)
import run_monitor as rm  # noqa: E402
from bench_change_slow import CAL_D, DAY, POST_D, bb, bc  # noqa: E402
from tsbench.changepoint import increments, residual_z  # noqa: E402
from tsbench.models import QUANTILE_LEVELS  # noqa: E402

bs = ba.bs
OUT = bc.OUT / "ages"
RAW = OUT / "raw"
ORIGIN = rm.ORIGIN
AGES, CTX_D, MIN_D, CLIP = (1, 7, 30, 60), 512, 30, 5.0
Q25, Q50, Q75 = (QUANTILE_LEVELS.index(q) for q in (0.25, 0.5, 0.75))
MONTHS, BANK = (1, 3, 6, 12, 24), 26
MONTH = 365.25 / 12
NAIVE, LAST = "NaiveEmpirical, ages 1+7+30+60 d", "Last value alone, ages 1+7+30+60 d"
PRIMARY, MK = "Timestral, ages 1+7+30+60 d (primary)", "mann-kendall28 (1 h)"
_MODEL = {}


def model(name: str):
    if name not in _MODEL:
        from tsbench.models import NaiveEmpirical, TimestralModel
        _MODEL[name] = TimestralModel("5M", threads=1, batch_size=32) if name == "timestral" else NaiveEmpirical()
    return _MODEL[name]


def predict(name: str, series: list[np.ndarray], origins: list[int]) -> np.ndarray:
    """(n, ages, 3 quantiles): forecast made at the end of day `origin` of each daily series, which is cut there."""
    X = np.full((len(series), 1, CTX_D), np.nan)
    for i, (x, o) in enumerate(zip(series, origins)):
        c = x[max(o + 1 - CTX_D, 0): o + 1]
        X[i, 0, CTX_D - len(c):] = c
    q = np.concatenate([model(name).forecast(X[i: i + 64], max(AGES))[:, 0] for i in range(0, len(X), 64)])
    return q[:, [a - 1 for a in AGES]][:, :, [Q25, Q50, Q75]]


# ---------------------------------------------------------------- part 1

def pilot_channel(ch: str) -> list[dict]:
    y = rm.series(ch)[0]
    x, rng, rows = np.median(y, 1), np.random.default_rng(0), []
    O = np.sort(rng.choice(np.arange(120, 640), 24, replace=False))
    m = model("timestral")
    t = time.process_time()
    D = predict("timestral", [x] * len(O), list(O))[:, :, 1]
    td = time.process_time() - t
    H = np.stack([y[: o + 1].ravel()[-2048:] if (o + 1) * 24 >= 2048 else np.r_[np.full(2048 - (o + 1) * 24, np.nan), y[: o + 1].ravel()] for o in O])
    t = time.process_time()
    h = np.concatenate([m.forecast(H[i: i + 8, None], 24 * max(AGES))[:, 0, :, Q50] for i in range(0, len(H), 8)]).reshape(len(O), -1, 24)
    th = time.process_time() - t
    s = 1.4826 * np.median(np.abs(np.diff(x[:640]))) or np.diff(x[:640]).std()
    for k, a in enumerate(AGES):
        real = x[O + a]
        rows.append({"channel": ch, "age": a, "daily": np.abs(real - D[:, k]).mean() / s, "hourly": np.abs(real - np.median(h[:, a - 1], 1)).mean() / s,
                     "last value": np.abs(real - x[O]).mean() / s, "CPU s, daily": td / len(O), "CPU s, hourly": th / len(O)})
    return rows


def pilot(workers: int) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    chans = sorted(np.random.default_rng(1).permutation(rm.channels())[:8])
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        P = pd.DataFrame([r for x in ex.map(pilot_channel, chans) for r in x])
    P.to_parquet(RAW / "pilot.parquet")
    print(P.round(2).to_string(), "\n", P.groupby("age").median(numeric_only=True).round(3))


def combine(z: np.ndarray) -> dict[str, np.ndarray]:
    """z (days, ages) already clipped; NaN = no forecast."""
    n = np.isfinite(z)
    f = np.nan_to_num(z)
    mean = lambda k: np.where(n[:, k].any(1), f[:, k].sum(1) / np.maximum(n[:, k].sum(1), 1), np.nan)  # noqa: E731
    far = np.take_along_axis(f, np.abs(f).argmax(1)[:, None], 1)[:, 0]
    return {"ages": mean([0, 1, 2, 3]), "far": far, "old-recent": np.where(n[:, 2:].any(1), mean([2, 3]) - mean([0, 1]), np.nan),
            **{a: z[:, k] for k, a in enumerate(AGES)}}


def score(name_streams: dict, H: pd.DataFrame, S: pd.DataFrame) -> pd.DataFrame:
    bc.CALIB_D, bc.WARM_D, frames = (CAL_D, 1), 1, []
    for n, st in name_streams.items():
        bc.detector_streams = lambda det, H_, S_, st=st: st
        r = bc.score_detector({"name": n}, H, S)
        frames += [pd.DataFrame(r[0]).assign(window="calib"), pd.DataFrame(r[1]).assign(window="monitor")]
    return pd.concat(frames, ignore_index=True)


def timestral_host(h: dict, names: tuple = ("timestral",)) -> str:
    p = RAW / names[0] / f"{h['host']}.parquet"
    if p.exists():
        return f"cached {h['host']}"
    T, H = time.time(), pd.DataFrame([h])
    S, y0, d0 = bs.scenarios(H), rm.series(h["channel"])[0], int((h["t0"] - ORIGIN) // DAY)
    x0 = np.median(y0, 1)
    first, last = d0 - CAL_D, d0 + POST_D                                 # target days [first, last)
    out = {}
    X = {s.sid: x0 + s.sign * s.mag * h["sigma"] * np.maximum(np.arange(len(x0)) - d0 + 0.5, 0) for s in S.itertuples()}
    null = S[S.kind == "null"].sid.iloc[0]
    O0 = np.arange(max(first - max(AGES), MIN_D - 1), last - 1)
    O1 = O0[O0 >= d0]                                                     # before the drift every scenario has the same forecasts
    td = ORIGIN + (np.arange(first, last) + 1) * DAY + 60.0
    for name in names:
        jobs = [(null, o) for o in O0] + [(s, o) for s in X if s != null for o in O1]
        q = dict(zip(jobs, predict(name, [X[s] for s, _ in jobs], [int(o) for _, o in jobs])))
        for s in X:
            Z, gap = np.full((last - first, len(AGES)), np.nan), np.full(last - first, np.nan)
            L = Z.copy()                                                  # residual against the last value alone
            for i, d in enumerate(range(first, last)):
                f = [q.get((s if d - a >= d0 else null, d - a)) for a in AGES]
                for k, v in enumerate(f):
                    if v is not None:
                        Z[i, k] = np.clip(residual_z(X[s][d], *v[k]), -CLIP, CLIP)
                        L[i, k] = np.clip(residual_z(X[s][d], v[k][0], X[s][d - AGES[k]], v[k][2]), -CLIP, CLIP)
                if f[0] is not None and f[3] is not None:
                    gap[i] = np.clip(residual_z(f[0][0][1], *f[3][3]), -CLIP, CLIP)
            C = combine(Z)
            if name == "naive":
                V = {NAIVE: C["ages"], LAST: combine(L)["ages"]}
            else:
                V = {PRIMARY: C["ages"], "Timestral, furthest age": C["far"], "Timestral, old minus recent": C["old-recent"], "Timestral, forecast gap 60-1 d": gap,
                     **{f"Timestral, {a} d ahead": C[a] for a in AGES}}
            for n, z in V.items():
                out.setdefault(n, {})[s] = td, increments(z, ("up", "down"))
    p.parent.mkdir(parents=True, exist_ok=True)
    score(out, H, S).to_parquet(p.with_suffix(".tmp"))
    p.with_suffix(".tmp").rename(p)
    return f"scored {h['host']} in {time.time() - T:.0f} s"


def naive_host(h: dict) -> str:
    return timestral_host(h, ("naive",))


def parallel(f, jobs: list, workers: int) -> list:
    T, R = time.time(), []
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        for n, r in enumerate(ex.map(f, jobs), 1):
            R.append(r)
            if isinstance(r, str):
                print(f"[{n}/{len(jobs)}] {r}; {(time.time() - T) / n * (len(jobs) - n) / 60:.0f} min left", flush=True)
    return R


# ---------------------------------------------------------------- part 2

def pca_host(h: dict) -> pd.DataFrame:
    y0, H = rm.series(h["channel"])[0].ravel(), pd.DataFrame([h])
    S, d0 = bs.scenarios(H), int((h["t0"] - ORIGIN) // DAY)
    day0 = int(ORIGIN // DAY)
    tb = ORIGIN + 3600.0 * (np.arange(len(y0)) + 1)
    keep = tb <= h["t0"] + POST_D * DAY
    y0, tb, start = y0[keep], tb[keep], day0 + d0 - CAL_D
    lag = {f"PCA, {m} month{'s' * (m > 1)} old": 1 + round(m * MONTH) for m in MONTHS} | {"PCA, just fitted": 1, "PCA, start of the mission": d0 - CAL_D - BANK}
    live, out = tb > h["t0"] - CAL_D * DAY, {}
    for s in S.itertuples():
        y = y0 + s.sign * s.mag * h["sigma"] * np.maximum(tb - h["t0"], 0) / DAY
        W = bb.windows(y, bb.W_PCA)
        V = {n: (g, 10_000) for n, g in lag.items() if d0 - CAL_D - g - BANK >= 0}
        if d0 - CAL_D - 60 - BANK >= 0:
            V |= {f"PCA, refitted every {e} d, latest 60 d left out": (60, e) for e in (7, 28)}
        for n, (g, every) in V.items():
            out.setdefault(n, {})[s.sid] = tb[live], increments(bb.pca_scores(tb, W, start, BANK, every, lag_d=g)[live], ("pos",))
    return score(out, H, S).assign(age_start=(d0 - CAL_D - BANK) / MONTH)


def frozen_host(h: dict) -> pd.DataFrame:
    """Model AND silent threshold set m months ago and never touched. Same models as `PCA, m months old`; only the date of the threshold changes.

    The 60 days that set the threshold are the ones just after the bank; their increments take the place of the calibration days of the stream."""
    y0, H = rm.series(h["channel"])[0].ravel(), pd.DataFrame([h])
    S, d0, out = bs.scenarios(H), int((h["t0"] - ORIGIN) // DAY), {}
    tb = ORIGIN + 3600.0 * (np.arange(len(y0)) + 1)
    keep = tb <= h["t0"] + POST_D * DAY
    y0, tb, start = y0[keep], tb[keep], int(ORIGIN // DAY) + d0 - CAL_D
    live = np.where(tb > h["t0"] - CAL_D * DAY)[0]
    past = tb[live] < h["t0"] - DAY
    for s in S.itertuples():
        y = y0 + s.sign * s.mag * h["sigma"] * np.maximum(tb - h["t0"], 0) / DAY
        W, mk = bb.windows(y, bb.W_PCA), increments(bs.mann_kendall(tb, y), ("up", "down"))
        for m in (0, *MONTHS):
            g = round(m * MONTH)
            if d0 - CAL_D - g - 1 - BANK < 0:
                continue
            at = np.where(past, live - 24 * g, live)
            out.setdefault(f"PCA|{m}", {})[s.sid] = tb[live], increments(bb.pca_scores(tb, W, start - g, BANK, 10_000), ("pos",))[at]
            out.setdefault(f"MK|{m}", {})[s.sid] = tb[live], mk[at]
    return score(out, H, S) if out else pd.DataFrame()


def frozen(workers: int) -> None:
    H = pd.read_parquet(bs.SOUT / "hosts.parquet")
    pd.concat(parallel(frozen_host, H.to_dict("records"), workers), ignore_index=True).to_parquet(RAW / "frozen.parquet")


def frozen_table(A: pd.DataFrame, H: pd.DataFrame, max_m: int) -> pd.DataFrame:
    """Each window keeps its own old silent threshold, without the common margin: for the PCA that margin often falls outside the grid of thresholds."""
    from audit_checks import clusters
    A = A[A.host.isin(H.host)]
    b = A[(A.window == "calib") & (A.alarms == 0)].groupby(["detector", "host"]).j.min().rename("base").reset_index()
    M = A[A.window == "monitor"].merge(b, on=["detector", "host"])
    M["kk"] = M.j - M.base
    ch = H.set_index("host").channel
    cl, R, rows = ch.map(clusters()), {}, []
    for fam, title in (("PCA", "PCA"), ("MK", "Mann-Kendall")):
        for m in [x for x in (0, *MONTHS) if x <= max_m]:
            D = M[M.detector == f"{fam}|{m}"]
            D = D[D.kk == 0]
            null = D[D.kind == "null"].set_index("host")
            fa, first = null.alarms.reindex(H.host), null.delay_s
            r = D[D.kind != "null"]
            hit = (r.delay_s.notna() & r.host.map(first).isna()).groupby(r.host).mean().reindex(H.host)
            R[fam, m] = X = pd.DataFrame({"fa": fa * 30 / POST_D, "hit": hit.fillna(0), "c": cl})

            def ci(col, Y=R[fam, 0], X=X):
                both = X.fa.notna() & Y.fa.notna()
                g = pd.DataFrame({"d": (X[col] - Y[col])[both], "c": X.c[both]}).groupby("c").d.agg(["sum", "size"]).to_numpy(float)
                i = np.random.default_rng(0).integers(len(g), size=(4000, len(g)))
                v = g[i, 0].sum(1) / g[i, 1].sum(1)
                return f"{g[:, 0].sum() / g[:, 1].sum():+.2f} [{np.quantile(v, .025):+.2f}, {np.quantile(v, .975):+.2f}]"
            rows.append({"detector": title, "months since set up": m, "windows with a threshold": f"{int(fa.notna().sum())} of {len(H)}",
                         "FA / 30 d in them": X.fa.mean(), "FA minus just set up": ci("fa"), "windows with a false alarm": (X.fa > 0).sum() / X.fa.notna().sum(),
                         "drifts found": X.hit.mean(), "found minus just set up": ci("hit")})
    return pd.DataFrame(rows).round(2)


def pca(workers: int) -> None:
    H = pd.read_parquet(bs.SOUT / "hosts.parquet")
    pd.concat(parallel(pca_host, H.to_dict("records"), workers), ignore_index=True).to_parquet(RAW / "pca.parquet")


# ---------------------------------------------------------------- cost and report

def _cost(what: str, q) -> None:
    import resource
    y, W = np.stack([np.median(rm.series(c)[0], 1) for c in rm.channels()]), bb.windows(rm.series("channel_9")[0].ravel(), bb.W_PCA)[24:]
    tb = np.arange(len(W)) * 3600.0
    if what == "timestral":
        predict(what, [y[0]] * 32, [600] * 32)
    t, w = time.process_time(), time.time()
    n = 10
    for i in range(n):
        if what == "timestral":
            predict(what, list(y), [600 + i] * len(y))
        elif what == "Mann-Kendall":
            [rm.kendall(v[600 + i - 28: 600 + i]) for v in y]
        else:                                                           # one day of hours for 47 channels, with a model already fitted
            [bb.pca_scores(tb[:27 * 24 + 24], W[:27 * 24 + 24], 27, 26, 10_000) for _ in y]
    q.put({"method": {"timestral": "Timestral 5M, four ages (one forecast a day)", "PCA": "PCA, refitted every day (worst case)"}.get(what, what),
           "CPU ms per channel-day": 1000 * (time.process_time() - t) / n / len(y), "s per day, 47 channels": (time.time() - w) / n,
           "peak RAM of the process, MB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024})


def cost() -> None:
    ctx, R = mp.get_context("spawn"), []
    for what in ("Mann-Kendall", "PCA", "timestral"):
        q = ctx.Queue()
        p = ctx.Process(target=_cost, args=(what, q))
        p.start()
        R.append(q.get())
        p.join()
    (RAW / "cost.json").write_text(json.dumps(R))
    print(pd.DataFrame(R).round(2).to_string())


def table(A: pd.DataFrame, H: pd.DataFrame, refs: tuple, target: float = 1 / 100) -> tuple[pd.DataFrame, dict]:
    from audit_checks import crossfit, interval
    A, S = A[A.host.isin(H.host)], pd.concat([bs.scenarios(H[H.host == h]) for h in H.host], ignore_index=True)
    b = A[(A.window == "calib") & (A.alarms == 0)].groupby(["detector", "host"]).j.min().rename("base").reset_index()
    M = A[A.window == "monitor"].drop(columns="window").merge(b, on=["detector", "host"])
    M["kk"] = M.j - M.base
    M, R, rows = M[M.kk.between(0, bc.K_MAX)], {}, []
    for d in dict.fromkeys(A.detector):
        R[d] = crossfit(M[M.detector == d], H, S, target, POST_D, True)
    for d, (r, fa) in R.items():
        rows.append({"detector": d, "drifts found": r.hit.mean(), **{f"{m:g} sigma/d": r[r.mag == m].hit.mean() for m in bs.SLOPES}, "FA / 30 d": fa,
                     **{f"minus {lab}": interval(r, R[ref][0]) for ref, lab in refs},
                     "windows without a threshold": 1 - M[M.detector == d].host.nunique() / len(H)})
    return pd.DataFrame(rows).round(2), R


def references() -> pd.DataFrame:
    A = pd.concat([pd.read_parquet(p) for p in sorted((ba.OUT / "raw").glob("*.parquet"))], ignore_index=True)
    return A[A.detector.isin([MK, "profile-fixed26", "pca-fixed26"]) & ~A.sid.str.contains(r"-g[\d.]+$")]


def ageing(A: pd.DataFrame, H: pd.DataFrame, use: list[str]) -> pd.DataFrame:
    """Without the common margin: threshold that each window needs to stay silent for 60 days, and false alarms with exactly that threshold."""
    from audit_checks import clusters
    A, rows, n = A[A.host.isin(H.host)], [], 4000
    cl = H.set_index("host").channel.map(clusters())
    b = A[(A.window == "calib") & (A.alarms == 0)].groupby(["detector", "host"]).j.min()
    M = A[(A.window == "monitor") & (A.kind == "null")].set_index(["detector", "host"])
    for d in use:
        j = b[d].reindex(H.host)
        m = M.loc[d]
        a = m[m.j == m.index.map(j)].alarms.reindex(H.host)           # NaN: no silent threshold
        g = pd.DataFrame({"a": a, "ok": a.notna(), "c": cl.reindex(H.host)}).groupby("c")[["a", "ok"]].sum().to_numpy(float)
        i = np.random.default_rng(0).integers(len(g), size=(n, len(g)))
        v = 30 / POST_D * g[i, 0].sum(1) / np.maximum(g[i, 1].sum(1), 1)
        rows.append({"detector": d, "silent threshold, median": bc.THRESHOLDS[int(j.median())], "no silent threshold": j.isna().mean(),
                     "FA / 30 d at that threshold": 30 / POST_D * a.mean(), "95 % CI": f"{np.quantile(v, .025):.2f} to {np.quantile(v, .975):.2f}",
                     "windows with a false alarm": (a > 0).sum() / a.notna().sum()})
    return pd.DataFrame(rows).round(2)


def report() -> None:
    from audit_checks import interval
    H, ref = pd.read_parquet(bs.SOUT / "hosts.parquet"), references()
    txt = ["# E4: references of several ages\n\n" + __doc__.split("\n\n    python")[0] + "\n"]
    P = pd.read_parquet(RAW / "pilot.parquet").groupby("age").median(numeric_only=True).round(3).reset_index()
    txt.append(f"## Pilot: error of the forecast of the daily median, in units of the usual day-to-day change (median of 8 channels)\n\n{bc.md(P, index=False)}\n")
    T = pd.concat([pd.read_parquet(p) for d in ("timestral", "naive") for p in sorted((RAW / d).glob("*.parquet"))], ignore_index=True)
    T = T[~T.detector.str.startswith("Naive forecaster")]                 # old name of the same scores, now in raw/naive
    done = H[H.host.isin(T.host)]
    A = pd.concat([T, ref], ignore_index=True)
    for title, HH in (("all windows", done), ("windows where the four ages exist during the whole calibration",
                                             done[(done.t0 - ORIGIN) / DAY - CAL_D - max(AGES) >= MIN_D])):
        for lab, target in bs.TARGETS.items():
            t, R = table(A, HH, ((MK, "Mann-Kendall"), (NAIVE, "NaiveEmpirical")), target)
            txt.append(f"## Part 1, {title}: {len(HH)} of {HH.channel.nunique()} channels, target {lab}\n\n{bc.md(t, index=False)}\n")
    A2 = pd.concat([pd.read_parquet(RAW / "pca.parquet"), ref[ref.detector == MK]], ignore_index=True)
    ages = [f"PCA, {m} month{'s' * (m > 1)} old" for m in MONTHS]
    for m in (24, 12):
        HH = H[H.host.isin(A2[A2.detector == ages[MONTHS.index(m)]].host)]
        use = [d for d in dict.fromkeys(A2.detector) if d not in ages or MONTHS[ages.index(d)] <= m]
        txt.append(f"## Part 2, ageing without the common margin (descriptive, added after seeing the tables below), {len(HH)} windows\n\n"
                   f"{bc.md(ageing(A2, HH, use), index=False)}\n")
        for lab, target in bs.TARGETS.items():
            t, R = table(A2[A2.detector.isin(use)], HH, (("PCA, just fitted", "just fitted"), (MK, "Mann-Kendall")), target)
            txt.append(f"## Part 2, windows with {m} months of history: {len(HH)} of {HH.channel.nunique()} channels, target {lab}\n\n{bc.md(t, index=False)}\n")
            if m == 24:
                rng, ci = np.random.default_rng(0), []
                for d, (r, _) in R.items():
                    g = r.groupby("cluster").hit.agg(["sum", "size"]).to_numpy(float)
                    i = rng.integers(len(g), size=(4000, len(g)))
                    v = g[i, 0].sum(1) / g[i, 1].sum(1)
                    ci.append({"detector": d, "drifts found": round(r.hit.mean(), 2), "95 % CI": f"{np.quantile(v, .025):.2f} to {np.quantile(v, .975):.2f}"})
                txt.append(f"Interval of each rate, {len(g)} groups of channels:\n\n{bc.md(pd.DataFrame(ci), index=False)}\n")
    F = pd.read_parquet(RAW / "frozen.parquet")
    for m in (24, 12):
        HH = H[H.host.isin(F[F.detector == f"PCA|{m}"].host)]
        txt.append(f"## Part 3, model and threshold never touched again, {len(HH)} windows with {m} months of history, no common margin\n\n"
                   f"{bc.md(frozen_table(F, HH, m), index=False)}\n")
    if (RAW / "cost.json").exists():
        txt.append(f"## Cost, one thread\n\n{bc.md(pd.DataFrame(json.loads((RAW / 'cost.json').read_text())).round(2), index=False)}\n")
    (OUT / "tables.md").write_text("\n".join(txt))
    print("\n".join(txt[1:]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("pilot", "timestral", "naive", "pca", "frozen", "cost", "report"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--hosts", type=int, help="short test: only this many windows")
    a = ap.parse_args()
    if a.cmd in ("timestral", "naive"):
        parallel(timestral_host if a.cmd == "timestral" else naive_host, pd.read_parquet(bs.SOUT / "hosts.parquet").to_dict("records")[: a.hosts], a.workers)
    else:
        {"pilot": lambda: pilot(a.workers), "pca": lambda: pca(a.workers), "frozen": lambda: frozen(a.workers), "cost": cost, "report": report}[a.cmd]()
