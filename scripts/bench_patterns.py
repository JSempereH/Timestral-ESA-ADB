"""Pattern recall on Mission 2: can the operator be told "this has already happened"?

Every query is compared only with earlier data. Labels are never used to compute a similarity: they give the class name of an episode
that was already reviewed, and the truth. Choices are made on queries of 2000-2001 and results are given on 2002-2003.

    prepare : 1-min grid of the 47 channels, its residual from the usual daily profile and the usual size of that residual
    pairs   : every labelled event against all earlier ones, all channels and matchers

    scan    : a sample of events against every past interval of one channel, as in the paper
    drifts  : a slow drift, and an earlier one planted in the same channel with another slope and length: is it found?
    embed   : the same events as Timestral-5M embeddings, as a comparison
    alarms  : the operator's case, episodes that come from the alarms of a detector and not from the labels
    report  : results/patterns/tables.md

    python scripts/bench_patterns.py prepare | pairs | embed | scan | drifts | alarms [--workers 4]
    python scripts/bench_patterns.py report
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import functools  # noqa: E402
import logging  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import polars as pl  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from tsbench import commands as C_  # noqa: E402
from tsbench import patterns as P  # noqa: E402
from tsbench.data import Mission  # noqa: E402
from tsbench.engine import aggregate  # noqa: E402

warnings.filterwarnings("ignore")
logging.getLogger("hmmlearn").setLevel(logging.ERROR)      # an EM that stops improving is expected on short windows
DATA = ROOT / "data/processed/Mission2"
OUT = ROOT / "results/patterns"
RAW = OUT / "raw"
BIN, PER_DAY = 60, 1440
SPLIT = pd.Timestamp("2002-01-01").timestamp()
PADS = (0.0, 0.5)                 # context added on each side of the query, fraction of its length
SHIFTS = (-2, -1, 0, 1, 2)        # alignments tried around a past event, in steps of 1/8 of the query
VIEWS = ("raw", "residual")


def grid_origin() -> float:
    return pd.Timestamp("2000-01-01").timestamp()


def _prepare(ch: str):
    df = Mission(DATA).channel(ch)
    b, mean, _, _ = aggregate(df["time"].dt.epoch("us").to_numpy() / 1e6, df["value"].to_numpy().astype(np.float64), BIN)
    n = int(np.ceil(pd.Timestamp("2003-07-01").timestamp() - grid_origin()) // BIN)
    x, k = np.full(n, np.nan), b - int(grid_origin() // BIN)
    ok = (k >= 0) & (k < n)
    x[k[ok]] = mean[ok]
    r, s = P.daily_residual(x, PER_DAY)
    np.savez(RAW / "grid" / f"{ch}.npz", raw=x.astype(np.float32), residual=r.astype(np.float32), scale=s.astype(np.float32)[::PER_DAY])
    return ch, float(np.nanstd(x)), float(np.nanstd(r))


def prepare(workers: int) -> None:
    (RAW / "grid").mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        for r in ex.map(_prepare, [str(c) for c in Mission(DATA).target_channels]):
            rows.append(r)
    d = pd.DataFrame(rows, columns=["channel", "sd raw", "sd residual"])
    d["ratio"] = d["sd residual"] / d["sd raw"]
    d.to_parquet(RAW / "prepare.parquet")
    print(d.ratio.describe())


def episodes() -> pd.DataFrame:
    """One row per labelled event: start and end (s), class, category and labelled channels, in time order."""
    e = Mission(DATA).events
    d = (e.group_by("ID").agg(pl.col("StartTime").min().dt.epoch("s").alias("start"), pl.col("EndTime").max().dt.epoch("s").alias("end"),
                              pl.col("Class").first(), pl.col("Category").first(), pl.col("Channel").unique().sort().alias("channels"))
         .sort("start", "ID").to_pandas())
    d["seen"] = [c in set(d.Class[(d.end <= s).to_numpy()]) for c, s in zip(d.Class, d.start)]
    d["test"] = d.start >= SPLIT
    return d


def _index(t: np.ndarray) -> np.ndarray:
    return ((np.asarray(t, float) - grid_origin()) // BIN).astype(int)


def window(x: np.ndarray, a: int, b: int) -> np.ndarray:
    """x[a:b], NaN outside the data."""
    w = np.full(b - a, np.nan)
    lo, hi = max(a, 0), min(b, len(x))
    if hi > lo:
        w[lo - a: hi - a] = x[lo:hi]
    return w


def pair_channel(args) -> str:
    """Quality of every (query, earlier episode) pair on one channel -> raw/<tag>/<channel>.npz with q[view_pad_method] (n, n)."""
    ch, tag, start, end, views, pads, methods = args
    p = RAW / tag / f"{ch}.npz"
    if p.exists():
        return f"cached {ch}"
    t0, g = time.time(), np.load(RAW / "grid" / f"{ch}.npz")
    s, e, n = _index(start), _index(end) + 1, len(start)
    out = {}
    for view in views:
        x = g[view].astype(np.float64)
        for pad in pads:
            meth = [m for m in methods if m != "hmm" or pad == pads[-1]]
            Q = {m: np.full((n, n), np.nan, np.float32) for m in meth}
            size = np.full(n, np.nan, np.float32)
            ready: dict = {}
            for i in range(n):
                L = e[i] - s[i]
                m = int(round(pad * L))
                past = np.flatnonzero(e[:n] <= s[i])
                q = P.resample(window(x, s[i] - m, e[i] + m))[0]
                size[i] = np.sqrt(np.mean(q ** 2))
                if not len(past):
                    continue
                st = max(1, round((L + 2 * m) / 8))
                if (L, m) not in ready:                                   # past windows depend only on the length of the query
                    if len(ready) == 8:
                        ready.pop(next(iter(ready)))
                    at = (s[:, None] - m + np.array(SHIFTS) * st).ravel()
                    ready[(L, m)] = P.resample(np.stack([window(x, a, a + L + 2 * m) for a in at])), at + L + 2 * m
                W, stop = ready[(L, m)]
                k = (past[:, None] * len(SHIFTS) + np.arange(len(SHIFTS))).ravel()
                C = np.where((stop[k] > s[i])[:, None], np.nan, W[k])     # candidates end before the event starts
                for name in meth:
                    if name == "hmm":                                     # slow: only the plain alignment
                        Q[name][i, past] = P.quality(q, C[SHIFTS.index(0)::len(SHIFTS)], name)
                        continue
                    v = P.quality(q, C, name).reshape(len(past), -1)
                    Q[name][i, past] = np.fmax.reduce(v, axis=1)
            for name in meth:
                out[f"{view}_{pad:g}_{name}"] = Q[name]
            out[f"{view}_{pad:g}_size"] = size
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p.with_suffix(".tmp.npz"), **out)
    p.with_suffix(".tmp.npz").rename(p)
    return f"{ch} in {time.time() - t0:.0f} s"


def pairs(workers: int, tag: str = "pairs", start=None, end=None, limit: int | None = None,
          views=VIEWS, pads=PADS, methods=tuple(P.METHODS)) -> None:
    if start is None:
        d = episodes()
        start, end = d.start.to_numpy(float), d.end.to_numpy(float)
    chans = [str(c) for c in Mission(DATA).target_channels][:limit]
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        for k, m in enumerate(ex.map(pair_channel, [(c, tag, start, end, views, pads, methods) for c in chans]), 1):
            print(f"[{k}/{len(chans)}] {m}", flush=True)


def embed(tag: str, start: np.ndarray, end: np.ndarray, threads: int = 2) -> None:
    """Timestral-5M representation of every window and channel (128 points of the residual with 50 % context) -> (n, 47, d)."""
    from tsbench.models import build_model
    p = RAW / tag / "embeddings.npy"
    if p.exists():
        return
    model = build_model("timestral-5M", threads=threads, batch_size=256)
    model.enable_embeddings(4)
    s, e, E = _index(start), _index(end) + 1, []
    for c in Mission(DATA).target_channels:
        g = np.load(RAW / "grid" / f"{c}.npz")
        x, sc = g["residual"].astype(float), np.nan_to_num(g["scale"].astype(float), nan=1.0)
        m = np.round(0.5 * (e - s)).astype(int)
        W = np.concatenate([P.resample(window(x, a, b), 128) for a, b in zip(s - m, e + m)])
        sd = sc[np.clip(s // PER_DAY, 0, len(sc) - 1)]
        W = np.nan_to_num(W / np.where(sd > 0, sd, 1.0)[:, None])
        W = W + 1e-6 * np.random.default_rng(0).normal(size=W.shape)      # flat windows
        model.forecast(W, 32)
        E.append(model.last_embeddings[:, 0])
        print("embedded", c, flush=True)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, np.stack(E, 1).astype(np.float32))


# ============================================================ 1 and 2: does it recognise the event, and does it know when it does not?


def channel_vectors(start: np.ndarray, end: np.ndarray, pad: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """(n, 47) log-size of the residual in units of its usual size (which channels move, and how much), and (n, 47 * 9) window statistics
    of the residual in the same units, compressed. Both only use the window and earlier days."""
    from tsbench.athmos import _stats
    S, V, s, e = [], [], _index(start), _index(end) + 1
    for c in Mission(DATA).target_channels:
        g = np.load(RAW / "grid" / f"{c}.npz")
        x, sc = g["residual"].astype(float), g["scale"].astype(float)
        sd = np.nan_to_num(sc[np.clip(s // PER_DAY, 0, len(sc) - 1)], nan=0.0)
        F = np.zeros((len(s), 9))
        for i in range(len(s)):
            m = int(round(pad * (e[i] - s[i])))
            w = window(x, s[i] - m, e[i] + m)
            w = w[np.isfinite(w)]
            if len(w) and sd[i] > 0:
                F[i] = _stats(w[None])[0] / sd[i]
        S.append(np.log1p(F[:, 8]))
        V.append(np.arcsinh(F))
    return np.stack(S, 1), np.concatenate(V, 1)


def similarity(X: np.ndarray, past: np.ndarray) -> np.ndarray:
    """(n, n) similarity 1 / (1 + distance) between rows, NaN where the column is not in the past of the row."""
    n = (X * X).sum(1)
    D = np.sqrt(np.maximum(n[:, None] + n - 2 * X @ X.T, 0)) / np.sqrt(X.shape[1])
    return np.where(past, 1 / (1 + D), np.nan)


def load_pairs(tag: str, names: list[str]) -> tuple[dict, dict]:
    """Q[(view, pad, method)] (C, n, n) and size[(view, pad)] (C, n) in the units of the channel."""
    chans = [str(c) for c in Mission(DATA).target_channels]
    Z = [np.load(RAW / tag / f"{c}.npz") for c in chans]
    return ({tuple(k.split("_")): np.stack([z[k] for z in Z]) for k in Z[0].files if not k.endswith("size") and k.split("_")[2] in names},
            {tuple(k.split("_")[:2]): np.stack([z[k] for z in Z]) for k in Z[0].files if k.endswith("size")})


@functools.lru_cache
def usual_sizes() -> np.ndarray:
    """(C, days) usual size of the residual."""
    return np.stack([np.load(RAW / "grid" / f"{c}.npz")["scale"].astype(float) for c in Mission(DATA).target_channels])


def channel_weights(size: np.ndarray, start: np.ndarray, how: str) -> np.ndarray:
    """(C, n) weight of every channel in every query. `moving`: 1 when the window moves more than usual; `energy`: its size in units of
    the usual residual, capped at 20; `equal`: 1."""
    if how == "equal":
        return np.ones_like(size)
    day, sc = _index(start) // PER_DAY, usual_sizes()
    with np.errstate(all="ignore"):
        r = np.nan_to_num(size / sc[:, np.clip(day, 0, sc.shape[1] - 1)], nan=0.0, posinf=20.0)
    return np.minimum(r, 20.0) if how == "energy" else (r > 3.0).astype(float)


def fused(Q: np.ndarray, w: np.ndarray) -> np.ndarray:
    num, den = np.zeros(Q.shape[1:]), np.zeros(Q.shape[1:])
    for q, v in zip(Q, w):
        num += np.nan_to_num(q) * v[:, None]
        den += np.isfinite(q) * v[:, None]
    with np.errstate(all="ignore"):
        return np.where(den > 0, num / den, np.nan)


def reciprocal_ranks(Q: np.ndarray, k: int = 60) -> np.ndarray:
    """k / (k + rank) of every candidate in its channel, NaN where not comparable; its weighted mean is reciprocal-rank fusion."""
    o = np.argsort(-np.nan_to_num(Q, nan=-1.0), axis=2, kind="stable").astype(np.int32)
    r = np.empty_like(Q)
    np.put_along_axis(r, o, (k / (k + 1.0 + np.arange(Q.shape[2]))).astype(Q.dtype)[None, None, :], axis=2)
    return np.where(np.isfinite(Q), r, np.nan)


def recall_at(S: np.ndarray, cls: np.ndarray, k: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(class of the most similar past event, best similarity, hit at 1, hit at k) per query; no candidate counts as a miss."""
    A = np.nan_to_num(S, nan=-1.0)
    o = np.argsort(-A, axis=1, kind="stable")[:, :k]
    v = np.take_along_axis(A, o, 1)
    hit = (cls[o] == cls[:, None]) & (v >= 0)
    return np.where(v[:, 0] >= 0, cls[o[:, 0]], ""), v[:, 0], hit[:, 0], hit.any(1)


def macro(hit: np.ndarray, cls: np.ndarray) -> float:
    return float(pd.Series(hit.astype(float)).groupby(cls).mean().mean())


def auroc(score: np.ndarray, y: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, score)) if 0 < y.sum() < len(y) else np.nan


def month_bootstrap(a: np.ndarray, b: np.ndarray, start: np.ndarray, cls: np.ndarray, n: int = 2000) -> dict:
    """95 % intervals of a - b (top-1 and mean over classes), resampling calendar months."""
    m = pd.to_datetime(start, unit="s").to_period("M").astype(str).to_numpy()
    groups = [np.flatnonzero(m == u) for u in np.unique(m)]
    rng, d1, d2 = np.random.default_rng(0), [], []
    for _ in range(n):
        i = np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))])
        d1.append(a[i].mean() - b[i].mean())
        d2.append(macro(a[i], cls[i]) - macro(b[i], cls[i]))
    f = lambda v: f"[{np.quantile(v, .025):+.2f}, {np.quantile(v, .975):+.2f}]"  # noqa: E731
    return {"top-1 diff": a.mean() - b.mean(), "95 % CI": f(d1), "per-class diff": macro(a, cls) - macro(b, cls), "95 % CI ": f(d2)}


PAIR = "ensemble (DTW, APCA)"
BEFORE = (300, 900, 3600)          # s before the event in which a telecommand counts as its context


@functools.lru_cache
def telecommands() -> dict[str, np.ndarray]:
    p = RAW / "telecommands.npz"
    if not p.exists():
        np.savez(p, **C_.load(ROOT / "data/raw/ESA-Mission2/telecommands"))
    with np.load(p) as z:
        return {k: z[k] for k in z.files}


def with_commands(out: dict, t: np.ndarray, after: float, past: np.ndarray, names: tuple, train: np.ndarray) -> None:
    """Adds the similarity of the unusual telecommands before `t`, alone and averaged with other similarities (each over its usual best on 2000-2001)."""
    K = {b: C_.similarity(C_.surprise(telecommands(), t, b, after), past) for b in BEFORE}
    out["unusual telecommands"] = {f"{b // 60} min": k for b, k in K.items()}
    for n in names:
        mixed = {}
        for cfg, S in out[n].items():
            if "ranks" not in cfg:
                scale = np.nanmedian(np.nanmax(np.where(np.isfinite(S[train]), S[train], 0), 1)) or 1.0
                mixed |= {f"{cfg}, {b // 60} min": S / scale + k for b, k in K.items()}
        out[f"{n} + telecommands"] = mixed




def ensemble(keep: dict, members: tuple, train: np.ndarray) -> dict[str, np.ndarray]:
    """Mean quality of the matchers, each in units of its usual best quality on 2000-2001. keep[(method, view, pad, weights)]."""
    out = {}
    for k in dict.fromkeys(k[1:] for k in keep if k[0] == members[0]):
        q = {m: keep[(m, *k)] for m in members}
        lev = {m: float(np.nanmedian(np.nanmax(np.where(np.isfinite(q[m][train]), q[m][train], 0), 1))) or 1.0 for m in q}
        out[f"{k[0]}, pad {k[1]}, {k[2]}"] = np.mean([q[m] / lev[m] for m in q], 0)
    return out


def candidates(d: pd.DataFrame, tag: str) -> dict[str, dict[str, np.ndarray]]:
    """name -> {configuration: (n, n) similarity}. Every configuration of a name competes on 2000-2001 only."""
    n, start, end = len(d), d.start.to_numpy(float), d.end.to_numpy(float)
    past = end[None, :] <= start[:, None]
    out: dict = {}
    if "channels" in d:                       # uses the labelled channels of the query: not available to an operator
        chans = [str(c) for c in Mission(DATA).target_channels]
        L = np.array([[c in set(v) for c in chans] for v in d.channels], float)
        inter = L @ L.T
        S = np.where(past, inter / (L.sum(1)[:, None] + L.sum(1) - inter), np.nan)
        cls = d.Class.to_numpy(str)
        for i in range(n):                    # many events share the same channels: ties go to the most common class among them
            if past[i].any():
                j = np.flatnonzero(S[i] >= np.nanmax(S[i]) - 1e-9)
                S[i, j] += 1e-6 * pd.Series(cls[j]).map(pd.Series(cls[j]).value_counts()).to_numpy()
        out["labelled channel set (oracle)"] = {"": S}
    # Controls: what the limits of the label or the clock already give away.
    out["duration only (control)"] = {"": similarity(np.log(end - start + 1.0)[:, None], past)}
    h = 2 * np.pi * (start % 86400) / 86400
    out["time of day only (control)"] = {"": similarity(np.c_[np.cos(h), np.sin(h)], past)}
    P_ = {pad: channel_vectors(start, end, pad) for pad in PADS}
    out["which channels move"] = {f"pad {p}": similarity(v[0], past) for p, v in P_.items()}
    out["window statistics"] = {f"pad {p}": similarity(v[1], past) for p, v in P_.items()}
    emb = RAW / tag / "embeddings.npy"
    if emb.exists():
        E = np.load(emb)
        E = (E - np.nanmean(E[~d.test], 0)) / np.maximum(np.nanstd(E[~d.test], 0), 1e-6)
        out["Timestral-5M embedding"] = {"": similarity(np.nan_to_num(E.reshape(n, -1)), past)}
    keep: dict = {}
    for m in P.METHODS:
        Q, size = load_pairs(tag, [m])
        if not Q:
            continue
        for (view, pad, _), q in Q.items():
            rr = reciprocal_ranks(q)
            for how in ("equal", "moving", "energy"):
                w = channel_weights(size[(view, pad)], start, how)
                out.setdefault(m, {})[f"{view}, pad {pad}, {how}"] = keep[(m, view, pad, how)] = fused(q, w)
                out[m][f"{view}, pad {pad}, {how}, ranks"] = fused(rr, w)
    out["ensemble (DTW, APCA, GMM)"] = ensemble(keep, P.ENSEMBLE, ~d.test.to_numpy())
    out[PAIR] = ensemble(keep, ("dtw", "apca"), ~d.test.to_numpy())
    with_commands(out, start, 60.0, past, ("which channels move", *(["dtw"] if "dtw" in out else [])), ~d.test.to_numpy())
    return out


def evaluate(d: pd.DataFrame, tag: str) -> tuple[pd.DataFrame, dict]:
    """Choose each configuration on 2000-2001 (mean of top-1 and per-class recall) and measure on 2002-2003."""
    cls, seen, test = d.Class.to_numpy(str), d.seen.to_numpy(), d.test.to_numpy()
    tr, te = seen & ~test, seen & test
    rows, best = [], {}
    n = len(d)
    major = [pd.Series(cls[(d.end <= s).to_numpy()]).mode().iloc[0] if (d.end <= s).any() else "" for s in d.start]
    prev = [cls[np.flatnonzero((d.end <= s).to_numpy())[-1]] if (d.end <= s).any() else "" for s in d.start]
    fixed = {"most common class so far": np.array(major), "class of the previous event": np.array(prev)}
    for name, p in fixed.items():
        rows.append({"method": name, "chosen on 2000-2001": "", "top-1": (p == cls)[te].mean(), "per class": macro((p == cls)[te], cls[te]),
                     "top-1, 2000-2001": (p == cls)[tr].mean()})
    for name, C in candidates(d, tag).items():
        def crit(S):
            h = recall_at(S, cls)[2]
            return h[tr].mean() + macro(h[tr], cls[tr])
        cfg = max(C, key=lambda c: crit(C[c]))
        pred, conf, h1, h3 = recall_at(C[cfg], cls)
        best[name] = {"cfg": cfg, "S": C[cfg], "pred": pred, "conf": conf, "hit": h1}
        # Threshold with 90 % correct "this is class X again" claims on 2000-2001 (first occurrences count as wrong claims).
        o = np.argsort(-conf[~test])
        prec = np.cumsum(h1[~test][o]) / np.arange(1, len(o) + 1)
        ok = np.flatnonzero((prec >= 0.9) & (np.arange(len(o)) >= 19))
        th = conf[~test][o][ok[-1]] if len(ok) else np.inf
        say = test & (conf >= th)
        rows.append({"method": name, "chosen on 2000-2001": cfg, "top-1": h1[te].mean(), "top-3": h3[te].mean(),
                     "per class": macro(h1[te], cls[te]), "top-1, 2000-2001": h1[tr].mean(),
                     "seen/new AUROC": auroc(conf, seen), "claims": say[test].mean(), "correct claims": h1[say].mean() if say.any() else np.nan,
                     "first-time events": int((test & ~seen).sum()), "wrongly recognised": int((say & ~seen).sum())})
    return pd.DataFrame(rows), best


# ============================================================ 3: scan of the whole past, one channel (as in the paper)

SCAN_METHODS = ("euclid", "haar", "dtw", "apca", "gmm")
OVERLAP = 0.4


def spread_out(q: np.ndarray, s: np.ndarray, L: int, k: int) -> list[int]:
    """Best k candidates that do not overlap each other."""
    out: list[int] = []
    for i in np.argsort(-np.nan_to_num(q, nan=-1.0), kind="stable"):
        if not np.isfinite(q[i]) or len(out) == k:
            break
        if all(abs(s[i] - s[j]) >= L for j in out):
            out.append(int(i))
    return out


def _scan(args) -> list[dict]:
    i, ch, true, other = args
    p = RAW / "scan" / f"{i}.parquet"
    if p.exists():
        return []
    d = episodes()
    a, b = _index([d.start[i]])[0], _index([d.end[i]])[0] + 1
    L, g, rows, Q, sc = b - a, np.load(RAW / "grid" / f"{ch}.npz"), [], {}, None

    def covered(s, ids):
        c = np.zeros(len(s), bool)
        for j in ids:
            x, y = _index([d.start[j]])[0], _index([d.end[j]])[0] + 1
            o = np.minimum(s + L, y) - np.maximum(s, x)
            c |= o >= OVERLAP * min(L, y - x)
        return c

    for view in VIEWS:
        x = g[view].astype(float)
        for m in SCAN_METHODS:
            s, q, _ = P.scan(x, a, b, m)
            Q[(view, m)] = q
        sc = np.mean([Q[(view, m)] / max(np.nanquantile(Q[(view, m)], 0.999), 1e-6) for m in P.ENSEMBLE], 0)
        for m, q in [(m, Q[(view, m)]) for m in SCAN_METHODS] + [("ensemble", sc)]:
            same, lab, ok = covered(s, true), covered(s, other), np.isfinite(q)
            top = spread_out(q, s, L, 10)
            r = {"event": d.ID[i], "Class": d.Class[i], "channel": ch, "view": view, "method": m, "minutes": L, "past events": len(true),
                 "AUROC": auroc(q[ok], same[ok]) if ok.any() else np.nan, "chance": same[ok].mean() if ok.any() else np.nan}
            for k in (1, 3, 10):
                r |= {f"P@{k}": same[top[:k]].sum() / min(k, max(len(true), 1)), f"any event@{k}": (same | lab)[top[:k]].mean() if top else 0.0}
            rows.append(r)
    p.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(p)
    return rows


def scan_history(workers: int, per_class: int = 8) -> None:
    d = episodes()
    size = np.stack([np.load(RAW / "pairs" / f"{c}.npz")["residual_0_size"] for c in Mission(DATA).target_channels])
    w = channel_weights(size, d.start.to_numpy(float), "energy")
    chans = np.array([str(c) for c in Mission(DATA).target_channels])
    pick = [i for _, g in d[d.test & d.seen].groupby("Class") for i in g.sample(min(len(g), per_class), random_state=0).index]
    jobs = []
    for i in pick:
        ch = chans[int(np.argmax(w[:, i]))]                               # the channel that moves most, not a labelled one
        past = np.flatnonzero((d.end <= d.start[i]).to_numpy() & np.array([ch in set(c) for c in d.channels]))
        same = [int(j) for j in past if d.Class[j] == d.Class[i]]
        if same:
            jobs.append((int(i), str(ch), same, [int(j) for j in past if d.Class[j] != d.Class[i]]))
    print(len(jobs), "queries of", len(pick), flush=True)
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        for k, _ in enumerate(ex.map(_scan, jobs), 1):
            if k % 10 == 0:
                print(f"[{k}/{len(jobs)}] scanned", flush=True)


# ============================================================ 6: does a slow drift remind of an earlier one?

DRIFT_D = 28
DRIFT_SLOPES = (0.05, 0.1, 0.2)


def _drift(args) -> list[dict]:
    h, seeds = args
    z = np.load(ROOT / "results/change/slow/raw/hourly.npz")
    x = z["X"][:, [str(c) for c in z["chans"]].index(h["channel"])]
    day0 = int(np.ceil((z["tb"][0] - 3600) / 86400))
    k = int(day0 * 86400 - (z["tb"][0] - 3600)) // 3600
    y = np.nanmedian(x[k:k + (len(x) - k) // 24 * 24].reshape(-1, 24), 1)
    t0, rows = int(h["t0"] // 86400) - day0, []
    a, b = t0, t0 + DRIFT_D                                                # the operator asks after 28 days of drift
    if t0 < 150:
        return rows
    for seed in range(seeds):
        rng = np.random.default_rng([seed, t0])
        dur, factor, sign = int(rng.integers(20, 46)), rng.uniform(0.6, 1.6), rng.choice([-1.0, 1.0])
        at = int(rng.integers(10, t0 - 60 - dur))
        for slope in DRIFT_SLOPES:
            for planted in (True, False):
                v = y.copy()
                v[a:b] += sign * slope * h["sigma"] * np.arange(1, DRIFT_D + 1)
                if planted:                                                # earlier drift, other slope and length, then repaired
                    v[at:at + dur] += sign * factor * slope * h["sigma"] * np.arange(1, dur + 1)
                for shape in (False, True):
                    for m in ("euclid", "dtw", "apca", "haar", "gmm") + (() if shape else ("slope",)):
                        s = np.arange(0, a - DRIFT_D + 1)
                        W = P.resample(np.lib.stride_tricks.sliding_window_view(v[:a], DRIFT_D)[s])
                        q = P.resample(v[a:b])[0]
                        if shape:                                          # compare the shape only
                            W, q = W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-12), q / np.linalg.norm(q)
                        if m == "slope":                                   # simple rival: past stretch with the most similar straight trend
                            u = np.linspace(-1, 1, P.N_POINTS)
                            Q = np.clip(1 - np.abs(W @ u - q @ u) / max(abs(q @ u), 1e-12), 0, 1)
                        else:
                            Q = P.quality(q, W, m)
                        top = spread_out(Q, s, DRIFT_D, 3)
                        o = [min(j + DRIFT_D, at + dur) - max(j, at) >= OVERLAP * min(dur, DRIFT_D) for j in s[top]]
                        rows.append({"host": h["host"], "channel": h["channel"], "seed": seed, "slope": slope, "planted": planted,
                                     "chance": min(1.0, 2 * (1 - OVERLAP) * min(dur, DRIFT_D) / len(s) + abs(dur - DRIFT_D) / len(s)),
                                     "method": m + (" (shape only)" if shape else ""), "quality": float(Q[top[0]]) if top else np.nan,
                                     "hit@1": bool(o[:1] == [True]), "hit@3": any(o)})
    return rows


def drifts(workers: int, seeds: int = 3) -> None:
    H = pd.read_parquet(ROOT / "results/change/slow/hosts.parquet")
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        R = [r for rs in ex.map(_drift, [(h, seeds) for h in H.to_dict("records")]) for r in rs]
    pd.DataFrame(R).to_parquet(RAW / "drifts.parquet")
    print(len(R), "rows")


# ============================================================ 4: real alarms instead of labelled limits

MIN_CHANNELS = 2                  # channels alarming at once that make an episode
BEFORE_S, AFTER_S, LONGEST_S = 15 * 60, 45 * 60, 6 * 3600


def _channel_alarms(ch: str) -> np.ndarray:
    """E3 alarms of Timestral-5M on one channel (k = 3, gaps under 10 min joined)."""
    import run_full_mission as fm
    from tsbench.metrics import alarm_intervals, online_quantile_threshold
    t = pl.read_parquet(DATA / "channels" / f"{ch}.parquet", columns=["time"])["time"].dt.epoch("us").to_numpy() / 1e6
    s = pl.read_parquet(ROOT / f"results/raw/full_mission/timestral-5M-ctx2048-h1024/{ch}.parquet", columns=["score"])["score"].to_numpy()
    s, t = s[fm.CTX_PAD:], t[fm.CTX_PAD:]
    return alarm_intervals(s > online_quantile_threshold(s, t, k=3.0, warmup_s=fm.WARMUP_S), t, 18.0, 600)


def alarm_episodes(workers: int = 2) -> pd.DataFrame:
    """Moments when at least MIN_CHANNELS channels alarm (gaps under 30 min joined). The query is the window the operator would look at:
    15 min before the alarm to 45 min after (or its end, at most 6 h). `Class` is that of the labelled event it overlaps most, or "none"."""
    from tsbench.metrics import alarm_intervals
    p = RAW / "alarms" / "intervals.npz"
    if not p.exists():
        chans = [str(c) for c in Mission(DATA).target_channels]
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
            A = dict(zip(chans, ex.map(_channel_alarms, chans)))
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(p, **A)
    z, n = np.load(p), np.zeros(1280 * PER_DAY, int)
    for c in z.files:
        for s, e in z[c]:
            n[int((s - grid_origin()) // BIN): int((e - grid_origin()) // BIN) + 1] += 1
    E = alarm_intervals(n >= MIN_CHANNELS, grid_origin() + BIN * np.arange(len(n)), BIN, 1800)
    d = pd.DataFrame({"alarm": E[:, 0], "start": E[:, 0] - BEFORE_S, "end": np.clip(E[:, 1], E[:, 0] + AFTER_S, E[:, 0] + LONGEST_S)})
    ev = episodes()
    o = np.minimum(d.end.to_numpy()[:, None], ev.end.to_numpy()) - np.maximum(d.start.to_numpy()[:, None], ev.start.to_numpy())
    j = o.argmax(1)
    hit = o[np.arange(len(d)), j] > 0
    d["Class"], d["event"] = np.where(hit, ev.Class.to_numpy(str)[j], "none"), np.where(hit, j, -1)
    d["Category"] = np.where(hit, ev.Category.to_numpy(str)[j], "none")
    d["ID"], d["test"] = np.arange(len(d)), d.start >= SPLIT
    # Seen: an earlier alarm of the same class, from a different event.
    c, v, st, en = d.Class.to_numpy(str), d.event.to_numpy(), d.start.to_numpy(), d.end.to_numpy()
    d["seen"] = [bool(((c == c[i]) & (en <= st[i]) & (v != v[i])).any()) and c[i] != "none" for i in range(len(d))]
    return d


ALARM_VIEW, ALARM_PAD, ALARM_METHODS = "raw", 0.0, ("euclid", "dtw", "apca")  # view chosen on labelled events of 2000-2001


def alarms(workers: int) -> None:
    d = alarm_episodes(workers)
    pairs(workers, "alarms", d.start.to_numpy(float), d.end.to_numpy(float), None, (ALARM_VIEW,), (ALARM_PAD,), ALARM_METHODS)


def evaluate_alarms() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The operator's case: the query is an alarm, its limits and channels come from the detector, and most alarms have no label.

    Past alarms with a label are assumed reviewed. "none" only means that ESA-ADB has no annotation there: it is not a review. Other alarms of the same event are not candidates (that would be too
    easy). A claim "this is class X again" needs a labelled best match over a threshold that gives 90 % correct claims on 2000-2001."""
    d = alarm_episodes()
    cls, ev, test, seen = d.Class.to_numpy(str), d.event.to_numpy(), d.test.to_numpy(), d.seen.to_numpy()
    cat, start, end = d.Category.to_numpy(str), d.start.to_numpy(float), d.end.to_numpy(float)
    past = (end[None, :] <= start[:, None]) & ~((ev[None, :] == ev[:, None]) & (ev[:, None] >= 0))
    first = np.zeros(len(d), bool)                                        # one query per event: its first alarm
    first[d[d.event >= 0].drop_duplicates("event").index] = True
    query = first | (ev < 0)
    C, keep = {}, {}
    for pad in PADS:
        v = channel_vectors(start, end, pad)
        for name, X in zip(("which channels move", "window statistics"), v):
            C.setdefault(name, {})[f"pad {pad}"] = similarity(X, past)
    for m in ALARM_METHODS:
        Q, size = load_pairs("alarms", [m])
        for (view, pad, _), q in Q.items():
            for how in ("equal", "moving", "energy"):
                keep[(m, view, pad, how)] = np.where(past, fused(q, channel_weights(size[(view, pad)], start, how)), np.nan)
                C.setdefault(m, {})[f"{view}, pad {pad}, {how}"] = keep[(m, view, pad, how)]
    C[PAIR] = ensemble(keep, ("dtw", "apca"), ~test)
    with_commands(C, d.alarm.to_numpy(float), 0.0, past, ("which channels move", "dtw"), ~test)
    rows, silence, best = [], [], {}
    major = np.array([pd.Series(cls[past[i] & (cls != "none")]).mode().iloc[0] if (past[i] & (cls != "none")).any() else "" for i in range(len(d))])
    te = query & seen & test
    top3 = np.array([cls[i] in pd.Series(cls[past[i] & (cls != "none")]).value_counts().index[:3] for i in range(len(d))])
    rows.append({"method": "most common class so far", "top-1": (major == cls)[te].mean(), "per class": macro((major == cls)[te], cls[te]),
                 "top-3": top3[te].mean(), "top-3 per class": macro(top3[te], cls[te])})
    for name, S in C.items():
        tr = query & seen & ~test

        def crit(c):
            h = recall_at(S[c], cls)[2]
            return h[tr].mean() + macro(h[tr], cls[tr])
        cfg = max(S, key=crit)
        pred, conf, hit, h3 = recall_at(S[cfg], cls)
        claim = (pred != "none") & (pred != "")
        t = np.flatnonzero(query & ~test & claim)
        o = t[np.argsort(-conf[t])]
        ok = np.flatnonzero((np.cumsum(hit[o]) / np.arange(1, len(o) + 1) >= 0.9) & (np.arange(len(o)) >= 19))
        th = conf[o][ok[-1]] if len(ok) else np.inf
        say, q = claim & (conf >= th), query & test
        best[name] = {"cfg": cfg, "S": S[cfg], "pred": pred, "conf": conf, "hit": hit, "say": say}
        rows.append({"method": name, "chosen on 2000-2001": cfg, "top-1": hit[te].mean(), "top-3": h3[te].mean(), "per class": macro(hit[te], cls[te]),
                     "top-3 per class": macro(h3[te], cls[te]), "any claim correct": hit[q & claim].mean(), "claims, seen events": say[te].mean(),
                     "claims, unlabelled": say[q & (cls == "none")].mean(), "claims, first-time events": f"{(say & q & (ev >= 0) & ~seen).sum()} of "
                     f"{(q & (ev >= 0) & ~seen).sum()}", "correct claims": hit[q & say].mean() if (q & say).any() else np.nan, "n claims": int((q & say).sum())})
        # ESA requirement R7: a repeated nominal class should not alarm again. What would silencing do? Only measured, never applied.
        nominal = np.isin(pred, np.unique(cls[cat == "rare event"]))
        for rule, z in (("claims a known nominal class", say & nominal), ("best match is nominal, any similarity", claim & nominal)):
            silence.append({"method": name, "silenced when": rule, "alarms silenced, test": z[test].mean(),
                            "nominal repeats silenced": z[test & seen & (cat == "rare event")].mean(), "unlabelled silenced": z[test & (cls == "none")].mean(),
                            "first-time nominal silenced": f"{(z & test & ~seen & (cat == 'rare event')).sum()} of {(test & ~seen & (cat == 'rare event')).sum()}",
                            "anomaly alarms silenced, 2000-2003": f"{(z & (cat == 'anomaly')).sum()} of {(cat == 'anomaly').sum()}",
                            "anomalies fully silenced": f"{int(pd.Series(z[cat == 'anomaly']).groupby(ev[cat == 'anomaly']).all().sum())} of "
                                                        f"{len(np.unique(ev[cat == 'anomaly']))}"})
    boot = pd.DataFrame([{"a": a, "b": b} | month_bootstrap(best[a]["hit"][te], best[b]["hit"][te], start[te], cls[te])
                         for a in (*ALARM_METHODS, PAIR, "dtw + telecommands", "which channels move + telecommands") for b in ("which channels move", "window statistics")])
    return pd.DataFrame(rows), pd.DataFrame(silence), boot


def command_context() -> pd.DataFrame:
    """Share of episodes with an unusual telecommand just before, against moments of the day without any episode (same clock time, 1 to 28
    days away)."""
    ev, al, rng = episodes(), alarm_episodes(), np.random.default_rng(0)
    s, e = ev.start.to_numpy(float), ev.end.to_numpy(float)
    rows = []

    def quiet(t):
        out = []
        for u in t:
            for v in rng.permutation(np.r_[-28:0, 1:29])[:20]:
                w = u + 86400 * v
                if w > s.min() and not ((s < w + 3600) & (e > w - 3600)).any():
                    out.append(w)
                    break
        return np.array(out)

    sets = {f"labelled, {c}": (g.start.to_numpy(float), 60.0) for c, g in ev.groupby("Category")}
    f = al[al.event >= 0].drop_duplicates("event")
    sets |= {f"alarm, {c}": (g.alarm.to_numpy(float), 0.0) for c, g in f.groupby("Category")}
    sets["alarm, unlabelled"] = al[al.event < 0].alarm.to_numpy(float), 0.0
    for name, (t, after) in sets.items():
        q = quiet(t)
        for b in BEFORE:
            x, y = ((C_.surprise(telecommands(), v, b, after) > 0).any(1) for v in (t, q))
            rows.append({"episodes": name, "n": len(t), "minutes before": b // 60, "with an unusual command": x.mean(), "quiet moments": y.mean()})
    return pd.DataFrame(rows)


def attribution() -> pd.DataFrame:
    """Which channel should the operator look at first? Channels ranked at the alarm against the channels of the label (2002-2003, first alarm
    of each event)."""
    ev, al = episodes(), alarm_episodes()
    chans = [str(c) for c in Mission(DATA).target_channels]
    f = al[(al.event >= 0) & al.test].drop_duplicates("event")
    truth = np.array([[c in set(ev.channels[j]) for c in chans] for j in f.event])
    s = f.start.to_numpy(float)
    size = channel_vectors(s, f.end.to_numpy(float), 0.0)[0]
    jump, a, b, m0 = [], _index(s), _index(f.end.to_numpy(float)) + 1, _index(s - 6 * 3600)
    for c in chans:                                                       # largest departure from the 6 h before, in units of their spread
        x = np.load(RAW / "grid" / f"{c}.npz")["raw"].astype(float)
        v = []
        for i in range(len(s)):
            p, w = window(x, m0[i], a[i]), window(x, a[i], b[i])
            med = np.nanmedian(p)
            iqr = np.subtract(*np.nanpercentile(p, (75, 25)))
            v.append(np.nanmax(np.abs(w - med)) / (iqr or np.nanstd(p) or np.inf))
        jump.append(np.nan_to_num(v, nan=0.0))
    known = ev[~ev.test]
    prior = np.array([[c in set(v) for c in chans] for v in known.channels]).mean(0)
    rank = {"size of the departure from the daily profile": size, "largest jump from the last 6 h (as BARO)": np.stack(jump, 1),
            "channels most often labelled in 2000-2001": np.tile(prior, (len(s), 1)),
            "chance": np.random.default_rng(0).random(size.shape)}
    rows = []
    for n, v in rank.items():
        o = np.argsort(-v, axis=1, kind="stable")
        t = np.take_along_axis(truth, o, 1)
        ap = [(np.cumsum(r) / np.arange(1, len(r) + 1))[r].mean() for r in t if r.any()]
        k = t[truth.any(1)]
        rows.append({"ranking": n, "events": len(ap), "first channel right": k[:, 0].mean(), "right among the first 3": k[:, :3].mean(),
                     "average precision": np.mean(ap), "per class": pd.Series(ap).groupby(f.Class.to_numpy()[truth.any(1)]).mean().mean()})
    return pd.DataFrame(rows)


def report() -> None:
    from bench_change import md
    d, T = episodes(), []
    cls, te = d.Class.to_numpy(str), (d.seen & d.test).to_numpy()
    R, best = evaluate(d, "pairs")
    T.append(("Does it recognise the event? (labelled limits, queries of 2002-2003)", R))
    names = [m for m in best if m in P.METHODS or m.startswith(("ensemble", "Timestral")) or "telecommands" in m]
    T.append(("Difference with simple comparisons, calendar-month bootstrap", pd.DataFrame(
        [{"a": a, "b": b} | month_bootstrap(best[a]["hit"][te], best[b]["hit"][te], d.start.to_numpy(float)[te], cls[te])
         for a in names for b in ("labelled channel set (oracle)", "which channels move", "window statistics")])))
    rng, neg = np.random.default_rng(0), []
    for a in names:                                                       # negative control: the names of past episodes are shuffled
        v = []
        for _ in range(20):
            o = np.argsort(-np.nan_to_num(best[a]["S"][te], nan=-1.0), axis=1, kind="stable")[:, 0]
            v.append((rng.permutation(cls)[o] == cls[te]).mean())
        neg.append({"method": a, "top-1 with shuffled classes": np.mean(v)})
    T.append(("Negative control", pd.DataFrame(neg)))
    top = max(names, key=lambda a: R.set_index("method").loc[a, "top-1, 2000-2001"])
    g = pd.DataFrame({"Class": cls[te], "Category": d.Category.to_numpy(str)[te], "hit": best[top]["hit"][te]})
    T.append((f"By class, {top}", g.groupby(["Class", "Category"]).hit.agg(["size", "mean"]).reset_index()))
    if list((RAW / "scan").glob("*.parquet")):
        s = pd.concat([pd.read_parquet(f) for f in (RAW / "scan").glob("*.parquet")])
        num = [c for c in s if c in ("AUROC", "chance") or "@" in c]
        m = s.groupby(["view", "method", "Class"])[num].mean().groupby(["view", "method"]).mean().reset_index()
        T.append((f"Scan of the whole past of one channel ({s.event.nunique()} queries, mean over classes)", m))
    if (RAW / "drifts.parquet").exists():
        s = pd.read_parquet(RAW / "drifts.parquet")
        m = s[s.planted].groupby(["method", "slope"])[["hit@1", "hit@3", "chance"]].mean()
        m["planted/not AUROC"] = [auroc(x.quality.fillna(0).to_numpy(), x.planted.to_numpy()) for _, x in s.groupby(["method", "slope"])]
        T.append(("Slow drift repeated in the same channel", m.reset_index()))
    T += [("Unusual telecommands just before", command_context()), ("Which channel to look at first (alarms)", attribution())]
    chans = [str(c) for c in Mission(DATA).target_channels]
    if all((RAW / "alarms" / f"{c}.npz").exists() for c in chans):
        A, S, B = evaluate_alarms()
        T += [("Operator's case: queries are alarms (2002-2003)", A), ("Difference with simple comparisons, alarms", B),
              ("What silencing repeated alarms would do (measured, not applied)", S)]
    text = "# Pattern memory on Mission 2\n\n" + "\n\n".join(f"## {t}\n\n{md(x.round(3), index=False)}" for t, x in T) + "\n"
    (OUT / "tables.md").write_text(text)
    print(text)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("prepare", "pairs", "embed", "scan", "drifts", "alarms", "report"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    if a.cmd == "prepare":
        prepare(a.workers)
    elif a.cmd == "pairs":
        pairs(a.workers, limit=a.limit)
    elif a.cmd == "embed":
        d = episodes()
        embed("pairs", d.start.to_numpy(float), d.end.to_numpy(float), a.workers)
    elif a.cmd == "scan":
        scan_history(a.workers)
    elif a.cmd == "drifts":
        drifts(a.workers)
    elif a.cmd == "alarms":
        alarms(a.workers)
    else:
        report()


if __name__ == "__main__":
    main()
