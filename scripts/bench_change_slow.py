"""E4 follow-up: drifts that take weeks (predictive maintenance), one channel at a time, 1-h means.

The main E4 watches 7 days, so its slowest ramp adds up to 1.75 sigma. Here ramps of 0.02, 0.05 and 0.1 sigma/day, in both
directions, are injected and watched for 60 days. Hosts are windows of real telemetry without labelled anomalies (up to 3
per channel, no overlap within a channel); channels, not windows, are split into calibration and test.

    [t0 - 88 d, t0 - 62 d)  reference bank of the detectors fitted once (never updated)
    [t0 - 61 d, t0 - 1 d)   nominal days where every channel sets its own silent threshold
    [t0, t0 + 60 d)         ramp, or nothing (null twin: false alarms, and which alarms do not come from the ramp)

The margin over the channel threshold is the smallest one that reaches the false-alarm target on the calibration channels.

Peer reference (`peers`): each channel is predicted from the other channels at the same hour and the difference is watched,
so that a movement shared by the channels cancels. Fitted once on the reference bank. `peer-auto` keeps, for each channel, whichever of
the raw series, ridge and top5 moves least in the nominal calibration days; `peer-top5far` leaves out near-copies of the channel
(|r| > 0.95), which a real fault would probably move too. Only the watched channel gets the ramp.

    python scripts/bench_change_slow.py build | run [--workers 6] | peers | report
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_change_dmd as bd  # noqa: E402  (sets one BLAS thread per process)
import bench_change as bc  # noqa: E402
import bench_change_baselines as bb  # noqa: E402
from tsbench.changepoint import increments, standardise  # noqa: E402
from tsbench.data import Mission  # noqa: E402
from tsbench.dmd import delay_matrix, fit_dmd  # noqa: E402
from tsbench.engine import aggregate  # noqa: E402
from tsbench.inject import host_stats  # noqa: E402

DAY, HOUR = bc.DAY, 3600
SOUT = bc.OUT / "slow"
SRAW = SOUT / "raw"
BACK_D, CAL_D, POST_D = 98, 61, 60
SLOPES = (0.02, 0.05, 0.1)
PER_CHANNEL = 3
TARGETS = {"1/30d": 1 / 30, "1/100d": 1 / 100}
REFS = ("pca-fixed26", "mann-kendall28")
STEADY = 3.0  # sigma


def channel_hosts(args) -> list[dict]:
    """Up to PER_CHANNEL random, non-overlapping windows of one channel, saved as hourly means."""
    n, ch, seed = args
    rng, m = np.random.default_rng([seed, n]), Mission(bc.DATA)
    ev = m.events.filter((pl.col("Category") == "anomaly") & (pl.col("Channel") == ch))
    s, e = ev["StartTime"].dt.epoch("s").to_numpy(), ev["EndTime"].dt.epoch("s").to_numpy()
    lo, hi = bc._epoch(m.sampling["t_min"].min()), bc._epoch(m.sampling["t_max"].max())
    df = m.channel(ch)
    t, x = df["time"].dt.epoch("us").to_numpy() / 1e6, df["value"].to_numpy().astype(np.float64)
    bidx, mean, _, _ = aggregate(t, x, HOUR)
    rows = []
    for t0 in rng.permutation(np.arange(np.ceil(lo / DAY) + BACK_D, hi // DAY - POST_D)) * DAY:
        w = (t0 - BACK_D * DAY, t0 + POST_D * DAY)
        if len(rows) == PER_CHANNEL:
            break
        if ((e > w[0]) & (s < w[1])).any() or any(abs(t0 - r["t0"]) < (BACK_D + POST_D) * DAY for r in rows):
            continue
        k = (bidx >= w[0] // HOUR) & (bidx < w[1] // HOUR)
        grid = np.arange(int(w[0] // HOUR), int(w[1] // HOUR))
        if k.sum() < 0.9 * len(grid) or np.diff(bidx[k]).max() > 24:
            continue
        j = np.searchsorted(t, [t0 - 28 * DAY, t0])
        st = host_stats(t[slice(*j)], x[slice(*j)], t0)
        if not st["sigma"] > 0:
            continue
        y = np.full(len(grid), np.nan)
        y[bidx[k] - grid[0]] = mean[k]
        hid = f"{ch.replace('channel_', 'c')}w{len(rows)}"
        np.savez(SRAW / "hosts" / f"{hid}.npz", tb=(grid + 1.0) * HOUR, y=bb._ffill(y))
        rows.append({"host": hid, "channel": ch, "t0": float(t0), "sigma": st["sigma"], "kind": "synthetic",
                     "split": "calib" if n % 2 == 0 else "test"})
    return rows


def build(workers: int, seed: int = 0) -> None:
    (SRAW / "hosts").mkdir(parents=True, exist_ok=True)
    chans = np.random.default_rng(seed).permutation(Mission(bc.DATA).target_channels)
    H = []
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:  # Polars hangs in forked children
        for r in ex.map(channel_hosts, [(n, str(c), seed) for n, c in enumerate(chans)]):
            H += r
            print(len(H), "hosts", flush=True)
    H = pd.DataFrame(H)
    H.to_parquet(SOUT / "hosts.parquet")
    print(H.groupby("split").agg(hosts=("host", "size"), channels=("channel", "nunique")))


def scenarios(H: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for h in H.host:
        rows.append({"sid": f"{h}-null", "host": h, "kind": "null", "mag": 0.0, "sign": 0.0})
        rows += [{"sid": f"{h}-{m:g}{'+' if s > 0 else '-'}", "host": h, "kind": "ramp", "mag": m, "sign": s}
                 for m in SLOPES for s in (1.0, -1.0)]
    return pd.DataFrame(rows)


def mann_kendall(tb: np.ndarray, y: np.ndarray, window: int = 28) -> np.ndarray:
    """Mann-Kendall z of the last `window` daily medians, given at the first step after each day ends (NaN elsewhere)."""
    day = np.floor((tb - 1) / DAY).astype(int)
    first = np.flatnonzero(np.diff(day)) + 1
    med = np.array([np.median(p) for p in np.split(y, first)])
    z, sd = np.full(len(y), np.nan), np.sqrt(window * (window - 1) * (2 * window + 5) / 18)
    iu = np.triu_indices(window, 1)
    for i, step in enumerate(first):              # days 0..i are complete at `step`
        if i + 1 >= window:
            w = med[i + 1 - window:i + 1]
            z[step] = np.sign(w[iu[1]] - w[iu[0]]).sum() / sd
    return z


def hourly_profile(tb: np.ndarray, y: np.ndarray, anchor: int, bank_d: int) -> np.ndarray:
    """z against the median and MAD of the bank at each hour of the day (never updated)."""
    m, hod = bb._bank_mask(tb, anchor, bank_d), ((tb // HOUR) % 24).astype(int)
    med = np.array([np.median(y[m & (hod == k)]) for k in range(24)])
    r = y - med[hod]
    return r / (1.4826 * np.median(np.abs(r[m])) or r[m].std() or 1.0)


def one_host(host: str) -> str:
    p = SRAW / "score" / f"{host}.parquet"
    if p.exists():
        return f"cached {host}"
    t1 = time.time()
    H = pd.read_parquet(SOUT / "hosts.parquet")
    H = H[H.host == host]
    S = scenarios(H)
    h, d = next(H.itertuples()), np.load(SRAW / "hosts" / f"{host}.npz")
    tb, y0 = d["tb"], d["y"]
    anchor, steps = int(h.t0 // DAY) - CAL_D, np.round(tb / HOUR).astype(np.int64)
    live = np.where(tb >= h.t0 - CAL_D * DAY)[0]
    bank = {b: np.where(bb._bank_mask(tb, anchor, b))[0] for b in (7, 26)}
    mu, sd = y0[bank[26]].mean(), y0[bank[26]].std() or 1.0
    models = {}
    for name, dl, b, q in (("dmd-6h", 48, 7, 6), ("dmd-free", 24, 26, bd.FREE)):
        yz = (y0 - mu) / sd
        mod = fit_dmd(delay_matrix(yz, dl, bank[b]), steps[bank[b]], "bop", 5, 20)
        if mod is not None:
            E = lambda i, v, dl=dl: delay_matrix(v, dl, i)  # noqa: E731
            models[name] = (mod, q, E, bd._scale(bd._resid(yz, lambda i, v=yz, E=E: E(i, v), bank[b], mod, q, steps)))
    out: dict = {}
    for s in S.itertuples():
        y = y0 + s.sign * s.mag * h.sigma * np.maximum(tb - h.t0, 0) / DAY
        z = {}
        W = bb.windows(y, bb.W_PCA)
        z["pca-fixed26"] = (bb.pca_scores(tb, W, anchor, 26, 10_000), ("pos",))
        z["pca-fixed7"] = (bb.pca_scores(tb, W, anchor, 7, 10_000), ("pos",))
        z["pca-weekly26"] = (bb.pca_scores(tb, W, anchor, 26, 7), ("pos",))
        z["profile-fixed26"] = (hourly_profile(tb, y, anchor, 26), ("up", "down", "spread"))
        z["ar-day-fixed26"] = (bb.ar_scores(tb, y, anchor, 26, [24, 48, 72, 168]), ("up", "down", "spread"))
        z["ar-short-fixed26"] = (bb.ar_scores(tb, y, anchor, 26, [1, 2, 3, 24, 48]), ("up", "down", "spread"))
        z["cusum-roll7"] = (standardise(tb, y), ("up", "down", "spread"))
        z["cusum-roll7-lag28"] = (standardise(tb, y, lag_days=28), ("up", "down", "spread"))
        z["mann-kendall28"] = (mann_kendall(tb, y), ("up", "down"))
        for name, (mod, q, E, sc) in models.items():
            yz = (y - mu) / sd
            v = np.full(len(y), np.nan)
            v[live] = bd._resid(yz, lambda i, yz=yz, E=E: E(i, yz), live, mod, q, steps) / sc
            z[name] = (v, ("up", "down", "spread"))
        for name, (v, kinds) in z.items():
            out.setdefault(name, {})[s.sid] = (tb[live], increments(v[live], kinds))
    bc.CALIB_D, bc.WARM_D = (CAL_D, 1), 1
    frames = []
    for name, st in out.items():
        bc.detector_streams = lambda det, H_, S_, st=st: st
        r = bc.score_detector({"name": name}, H, S)
        frames += [pd.DataFrame(r[0]).assign(window="calib"), pd.DataFrame(r[1]).assign(window="monitor")]
    p.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_parquet(p.with_suffix(".tmp"))
    p.with_suffix(".tmp").rename(p)
    return f"scored {host} in {time.time() - t1:.0f} s, {2 - len(models)} DMD fits missing"


def _hourly(ch: str) -> tuple[np.ndarray, np.ndarray]:
    df = Mission(bc.DATA).channel(ch)
    bidx, mean, _, _ = aggregate(df["time"].dt.epoch("us").to_numpy() / 1e6, df["value"].to_numpy().astype(np.float64), HOUR)
    return bidx, mean


def hourly_matrix(workers: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """(bin-end times, X (T, C) hourly means of the whole mission with gaps filled forward, channels)."""
    p = SRAW / "hourly.npz"
    if not p.exists():
        chans = [str(c) for c in Mission(bc.DATA).target_channels]
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
            D = list(ex.map(_hourly, chans))
        lo, hi = min(b[0] for b, _ in D), max(b[-1] for b, _ in D)
        X = np.full((hi - lo + 1, len(chans)), np.nan)
        for j, (b, m) in enumerate(D):
            X[b - lo, j] = m
            X[:, j] = pd.Series(X[:, j]).ffill().to_numpy()
        np.savez(p, tb=(np.arange(lo, hi + 1) + 1.0) * HOUR, X=X, chans=chans)
    d = np.load(p)
    return d["tb"], d["X"], [str(c) for c in d["chans"]]


def peer_differences(y: np.ndarray, X: np.ndarray, bank: np.ndarray) -> dict[str, np.ndarray]:
    """y minus its prediction from the other channels X (T, C): ridge on all of them, and the median of the five most
    correlated ones. Everything is estimated on `bank`; peers are clipped at 5 bank deviations."""
    ok = np.isfinite(X).all(0) & (X[bank].std(0) > 1e-12)
    Z = X[:, ok]
    Z = np.clip((Z - Z[bank].mean(0)) / Z[bank].std(0), -5, 5)
    mu, sd = y[bank].mean(), y[bank].std() or 1.0
    v = (y - mu) / sd
    B, t, folds = Z[bank], v[bank], np.array_split(np.arange(len(bank)), 5)

    def ridge(i, a):
        return np.linalg.solve(B[i].T @ B[i] + a * len(i) * np.eye(B.shape[1]), B[i].T @ t[i])

    def cv(a):  # contiguous blocks, so that neighbouring hours do not leak
        return sum(((t[f] - B[f] @ ridge(np.setdiff1d(np.arange(len(bank)), f), a)) ** 2).sum() for f in folds)

    beta = ridge(np.arange(len(bank)), min((1e-3, 1e-2, 1e-1, 1.0, 10.0), key=cv))
    r = B.T @ t / len(bank)
    top = np.argsort(-np.abs(r))[:5]
    far = np.argsort(-np.where(np.abs(r) <= 0.95, np.abs(r), -1))[:5]     # without near-copies of the channel
    return {"ridge": y - mu - sd * (Z @ beta), "top5": y - mu - sd * np.median(Z[:, top] * r[top], axis=1),
            "top5far": y - mu - sd * np.median(Z[:, far] * r[far], axis=1)}


def score_peers(workers: int) -> None:
    tm, X, chans = hourly_matrix(workers)
    H = pd.read_parquet(SOUT / "hosts.parquet")
    bc.CALIB_D, bc.WARM_D = (CAL_D, 1), 1
    out, info = {}, []
    for h in H.itertuples():
        d = np.load(SRAW / "hosts" / f"{h.host}.npz")
        tb, y0 = d["tb"], d["y"]
        k0 = int(np.searchsorted(tm, tb[0]))
        P = np.delete(X[k0:k0 + len(tb)], chans.index(h.channel), axis=1)
        anchor = int(h.t0 // DAY) - CAL_D
        base = {"raw": y0, **peer_differences(y0, P, np.where(bb._bank_mask(tb, anchor, 26))[0])}
        cal = np.where((tb >= h.t0 - CAL_D * DAY) & (tb < h.t0 - DAY))[0]
        move = {n: np.ptp([np.median(w) for w in np.array_split(v[cal], 8)]) / h.sigma for n, v in base.items()}
        pick = min(("raw", "ridge", "top5"), key=move.get)
        base["auto"] = base[pick]
        info.append({"host": h.host, "channel": h.channel, "auto": pick, **move})
        live = tb >= h.t0 - CAL_D * DAY
        for s in scenarios(H[H.host == h.host]).itertuples():
            ramp = s.sign * s.mag * h.sigma * np.maximum(tb - h.t0, 0) / DAY
            for n in ("ridge", "top5", "auto", "top5far"):
                v = base[n] + ramp
                out.setdefault(f"peer-{n}+trend", {})[s.sid] = tb[live], increments(mann_kendall(tb, v)[live], ("up", "down"))
                out.setdefault(f"peer-{n}+profile", {})[s.sid] = tb[live], increments(hourly_profile(tb, v, anchor, 26)[live])
    frames = []
    for name, st in out.items():
        bc.detector_streams = lambda det, H_, S_, st=st: st
        r = bc.score_detector({"name": name}, H, scenarios(H))
        frames += [pd.DataFrame(r[0]).assign(window="calib"), pd.DataFrame(r[1]).assign(window="monitor")]
        print("scored", name, flush=True)
    (SRAW / "score").mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_parquet(SRAW / "score" / "peers.parquet")
    pd.DataFrame(info).to_parquet(SOUT / "peers.parquet")


def past_wander(h) -> float:
    """Range of the weekly medians between t0 - 88 d and t0 - 4 d, in sigma: how much the channel moves by itself."""
    d = np.load(SRAW / "hosts" / f"{h.host}.npz")
    age = (d["tb"] - h.t0) / DAY
    m = [np.median(d["y"][(age >= k) & (age < k + 7)]) for k in range(-88, -6, 7)]
    return (max(m) - min(m)) / h.sigma


def difference(R: dict, ref: str) -> pd.DataFrame:
    """Detections on the test channels minus those of `ref`; 95 % bootstrap interval over channels."""
    W = {d: r[r.split == "test"].groupby("channel").hit.agg(["sum", "size"]) for d, r in R.items()}
    idx = np.random.default_rng(0).integers(len(W[ref]), size=(4000, len(W[ref])))

    def rate(w, i):
        return w["sum"].to_numpy()[i].sum(-1) / w["size"].to_numpy()[i].sum(-1)

    rows = []
    for d, w in W.items():
        if d != ref:
            w, every = w.loc[W[ref].index], np.arange(len(w))
            x = rate(w, idx) - rate(W[ref], idx)
            rows.append({"detector": d, f"minus {ref}": rate(w, every) - rate(W[ref], every),
                         "low": np.quantile(x, 0.025), "high": np.quantile(x, 0.975)})
    return pd.DataFrame(rows).round(2)


def report() -> None:
    H = pd.read_parquet(SOUT / "hosts.parquet")
    H["steady"] = [past_wander(h) <= STEADY for h in H.itertuples()]
    S = scenarios(H)
    A = pd.concat([pd.read_parquet(p) for p in sorted((SRAW / "score").glob("*.parquet"))], ignore_index=True)
    base = A[(A.window == "calib") & (A.alarms == 0)].groupby(["detector", "host"]).j.min().rename("base").reset_index()
    M = A[A.window == "monitor"].drop(columns=["window"]).merge(base, on=["detector", "host"])
    M["kk"] = M.j - M.base
    M = M[M.kk.between(0, bc.K_MAX)]
    txt = [f"# E4: drifts over {POST_D} days\n\n{len(H)} hosts, {H.channel.nunique()} channels, {(S.kind == 'ramp').sum()} ramps "
           "(sigma/day, both directions). A ramp is detected if the detector alarms within 60 days and its null twin (same data, no "
           "ramp) never does. `paired` is the looser rule of the main E4: the alarm only has to come before the twin's first alarm. "
           "Muted channels (no silent threshold on the nominal days) count as missed. See scripts/bench_change_slow.py.\n"]
    for title, HH in (("All channels", H), (f"Steady channels only (weekly medians within {STEADY} sigma before t0; split chosen "
                                           "after seeing the results)", H[H.steady])):
        n_split = HH.groupby("split").size()
        for lab, target in TARGETS.items():
            rows, hits = [], {}
            for det, D in M[M.host.isin(HH.host)].merge(HH[["host", "channel", "split"]], on="host").groupby("detector"):
                N = D[D.kind == "null"]
                fa = N.groupby(["split", "kk"]).alarms.sum().unstack("split").reindex(range(bc.K_MAX + 1)).fillna(0) / (n_split * POST_D)
                ok = fa.index[fa.calib <= target]
                if not len(ok):
                    continue
                k = int(ok[0])
                m = D[D.kk == k]
                R = S[(S.kind == "ramp") & S.host.isin(HH.host)].merge(m[["sid", "delay_s"]], on="sid", how="left").merge(
                    HH[["host", "channel", "split"]], on="host")
                twin = R.host.map(m[m.kind == "null"].set_index("host").delay_s)
                R["day"], paired = R.delay_s / DAY, R.delay_s.notna() & ~(R.delay_s >= twin)
                R["hit"] = R.delay_s.notna() & twin.isna()
                hits[det] = R
                r = {"detector": det, "FA/30d calib": 30 * fa.calib[k], "FA/30d test": 30 * fa.test[k],
                     "nominal hosts with an alarm": (m[m.kind == "null"].alarms > 0).sum() / len(HH),
                     "muted": 1 - D.host.nunique() / len(HH), "test channels": R[R.split == "test"].hit.mean(), "all": R.hit.mean()}
                r |= {f"{q} s/d": R[R.mag == q].hit.mean() for q in SLOPES}
                r |= {f"{q}: median day": R[(R.mag == q) & R.hit].day.median() for q in SLOPES}
                rows.append(r | {"paired, all": paired.mean()})
            txt.append(f"## {title}: {len(HH)} hosts, target {lab} per channel\n\n"
                       + bc.md(pd.DataFrame(rows).sort_values("all", ascending=False).round(2), index=False) + "\n")
            for ref in REFS:
                if HH is H:
                    txt.append(f"Difference on test channels:\n\n{bc.md(difference(hits, ref), index=False)}\n")
    (SOUT / "tables.md").write_text("\n".join(txt))
    print("\n".join(txt))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build", "run", "peers", "report"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--hosts", type=int)
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.workers)
    elif a.cmd == "peers":
        score_peers(a.workers)
    elif a.cmd == "report":
        report()
    else:
        hosts = pd.read_parquet(SOUT / "hosts.parquet").host.tolist()[: a.hosts]
        with ProcessPoolExecutor(a.workers) as ex:
            for n, msg in enumerate(ex.map(one_host, hosts), 1):
                print(f"[{n}/{len(hosts)}] {msg}", flush=True)


if __name__ == "__main__":
    main()
