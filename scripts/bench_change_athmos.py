"""E4 follow-up: an ATHMoS-like monitor and trend tests on daily descriptors, on drifts that take weeks.

Same 141 windows, thresholds and strict rule as bench_change_slow.py (run its `build` first, and `bench_patterns.py prepare`, which makes the
1-min grid). Two kinds of slow change, watched for 60 days:

    level   ramps of 0.02, 0.05 and 0.1 sigma/day, both directions
    growth  the deviations from the mean of the last 28 days grow 1, 2 or 4 % per day (cycle and noise get larger)

    athmos-30d     refitted every day on the last 30 days
    athmos-365d    refitted every week on the last year without its own confirmed detections (only windows with a year of history)
    trend-*        Mann-Kendall on 28 daily values of: level, noise (minute scale), amplitude (daily 5-95 % range), any of the three

    python scripts/bench_change_athmos.py run [--workers 5] [--hosts N] | report
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_change_slow as bs  # noqa: E402  (sets one BLAS thread per process)
from bench_change_slow import CAL_D, DAY, HOUR, POST_D, bb, bc  # noqa: E402
from tsbench import athmos as A  # noqa: E402
from tsbench.changepoint import increments  # noqa: E402

warnings.filterwarnings("ignore")
GRID = Path(__file__).resolve().parent.parent / "results/patterns/raw/grid"
ORIGIN = pd.Timestamp("2000-01-01").timestamp()
OUT = bc.OUT / "athmos"
WIDTH, STEP, PER_DAY = 90, 30, 48
GROWTH = (0.01, 0.02, 0.04)
CAP = 5.0


def scenarios(h) -> pd.DataFrame:
    S = bs.scenarios(pd.DataFrame({"host": [h]}))
    G = pd.DataFrame([{"sid": f"{h}-g{g:g}", "host": h, "kind": "growth", "mag": g, "sign": 1.0} for g in GROWTH])
    return pd.concat([S, G], ignore_index=True)


def inject(x: np.ndarray, t: np.ndarray, h, s) -> np.ndarray:
    d = np.maximum(t - h.t0, 0) / DAY
    if s.kind == "growth":
        mu = np.nanmean(x[(t >= h.t0 - 28 * DAY) & (t < h.t0)])
        return x + (x - mu) * s.mag * d
    return x + s.sign * s.mag * h.sigma * d


def rolling_model(te: np.ndarray, F: np.ndarray, days: np.ndarray, first: int, train_d: int, refit_d: int, thin: int,
                  state=None) -> np.ndarray:
    """Confirmed OPVID argument of every window from day `first` (earlier ones come from `state`), refitting every `refit_d` days on the `train_d` days that end one day
    earlier. Windows confirmed above OPVID 0.99 are left out of later refits when the training set is long."""
    z = np.full(len(te), np.nan) if state is None else state.copy()
    ex = np.zeros(len(te), bool)
    if train_d > 60 and state is not None:
        ex = np.nan_to_num(z, nan=0) > 2.58
    for d in range(first, int(days.max()) + 1, refit_d):
        cur = np.flatnonzero((days >= d) & (days < d + refit_d))
        tr = np.flatnonzero((days >= d - 1 - train_d) & (days < d - 1) & ~ex)[::thin]
        if not len(cur) or np.isfinite(F[tr]).all(1).sum() < 200:
            continue
        lo = max(cur[0] - 2, 0)
        z[cur] = A.confirmed(A.Athmos(F[tr]).score(F[lo:cur[-1] + 1])[1])[cur - lo]
        if train_d > 60:
            ex[cur] = np.nan_to_num(z[cur], nan=0) > 2.58
    return z


def daily(te_day: np.ndarray, F: np.ndarray, x: np.ndarray, xday: np.ndarray, d: np.ndarray) -> dict[str, np.ndarray]:
    """Daily level, noise and amplitude."""
    out = {"level": np.full(len(d), np.nan), "noise": np.full(len(d), np.nan), "amplitude": np.full(len(d), np.nan)}
    a, b = np.searchsorted(xday, d), np.searchsorted(xday, d + 1)
    fa, fb = np.searchsorted(te_day, d), np.searchsorted(te_day, d + 1)
    for i in range(len(d)):
        v = x[a[i]:b[i]]
        if np.isfinite(v).sum() > 200:
            q = np.nanpercentile(v, (5, 50, 95))
            out["level"][i], out["amplitude"][i] = q[1], q[2] - q[0]
            out["noise"][i] = np.nanmedian(F[fa[i]:fb[i], 26])        # standard deviation of the noise
    return {k: pd.Series(v).ffill().bfill().to_numpy() for k, v in out.items()}


def trend(v: np.ndarray, window: int = 28) -> np.ndarray:
    """Mann-Kendall z of the last `window` daily values (NaN before)."""
    z, iu = np.full(len(v), np.nan), np.triu_indices(window, 1)
    W = np.lib.stride_tricks.sliding_window_view(v, window)
    z[window - 1:] = np.sign(W[:, iu[1]] - W[:, iu[0]]).sum(1) / np.sqrt(window * (window - 1) * (2 * window + 5) / 18)
    return z


def one_host(host: str) -> str:
    p = OUT / "raw" / f"{host}.parquet"
    if p.exists():
        return f"cached {host}"
    T = time.time()
    H = pd.read_parquet(bs.SOUT / "hosts.parquet")
    H = H[H.host == host]
    h, S = next(H.itertuples()), scenarios(host)
    x = np.load(GRID / f"{h.channel}.npz")["raw"].astype(np.float64)
    d0 = int((h.t0 - ORIGIN) // DAY)
    year = d0 - CAL_D - 367 >= 0
    lo = d0 - CAL_D - (367 if year else 36)
    x = x[lo * 1440:(d0 + POST_D) * 1440]
    t = ORIGIN + lo * DAY + 60.0 * (np.arange(len(x)) + 1)            # end of each minute
    live = h.t0 - CAL_D * DAY
    e, F0 = A.features(x, WIDTH, STEP)
    te = t[e - 1]
    fd = np.floor((te - 1 - ORIGIN) / DAY).astype(int)
    xday, dd = lo + np.arange(len(x)) // 1440, np.arange(d0 - CAL_D - 30, d0 + POST_D)
    host_d = np.load(bs.SRAW / "hosts" / f"{host}.npz")
    tb, y0, anchor = host_d["tb"], host_d["y"], int(h.t0 // DAY) - CAL_D
    models = [("athmos-30d", 30, 1, 1)] + ([("athmos-365d", 365, 7, 4)] if year else [])
    null = {n: rolling_model(te, F0, fd, d0 - CAL_D, a, b, c) for n, a, b, c in models}
    out: dict = {}
    for s in S.itertuples():
        xs = inject(x, t, h, s)
        k = np.flatnonzero(te > h.t0)
        F = F0.copy()
        if s.kind != "null":
            F[k] = A.features(xs[e[k[0]] - WIDTH:], WIDTH, STEP)[1][:len(k)]
        for n, a, b, c in models:
            # Refits stay on the same days as in the null twin.
            first = d0 - CAL_D + int(np.ceil(CAL_D / b)) * b - (b if CAL_D % b else 0)
            z = null[n] if s.kind == "null" else rolling_model(te, F, fd, first, a, b, c, state=np.where(fd >= first, np.nan, null[n]))
            m = te > live
            out.setdefault(n, {})[s.sid] = te[m], increments(np.minimum(z[m], CAP), ("pos",))
        D, Z = daily(fd, F, xs, xday, dd), {}
        for n, v in D.items():
            Z[n] = trend(v)
        td = ORIGIN + (dd + 1) * DAY + 60.0
        m = td > live
        for n, z in Z.items():
            out.setdefault(f"trend-{n}", {})[s.sid] = td[m], increments(z[m], ("up", "down"))
        out.setdefault("trend-any", {})[s.sid] = td[m], np.concatenate([increments(z[m], ("up", "down")) for z in Z.values()], 1)
        y = inject(y0, tb, h, s)
        m = tb > live
        for n, z, kinds in (("mann-kendall28 (1 h)", bs.mann_kendall(tb, y), ("up", "down")),
                            ("profile-fixed26", bs.hourly_profile(tb, y, anchor, 26), ("up", "down", "spread")),
                            ("ar-day-fixed26", bb.ar_scores(tb, y, anchor, 26, [24, 48, 72, 168]), ("up", "down", "spread")),
                            ("pca-fixed26", bb.pca_scores(tb, bb.windows(y, bb.W_PCA), anchor, 26, 10_000), ("pos",))):
            out.setdefault(n, {})[s.sid] = tb[m], increments(z[m], kinds)
    bc.CALIB_D, bc.WARM_D = (CAL_D, 1), 1
    frames = []
    for name, st in out.items():
        bc.detector_streams = lambda det, H_, S_, st=st: st
        r = bc.score_detector({"name": name}, H, S)
        frames += [pd.DataFrame(r[0]).assign(window="calib"), pd.DataFrame(r[1]).assign(window="monitor")]
    p.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).assign(year=year).to_parquet(p.with_suffix(".tmp"))
    p.with_suffix(".tmp").rename(p)
    return f"scored {host} in {time.time() - T:.0f} s (year of history: {year})"


def operating(M: pd.DataFrame, HH: pd.DataFrame, S: pd.DataFrame, target: float) -> tuple[pd.DataFrame, dict]:
    """Strict detection rate of every detector at the smallest margin that meets the target on the calibration channels."""
    n_split, rows, hits = HH.groupby("split").size(), [], {}
    for det, D in M[M.host.isin(HH.host)].merge(HH[["host", "channel", "split"]], on="host").groupby("detector"):
        fa = (D[D.kind == "null"].groupby(["split", "kk"]).alarms.sum().unstack("split").reindex(range(bc.K_MAX + 1))
              .reindex(columns=["calib", "test"]).fillna(0) / (n_split * POST_D))
        ok = fa.index[fa.calib <= target]
        if not len(ok):
            continue
        k = int(ok[0])
        m = D[D.kk == k]
        R = S[S.kind.isin(["ramp", "growth"]) & S.host.isin(HH.host)].merge(m[["sid", "delay_s"]], on="sid", how="left").merge(
            HH[["host", "channel", "split"]], on="host")
        nul = m[m.kind == "null"].set_index("host")
        R["hit"], R["day"] = R.delay_s.notna() & R.host.map(nul.delay_s).isna(), R.delay_s / DAY
        hits[det] = R
        r = {"detector": det}
        for kind, lab in (("ramp", "level"), ("growth", "growth")):
            q = R[R.kind == kind]
            r |= {f"{lab}: test": q[q.split == "test"].hit.mean(), f"{lab}: all": q.hit.mean(), f"{lab}: median day": q[q.hit].day.median()}
        rows.append(r | {f"growth {g:.0%}/d": R[(R.kind == "growth") & (R.mag == g)].hit.mean() for g in GROWTH}
                    | {"FA/30d test": 30 * fa.test[k], "nominal windows with an alarm": (nul.alarms > 0).sum() / len(HH),
                       "muted": 1 - D.host.nunique() / len(HH)})
    return pd.DataFrame(rows), hits


def report() -> None:
    H = pd.read_parquet(bs.SOUT / "hosts.parquet")
    A_ = pd.concat([pd.read_parquet(p) for p in sorted((OUT / "raw").glob("*.parquet"))], ignore_index=True)
    H = H[H.host.isin(A_.host)]
    S = pd.concat([scenarios(h) for h in H.host], ignore_index=True)
    base = A_[(A_.window == "calib") & (A_.alarms == 0)].groupby(["detector", "host"]).j.min().rename("base").reset_index()
    M = A_[A_.window == "monitor"].drop(columns=["window"]).merge(base, on=["detector", "host"])
    M["kk"] = M.j - M.base
    M = M[M.kk.between(0, bc.K_MAX)]
    has_year = set(A_[A_.year].host)
    txt = [__doc__.split("\n\n    python")[0] + "\n"]
    for title, HH in (("All windows", H), ("Windows with a year of history", H[H.host.isin(has_year)])):
        for lab, target in bs.TARGETS.items():
            MM = M if title != "All windows" else M[M.detector != "athmos-365d"]
            R, hits = operating(MM, HH, S, target)
            txt.append(f"## {title}: {len(HH)} of {HH.channel.nunique()} channels, target {lab} per channel\n\n"
                       + bc.md(R.sort_values("level: all", ascending=False).round(2), index=False) + "\n")
            for kind, ref in (("ramp", "mann-kendall28 (1 h)"), ("growth", "profile-fixed26")):
                if ref in hits:
                    d = bs.difference({k: v[v.kind == kind] for k, v in hits.items()}, ref)
                    txt.append(f"{kind}, difference on test channels:\n\n{bc.md(d, index=False)}\n")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tables.md").write_text("# E4: ATHMoS-like monitor and trends of daily descriptors\n\n" + "\n".join(txt))
    print("\n".join(txt))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "report"))
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--hosts", type=int)
    a = ap.parse_args()
    if a.cmd == "report":
        return report()
    hosts = pd.read_parquet(bs.SOUT / "hosts.parquet").host.tolist()[: a.hosts]
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
        for n, msg in enumerate(ex.map(one_host, hosts), 1):
            print(f"[{n}/{len(hosts)}] {msg}", flush=True)


if __name__ == "__main__":
    main()
