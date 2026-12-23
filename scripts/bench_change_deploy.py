"""E4 follow-up: how much history does a slow-drift monitor need, how long does it last and how often should it be refitted?

Windows, ramps, thresholds and strict rule of bench_change_slow.py, restricted to the windows with 270 days of earlier data, so that every
row is measured on the same data. Base detector: fixed hourly profile + CUSUM (26 days, fitted once, in the original experiment).

    history   the profile is fitted on 7 to 180 days
    age       a 26-day profile that is 0 to 180 days old when the calibration starts
    refit     the profile is refitted every week or every 4 weeks on the 26 or 60 days that end `gap` days earlier
    silent    days used to set the threshold of the channel (14, 30, 60), for the profile and for the Mann-Kendall trend
    trend     window of the Mann-Kendall trend: 14 to 56 days

    python scripts/bench_change_deploy.py run [--workers 2] | report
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
import bench_change_slow as bs  # noqa: E402  (sets one BLAS thread per process)
from bench_change_slow import CAL_D, DAY, HOUR, POST_D, bc  # noqa: E402
from tsbench.changepoint import increments  # noqa: E402

OUT = bc.OUT / "deploy"
NEED_D = 270
REF = "profile 26 d, fitted once"


def profile(y: np.ndarray, day: np.ndarray, hod: np.ndarray, start: int, bank: int, gap: int, every: int | None) -> np.ndarray:
    """z against the hourly medians and the MAD of the `bank` days that end `gap` days before the (re)fit. First fit on day `start`."""
    z, last = np.full(len(y), np.nan), int(day.max())
    for d in range(start, last + 1, every or last + 1 - start):
        m = (day >= d - gap - bank) & (day < d - gap)
        med = np.array([np.median(y[m & (hod == k)]) for k in range(24)])
        r = y[m] - med[hod[m]]
        cur = (day >= d) & (day < d + (every or last + 1))
        z[cur] = (y[cur] - med[hod[cur]]) / (1.4826 * np.median(np.abs(r)) or r.std() or 1.0)
    return z


def variants(y: np.ndarray, tb: np.ndarray, start: int) -> dict:
    """name -> (z, CUSUM branches, silent days)."""
    day, hod = np.floor((tb - 1) / DAY).astype(int), ((tb // HOUR) % 24).astype(int)
    b3, b2, out = ("up", "down", "spread"), ("up", "down"), {}
    base = profile(y, day, hod, start, 26, 0, None)
    out[REF] = base, b3, 60
    for L in (7, 14, 60, 120, 180):
        out[f"profile {L} d, fitted once"] = profile(y, day, hod, start, L, 0, None), b3, 60
    for a in (30, 90, 180):
        out[f"profile 26 d, already {a} d old"] = profile(y, day, hod, start, 26, a, None), b3, 60
    for every in (7, 28):
        for L, gap in ((26, 0), (26, 30), (26, 60), (60, 60)):
            out[f"profile {L} d, refit every {every} d, gap {gap} d"] = profile(y, day, hod, start, L, gap, every), b3, 60
    for w in (14, 21, 28, 42, 56):
        k = tb > (start - 60) * DAY
        z = np.full(len(y), np.nan)
        z[k] = bs.mann_kendall(tb[k], y[k], w)
        out[f"trend {w} d"] = z, b2, 60
    for s in (14, 30):
        out[f"{REF}, {s} silent days"] = base, b3, s
        out[f"trend 28 d, {s} silent days"] = out["trend 28 d"][0], b2, s
    return out


def one_host(h: dict) -> pd.DataFrame:
    z = np.load(bs.SRAW / "hourly.npz")
    tb, y0 = z["tb"], z["X"][:, [str(c) for c in z["chans"]].index(h["channel"])]
    k = (tb > h["t0"] - (NEED_D + CAL_D) * DAY) & (tb <= h["t0"] + POST_D * DAY)
    tb, y0 = tb[k], y0[k]
    H = pd.DataFrame([h])
    S, start, out = bs.scenarios(H), int(h["t0"] // DAY) - CAL_D, {}
    for s in S.itertuples():
        y = y0 + s.sign * s.mag * h["sigma"] * np.maximum(tb - h["t0"], 0) / DAY
        for n, (v, kinds, silent) in variants(y, tb, start).items():
            m = tb > h["t0"] - CAL_D * DAY
            out.setdefault((n, silent), {})[s.sid] = tb[m], increments(v[m], kinds)
    frames = []
    for (n, silent), st in out.items():
        bc.CALIB_D, bc.WARM_D = (silent + 1, 1), 1
        bc.detector_streams = lambda det, H_, S_, st=st: st
        r = bc.score_detector({"name": n}, H, S)
        frames += [pd.DataFrame(r[0]).assign(window="calib"), pd.DataFrame(r[1]).assign(window="monitor")]
    return pd.concat(frames, ignore_index=True)


def hosts() -> pd.DataFrame:
    H, z = pd.read_parquet(bs.SOUT / "hosts.parquet"), np.load(bs.SRAW / "hourly.npz")
    chans, ok = [str(c) for c in z["chans"]], []
    for h in H.itertuples():
        t0 = h.t0 - (NEED_D + CAL_D) * DAY
        x = z["X"][:, chans.index(h.channel)]
        ok.append(t0 >= z["tb"][0] and np.isfinite(x[z["tb"] > t0]).all())
    return H[ok].reset_index(drop=True)


def run(workers: int) -> None:
    H = hosts()
    print(len(H), "windows", H.groupby("split").channel.nunique().to_dict(), flush=True)
    (OUT / "raw").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        R = []
        for n, r in enumerate(ex.map(one_host, H.to_dict("records")), 1):
            R.append(r)
            print(f"[{n}/{len(H)}]", flush=True)
    pd.concat(R, ignore_index=True).to_parquet(OUT / "raw/scores.parquet")


def report() -> None:
    H = hosts()
    S, A = bs.scenarios(H), pd.read_parquet(OUT / "raw/scores.parquet")
    base = A[(A.window == "calib") & (A.alarms == 0)].groupby(["detector", "host"]).j.min().rename("base").reset_index()
    M = A[A.window == "monitor"].drop(columns=["window"]).merge(base, on=["detector", "host"])
    M["kk"] = M.j - M.base
    M, order = M[M.kk.between(0, bc.K_MAX)], list(dict.fromkeys(A.detector))
    n_split, txt = H.groupby("split").size(), [__doc__.split("\n\n    python")[0] + f"\n\n{len(H)} windows, {H.channel.nunique()} channels.\n"]
    for lab, target in bs.TARGETS.items():
        rows, hits = [], {}
        for det in order:
            D = M[M.detector == det].merge(H[["host", "channel", "split"]], on="host")
            fa = (D[D.kind == "null"].groupby(["split", "kk"]).alarms.sum().unstack("split").reindex(range(bc.K_MAX + 1)).fillna(0)
                  / (n_split * POST_D))
            ok = fa.index[fa.calib <= target]
            if not len(ok):
                rows.append({"detector": det})
                continue
            m = D[D.kk == int(ok[0])]
            R = S[S.kind == "ramp"].merge(m[["sid", "delay_s"]], on="sid", how="left").merge(H[["host", "channel", "split"]], on="host")
            nul = m[m.kind == "null"].set_index("host").delay_s
            R["hit"], R["day"] = R.delay_s.notna() & R.host.map(nul).isna(), R.delay_s / DAY
            hits[det] = R
            rows.append({"detector": det, "test channels": R[R.split == "test"].hit.mean(), "all": R.hit.mean()}
                        | {f"{q} sigma/d": R[R.mag == q].hit.mean() for q in bs.SLOPES}
                        | {"median day": R[R.hit].day.median(), "FA/30 d test": 30 * fa.test[int(ok[0])],
                           "FA/30 d at the silent threshold": 30 * D[(D.kind == "null") & (D.kk == 0)].alarms.sum() / (len(H) * POST_D)})
        txt.append(f"## Target {lab} per channel\n\n{bc.md(pd.DataFrame(rows).round(2), index=False)}\n\nDifference on test channels:\n\n"
                   f"{bc.md(bs.difference(hits, REF), index=False)}\n")
    (OUT / "tables.md").write_text("# E4: deployment choices\n\n" + "\n".join(txt))
    print("\n".join(txt))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "report"))
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    run(a.workers) if a.cmd == "run" else report()
