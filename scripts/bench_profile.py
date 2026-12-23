"""Time, CPU and memory of every method on the same footing: what one channel costs per day of telemetry, in the cadence it would run in.

Each method runs alone in a fresh process. `learn` is what it costs to fit it once on one channel; `day` is one more day of one channel, from the prepared
series to the score (reading files and building the hourly means are not included). Cheap methods use one thread; Timestral uses four (and one, for 5M),
with batches of eight channels. CPU seconds are the figure to compare: wall time depends on the threads and on what else the laptop is doing.
`inside` splits a Timestral call into its parts with forward hooks.

    python scripts/bench_profile.py run | report        # results/profile.jsonl, results/profile.md (~10 min, run it alone)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/profile.jsonl"
CH, CHANNELS, BATCH = "channel_58", 47, 8
# mode -> (what it is for, context, horizon, forecasts per day; None = native samples per day / horizon, embeddings)
MODES = {"detect, native, horizon 1024": (2048, 1024, None, False), "detect, native, horizon 128": (2048, 128, None, False),
         "forecast, native, context 8192": (8192, 128, None, False), "drift, 5 min, embeddings": (512, 48, 6, True),
         "drift, 1 h, 8 days ahead": (2048, 192, 1, False)}
CHEAP = {"climatology (adaptive limits)": "climatology", "plain CUSUM, 7-day reference": "cusum", "Mann-Kendall, daily level": "mk",
         "Mann-Kendall, daily noise": "noise", "hourly profile": "profile", "PCA, 24-h windows": "pca", "AR, daily lags": "ar", "Kalman, local level": "kf",
         "matrix profile": "mp", "DMD (PyDMD, bagged)": "dmd", "ATHMoS-like, 30 days, refitted daily": "athmos30",
         "ATHMoS-like, 1 year, refitted weekly": "athmos365", "unattended monitor (§7.16)": "monitor"}
QUERIES = {"past alarms by which channels move": "recall", "past alarms by DTW": "dtw"}


def measure(f, budget: float = 4.0, least: int = 3) -> dict:
    """Median wall and mean CPU seconds of a call, after one warm-up call, and the peak memory of the process while it runs."""
    import numpy as np
    from tsbench.profiling import ResourceMonitor
    f()
    n, t0 = 1, time.perf_counter()
    f()
    n = max(1, int(0.05 / max(time.perf_counter() - t0, 1e-7)))          # fast calls are timed in groups: the CPU clock ticks every 10 ms
    wall, cpu, peak, end = [], [], 0.0, time.perf_counter() + budget
    while len(wall) < least or time.perf_counter() < end:
        with ResourceMonitor() as m:
            for _ in range(n):
                f()
        wall.append(m.result.wall_s / n)
        cpu.append(m.result.cpu_s / n)
        peak = max(peak, m.result.peak_rss_mb)
    return {"wall_s": float(np.median(wall)), "cpu_s": float(np.mean(cpu)), "peak_rss_mb": peak, "calls": n * len(wall)}


def cheap(kind: str) -> dict:
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
    import numpy as np
    from tsbench.profiling import rss_mb
    z = np.load(ROOT / "results/change/slow/raw/hourly.npz")
    y = z["X"][:, [str(c) for c in z["chans"]].index(CH)][500 * 24: 960 * 24].copy()          # 460 days
    tb = (np.arange(len(y)) + 1) * 3600.0
    x1 = np.load(ROOT / f"results/patterns/raw/grid/{CH}.npz")["raw"][500 * 1440: 960 * 1440].astype(float)
    learn = None
    hours = np.arange(26 * 24) % 24
    if kind == "climatology":
        from tsbench.models import ContextClimatology
        x = np.random.default_rng(0).standard_normal((BATCH, 1, 2048)).cumsum(-1)
        n = native_per_day() / 1024 / BATCH
        m = ContextClimatology()
        day, scale = (lambda: m.forecast(x, 1024)), n
    elif kind == "cusum":
        from tsbench.changepoint import standardise
        day, scale = (lambda: standardise(tb[: 68 * 24], y[: 68 * 24])), 1 / 60
    elif kind in ("mk", "noise"):
        from tsbench.athmos import features
        from tsbench.monitor import kendall
        v = np.random.default_rng(0).standard_normal(28)
        day = (lambda: (np.median(y[:24]), kendall(v))) if kind == "mk" else (lambda: (np.nanmedian(features(x1[: 1440 + 60], 90, 30)[1][:, 26]), kendall(v)))
        scale = 1
    elif kind in ("pca", "profile"):
        from tsbench.monitor import PCA, Profile
        W = np.lib.stride_tricks.sliding_window_view(y, 24)[: 26 * 24]
        M = PCA if kind == "pca" else Profile
        m, learn = M(W, hours), lambda: M(W, hours)
        day, scale = (lambda: m.score(W[:24], hours[:24])), 1
    elif kind in ("ar", "kf", "mp"):
        import bench_change_baselines as bb
        t, v = tb[: 87 * 24], y[: 87 * 24]                                 # 26 days to fit and 60 to score, in one call
        f = {"ar": lambda: bb.ar_scores(t, v, 27, 26, [24, 48, 72, 168]), "kf": lambda: bb.kf_scores(t, v, 27, 26, 1e-2),
             "mp": lambda: bb._left_profile(v, 27 * 24, 24, np.full(len(v), np.nan))}[kind]
        day, scale = f, 1 / 60
    elif kind == "dmd":
        from tsbench.dmd import delay_matrix, fit_dmd
        v = (y - y.mean()) / y.std()
        bank = np.arange(60, 60 + 7 * 24)
        learn = lambda: fit_dmd(delay_matrix(v, 48, bank), bank, "bop", 5, 20)  # noqa: E731
        m = learn()
        G, r = m.predictor(6), np.arange(400, 424)
        day, scale = (lambda: v[r] - delay_matrix(v, 48, r - 6) @ G), 1
    elif kind.startswith("athmos"):
        from tsbench.athmos import Athmos, features
        d, thin, every = (30, 1, 1) if kind == "athmos30" else (365, 4, 7)
        F = features(x1[: (d + 1) * 1440], 90, 30)[1][::thin]
        m, learn = Athmos(F), lambda: Athmos(F)
        fit = measure(learn, 3)
        r = measure(lambda: m.score(features(x1[: 1440 + 60], 90, 30)[1]))
        return {"learn": fit, "day": {"wall_s": r["wall_s"] + fit["wall_s"] / every, "cpu_s": r["cpu_s"] + fit["cpu_s"] / every,
                                      "peak_rss_mb": max(r["peak_rss_mb"], fit["peak_rss_mb"])}, "rss_start_mb": rss_mb()}
    elif kind == "monitor":
        import copy
        from tsbench.monitor import Channel
        Y, N = y[: 460 * 24].reshape(-1, 24), np.random.default_rng(0).standard_normal(460) * 0.02 + 1
        c = Channel()
        for d in range(200):
            c.step(Y[d], N[d])

        def day():
            q = copy.deepcopy(c)
            for d in range(200, 260):
                q.step(Y[d], N[d])
        scale = 1 / 60
    r = measure(day)
    return {"day": {**r, "wall_s": r["wall_s"] * scale, "cpu_s": r["cpu_s"] * scale}, "learn": measure(learn, 3) if learn else None}


def query(kind: str) -> dict:
    """One alarm against all the earlier ones on the 47 channels (channels already on the 1-min grid)."""
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
    import bench_patterns as bp
    import numpy as np
    d = bp.alarm_episodes()
    s, e, i = d.start.to_numpy(float), d.end.to_numpy(float), len(d) - 1
    if kind == "recall":
        V = np.random.default_rng(0).random((len(d), CHANNELS))            # the vectors of past alarms are stored: only the new one is built
        r = measure(lambda: (bp.channel_vectors(s[i:], e[i:], 0.0), np.sqrt(((V - V[i]) ** 2).sum(1)).argsort()), 1, 2)
    else:
        a, b, L = bp._index(s[:i]), int(bp._index(s[i])), int(bp._index(e[i]) - bp._index(s[i])) + 1
        x = np.load(bp.RAW / "grid" / f"{CH}.npz")["raw"].astype(float)
        st = max(1, round(L / 8))

        def one():
            W = bp.P.resample(np.stack([bp.window(x, k, k + L) for k in (a[:, None] + np.array(bp.SHIFTS) * st).ravel()]))
            return bp.P.quality(bp.P.resample(bp.window(x, b, b + L))[0], W, "dtw")
        r = measure(one, 1, 2)
        r = {**r, "wall_s": r["wall_s"] * CHANNELS, "cpu_s": r["cpu_s"] * CHANNELS}
    return {"query": r, "past": i}


def native_per_day() -> float:
    import polars as pl
    t = pl.scan_parquet(ROOT / f"data/processed/Mission2/channels/{CH}.parquet").select(n=pl.len(), a=pl.col("time").min(), b=pl.col("time").max()).collect()
    return t["n"][0] / ((t["b"][0] - t["a"][0]).total_seconds() / 86400)


def timestral(size: str, threads: int) -> dict:
    sys.path.insert(0, str(ROOT / "src"))
    t0 = time.perf_counter()
    import numpy as np
    import torch
    from tsbench.models import TimestralModel
    from tsbench.profiling import ResourceMonitor, rss_mb
    start, per_day = time.perf_counter() - t0, native_per_day()
    with ResourceMonitor() as l:
        m = TimestralModel(size=size, threads=threads, batch_size=BATCH)
    out = {"import_s": start, "load_s": l.result.wall_s, "load_peak_mb": l.result.peak_rss_mb, "resident_mb": rss_mb(), "params": m.n_params,
           "native_per_day": per_day, "modes": {}}
    rng = np.random.default_rng(0)
    for name, (ctx, h, n, emb) in MODES.items():
        if ctx > 2048 and size in ("123M", "209M"):
            continue                                                   # results/resources.jsonl has those
        x = rng.standard_normal((BATCH, 1, ctx)).cumsum(-1)
        if emb:
            m.enable_embeddings()
        else:
            m.capture_embeddings = False
        r, k = measure(lambda x=x, h=h: m.forecast(x, h), 6), n or per_day / h
        out["modes"][name] = {"forecasts_per_day": k, "ms_per_forecast": 1000 * r["wall_s"] / BATCH, "cpu_s": r["cpu_s"] / BATCH * k, "wall_s": r["wall_s"] / BATCH * k,
                              "peak_rss_mb": r["peak_rss_mb"], "calls": r["calls"]}
    # parts of one call: exclusive time of each kind of module
    m.capture_embeddings, T, stack, net = False, {}, [], m.f.model

    def watch(mod, lab):
        def pre(*_):
            stack.append([time.perf_counter(), 0.0])

        def post(*_):
            a, inner = stack.pop()
            d = time.perf_counter() - a
            T[lab] = T.get(lab, 0) + d - inner
            if stack:
                stack[-1][1] += d
        mod.register_forward_pre_hook(pre)
        mod.register_forward_hook(post)
    watch(net, "rest of the model")
    watch(net.representation, "patches in")
    watch(net.head, "quantiles out")
    for b in net.transformer.layers:
        watch(b, "norms and residuals")
        watch(b.mlp, "feed-forward")
        for a in b.attns:
            watch(a, "attention")
    x = rng.standard_normal((BATCH, 1, 2048)).cumsum(-1)
    m.forecast(x, 1024)
    T.clear()
    t0 = time.perf_counter()
    for _ in range(5):
        m.forecast(x, 1024)
    total = time.perf_counter() - t0
    out["inside"] = {k: v / total for k, v in T.items()} | {"outside the model (scaling, sorting, copies)": 1 - sum(T.values()) / total}
    out["torch"] = torch.__version__
    return out


def child(kind: str, name: str, arg: str, threads: int) -> None:
    r = {"timestral": lambda: timestral(arg, threads), "cheap": lambda: cheap(arg), "query": lambda: query(arg)}[kind]()
    print("RESULT " + json.dumps({"kind": kind, "method": name, "arg": arg, "threads": threads, **r}))


def run() -> None:
    import psutil
    jobs = [("cheap", n, k, 1) for n, k in CHEAP.items()] + [("query", n, k, 1) for n, k in QUERIES.items()]
    jobs += [("timestral", f"Timestral {s}", s, t) for s, t in (("5M", 4), ("5M", 1), ("28M", 4), ("123M", 4), ("209M", 4))]
    rows = []
    for kind, name, arg, th in jobs:
        env = {**os.environ, "HF_HUB_OFFLINE": "1", **{v: str(th) for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}}
        load = psutil.cpu_percent(1.0)
        p = subprocess.run([sys.executable, "-W", "ignore", __file__, "child", kind, name, arg, str(th)], env=env, capture_output=True, text=True)
        got = [q for q in p.stdout.splitlines() if q.startswith("RESULT ")]
        if not got:
            print(name, "FAILED", p.stderr[-600:], flush=True)
            continue
        rows.append(json.loads(got[0][7:]) | {"other_cpu_percent_before": load})
        print(name, th, "ok", flush=True)
    OUT.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    report()


def report() -> None:
    import pandas as pd
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
    from bench_change import md
    R = [json.loads(q) for q in OUT.read_text().splitlines()]

    def g(v):
        return "" if v is None else f"{v:.2g}" if v < 100 else f"{v:.0f}"
    rows, T, S, Q = [], [], [], []
    for r in R:
        if r["kind"] == "cheap":
            rows.append((r["method"], r["learn"] and r["learn"]["cpu_s"], r["day"]["cpu_s"], r["day"]["peak_rss_mb"]))
        elif r["kind"] == "query":
            Q.append({"query": r["method"], "past alarms": r["past"], "CPU s per alarm, 47 channels": g(r["query"]["cpu_s"]), "peak MB": round(r["query"]["peak_rss_mb"])})
        else:
            for n, m in r["modes"].items():
                T.append({"model": r["method"], "threads": r["threads"], "use": n, "forecasts per day": round(m["forecasts_per_day"], 1), "ms per forecast": round(m["ms_per_forecast"]),
                          "CPU s per channel-day": g(m["cpu_s"]), "47 channels, one day, wall s": round(m["wall_s"] * CHANNELS), "peak MB": round(m["peak_rss_mb"])})
                if r["threads"] == 4:
                    rows.append((f"{r['method']}: {n}", None, m["cpu_s"], m["peak_rss_mb"]))
            S.append({"model": r["method"], "threads": r["threads"], "parameters (M)": round(r["params"] / 1e6, 1), "import s": round(r["import_s"], 1), "load s": round(r["load_s"], 1),
                      "peak MB while loading": round(r["load_peak_mb"]), "resident MB": round(r["resident_mb"])} | {k: f"{v:.0%}" for k, v in r["inside"].items()})
    ref = next(c for n, _, c, _ in rows if n.startswith("PCA"))
    A = pd.DataFrame([{"method": n, "CPU s to learn, per channel": g(f), "CPU s per channel-day": g(c), "times the PCA": g(c / ref),
                       "47 channels, 3.5 years, CPU h": g(c * CHANNELS * 1277 / 3600), "channels one core can follow": f"{86400 / c:.2g}", "peak MB": round(m)}
                      for n, f, c, m in sorted(rows, key=lambda v: v[2])])
    (ROOT / "results/profile.md").write_text("# Time and resources of every method\n\n" + __doc__.split("\n\n    python")[0] + "\n\n" + "\n\n".join(
        f"## {h}\n\n{md(x, index=False)}" for h, x in (("All methods", A), ("Timestral by use", pd.DataFrame(T)), ("Timestral: start-up, memory and where the time goes",
                                                                                                 pd.DataFrame(S)), ("Searching past alarms", pd.DataFrame(Q)))) + "\n")
    print((ROOT / "results/profile.md").read_text())


if __name__ == "__main__":
    if sys.argv[1:2] == ["child"]:
        child(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]))
    else:
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd", choices=("run", "report"))
        {"run": run, "report": report}[ap.parse_args().cmd]()
