#!/usr/bin/env python3
"""Resource profile of every Timestral variant (and the baselines) on CPU.

For each model a fresh subprocess is started (so RSS numbers are not polluted by other
models) that measures: import time, load time, resident memory after load, and for a
grid of (context length, batch size, horizon, symmetric averaging, torch threads):
median/p90 latency, CPU utilisation, peak RSS, throughput.

Latency does not depend on the values, so synthetic random-walk input is used; this
script can run before the dataset is downloaded.

A watchdog in the parent kills the child when its RSS passes --rss-limit-mb or system
available memory drops under --min-available-mb; that configuration and every costlier
one are recorded as "oom" and skipped.

Usage: python scripts/bench_resources.py [--models 5M 28M 123M 209M] [--out results/resources.jsonl]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent.parent


def build_grid(quick: bool) -> list[dict]:
    grid: list[dict] = []
    base = {"horizon": 128, "sym": True, "threads": 4}
    ctxs = [512, 2048, 8192, 32768] if not quick else [512, 2048]
    batches = [1, 8, 32] if not quick else [1, 8]
    for c in ctxs:
        for b in batches:
            grid.append({**base, "ctx": c, "batch": b, "sweep": "ctx_x_batch"})
    for h in [32, 512, 1024, 2048]:
        grid.append({**base, "ctx": 2048, "batch": 8, "horizon": h, "sweep": "horizon"})
    for c in [2048, 8192]:
        for b in [1, 8]:
            grid.append({**base, "ctx": c, "batch": b, "sym": False, "sweep": "nosym"})
    for t in [1, 2, 8]:
        grid.append({**base, "ctx": 2048, "batch": 8, "threads": t, "sweep": "threads"})
    return grid


def costlier_or_equal(a: dict, b: dict) -> bool:
    """True if config `a` needs at least as much memory as `b`."""
    return a["ctx"] >= b["ctx"] and a["batch"] >= b["batch"] and a["horizon"] >= b["horizon"] and a["sym"] >= b["sym"]


# ---------------------------------------------------------------- child


def child(model: str, configs: list[dict], out: Path, max_call_s: float) -> None:
    sys.path.insert(0, str(ROOT / "src"))
    from tsbench.profiling import ResourceMonitor, rss_mb

    t0 = time.perf_counter()
    import numpy as np
    import torch

    from tsbench.models import NaiveEmpirical, TimestralModel

    import_s = time.perf_counter() - t0
    rss_import = rss_mb()

    with ResourceMonitor() as m:
        mdl = NaiveEmpirical() if model == "naive-empirical" else TimestralModel(size=model, batch_size=10**6)
    load = m.result
    header = {
        "kind": "load", "model": model, "import_s": import_s, "rss_after_import_mb": rss_import,
        "load_s": load.wall_s, "rss_after_load_mb": rss_mb(), "load_peak_rss_mb": load.peak_rss_mb,
        "n_params": getattr(mdl, "n_params", 0), "torch": torch.__version__,
        "torch_threads_default": torch.get_num_threads(),
    }
    with open(out, "a") as f:
        f.write(json.dumps(header) + "\n")

    rng = np.random.default_rng(0)
    too_slow: list[dict] = []
    for cfg in configs:
        rec = {"kind": "call", "model": model, **cfg}
        if any(costlier_or_equal(cfg, s) for s in too_slow):
            rec["status"] = "skipped_slow"
            with open(out, "a") as f:
                f.write(json.dumps(rec) + "\n")
            continue
        with open(out, "a") as f:
            f.write(json.dumps({"kind": "start", "model": model, **cfg}) + "\n")
        torch.set_num_threads(cfg["threads"])
        if hasattr(mdl, "symmetric_averaging"):
            mdl.symmetric_averaging = cfg["sym"]
        x = rng.standard_normal((cfg["batch"], 1, cfg["ctx"])).cumsum(-1).astype(np.float32)

        with ResourceMonitor() as warm:  # first call: allocator warm-up
            mdl.forecast(x, cfg["horizon"])
        lat, cpu, peaks = [warm.result.wall_s], [warm.result.cpu_util], [warm.result.peak_rss_mb]
        budget = time.perf_counter() + 20
        while (len(lat) < 4 or time.perf_counter() < budget) and len(lat) < 12 and warm.result.wall_s < max_call_s / 4:
            with ResourceMonitor() as m:
                mdl.forecast(x, cfg["horizon"])
            lat.append(m.result.wall_s)
            cpu.append(m.result.cpu_util)
            peaks.append(m.result.peak_rss_mb)
        steady = lat[1:] if len(lat) > 1 else lat
        med = float(np.median(steady))
        rec.update(
            status="ok", n_calls=len(lat), warmup_s=lat[0], latency_median_s=med,
            latency_p90_s=float(np.quantile(steady, 0.9)), cpu_util=float(np.median(cpu)),
            peak_rss_mb=float(max(peaks)), rss_idle_mb=rss_mb(),
            series_per_s=cfg["batch"] / med, forecast_steps_per_s=cfg["batch"] * cfg["horizon"] / med,
            ms_per_series=1000 * med / cfg["batch"],
        )
        with open(out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[{model}] {cfg['sweep']:12s} ctx={cfg['ctx']:6d} B={cfg['batch']:3d} H={cfg['horizon']:5d} "
              f"sym={cfg['sym']!s:5s} thr={cfg['threads']} -> {med*1000:9.1f} ms  peak {max(peaks):7.0f} MB  "
              f"cpu x{np.median(cpu):.1f}", flush=True)
        if med > max_call_s:
            too_slow.append(cfg)


# ---------------------------------------------------------------- parent


def run_model(model: str, grid: list[dict], out: Path, rss_limit: float, min_avail: float, max_call_s: float) -> None:
    remaining = list(grid)
    while remaining:
        cfg_file = out.with_suffix(f".{model}.cfg.json")
        cfg_file.write_text(json.dumps(remaining))
        n_before = sum(1 for _ in open(out)) if out.exists() else 0
        proc = subprocess.Popen(
            [sys.executable, __file__, "--child", model, "--configs", str(cfg_file), "--out", str(out),
             "--max-call-s", str(max_call_s)],
            env={**os.environ, "HF_HUB_OFFLINE": "1"},
        )
        ps = psutil.Process(proc.pid)
        killed = False
        while proc.poll() is None:
            try:
                r = ps.memory_info().rss / 2**20
            except psutil.NoSuchProcess:
                break
            if r > rss_limit or psutil.virtual_memory().available / 2**20 < min_avail:
                proc.kill()
                killed = True
                break
            time.sleep(0.1)
        proc.wait()
        cfg_file.unlink(missing_ok=True)
        if not killed and proc.returncode == 0:
            return
        lines = [json.loads(line) for line in open(out)][n_before:]
        started = [line for line in lines if line["kind"] == "start"]
        if not started:
            raise RuntimeError(f"child for {model} died before any config (rc={proc.returncode})")
        bad = {k: v for k, v in started[-1].items() if k not in ("kind",)}
        with open(out, "a") as f:
            f.write(json.dumps({"kind": "call", **bad, "status": "oom" if killed else f"crash_rc{proc.returncode}"}) + "\n")
        print(f"[{model}] KILLED at {bad} (rss limit)" if killed else f"[{model}] crashed at {bad}", flush=True)
        done = {json.dumps({k: c[k] for k in ("ctx", "batch", "horizon", "sym", "threads", "sweep")}, sort_keys=True)
                for c in lines if c["kind"] == "call"}
        badcfg = {k: bad[k] for k in ("ctx", "batch", "horizon", "sym", "threads", "sweep")}
        remaining = [
            c for c in remaining
            if json.dumps({k: c[k] for k in badcfg}, sort_keys=True) not in done
            and not costlier_or_equal(c, badcfg) and c != badcfg
        ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["naive-empirical", "5M", "28M", "123M", "209M"])
    ap.add_argument("--out", default=str(ROOT / "results" / "resources.jsonl"))
    ap.add_argument("--rss-limit-mb", type=float, default=8000)
    ap.add_argument("--min-available-mb", type=float, default=2500)
    ap.add_argument("--max-call-s", type=float, default=60)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--filter", help='python expression over a config, e.g. "ctx >= 8192 and sweep == \'ctx_x_batch\'"')
    ap.add_argument("--child")
    ap.add_argument("--configs")
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.child:
        child(args.child, json.loads(Path(args.configs).read_text()), out, args.max_call_s)
        return
    grid = build_grid(args.quick)
    if args.filter:
        grid = [c for c in grid if eval(args.filter, {}, dict(c))]
    for m in args.models:
        run_model(m, grid, out, args.rss_limit_mb, args.min_available_mb, args.max_call_s)


if __name__ == "__main__":
    main()
