"""E4: a non-Timestral time-series foundation model (Chronos-Bolt-small, 48 M) on the same scenarios.

Forecast caches go to results/change/raw/fc/<name>/ in the same format as the Timestral configurations, so the
residual detectors are scored by the same E4 pipeline (`bench_change.score_detector`, type "res") and the
results land beside the baselines (results/change/baselines/raw/).

    python scripts/bench_change_tsfm.py run      # forecasts then scoring; resumable per host and per detector
    python scripts/bench_change_tsfm.py status

Chronos-Bolt returns quantiles 0.1..0.9, so the 21-level array that E4 stores is filled only at the indices E4
reads: 0 = q10, 5 = q25, 10 = q50, 15 = q75, 20 = q90 (the residual detector uses q25/q50/q75 only).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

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

MODEL_ID = "amazon/chronos-bolt-small"
CONFIGS = [
    {"name": "chb-1h", "model": "chronos-bolt-small", "res": "1h", "ctx": 2048, "h": 24, "stride": 6, "mode": "roll"},
    {"name": "chb-5min", "model": "chronos-bolt-small", "res": "5min", "ctx": 2048, "h": 48, "stride": 48, "mode": "roll"},
]
DETS = [{"name": f"{c['name']}:res", "type": "res", "res": c["res"], "config": c["name"]} for c in CONFIGS]
PROG = bb.BOUT / "tsfm_progress.json"


class ChronosBolt:
    """Minimal wrapper with the interface `engine.forecast_at` expects."""

    def __init__(self) -> None:
        import torch
        from chronos import ChronosBoltPipeline
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
        self.torch = torch
        self.pipe = ChronosBoltPipeline.from_pretrained(MODEL_ID, device_map="cpu", dtype=torch.float32)
        self.levels = [0.1, 0.25, 0.5, 0.75, 0.9]
        self.idx = [0, 5, 10, 15, 20]
        self.capture_embeddings = False

    def forecast(self, context: np.ndarray, horizon: int) -> np.ndarray:
        x = self.torch.from_numpy(np.ascontiguousarray(context[:, 0, :], dtype=np.float32))
        with self.torch.no_grad():
            q, _ = self.pipe.predict_quantiles(x, prediction_length=horizon, quantile_levels=self.levels)
        out = np.full((q.shape[0], 1, horizon, 21), np.nan, np.float32)
        out[:, 0, :, self.idx] = q.numpy().transpose(2, 0, 1)
        return out


def _progress(state: dict) -> None:
    tmp = PROG.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1))
    tmp.rename(PROG)


def run(smoke: bool) -> None:
    H = pd.read_parquet(bc.OUT / "hosts.parquet")
    S = pd.read_parquet(bc.OUT / "scenarios.parquet")
    if smoke:
        keep = list(H[H.kind == "synthetic"].host[:2]) + list(H[H.kind == "real"].host[:1])
        H, S = H[H.host.isin(keep)], S[S.host.isin(keep)]
    state = {"phase": "forecast", "config": None, "hosts_done": 0, "hosts_total": 0, "configs_done": 0,
             "configs_total": len(CONFIGS), "scored": [], "started": time.strftime("%F %T"), "finished": None,
             "last": None}
    t_start = time.time()
    model = None
    for cfg in CONFIGS:
        d = bc.RAW / "fc" / (cfg["name"] + ("-smoke" if smoke else ""))
        d.mkdir(parents=True, exist_ok=True)
        todo = [h for h in H.itertuples() if not bc._fc_current(d / f"{h.host}.npz")]
        state.update(config=cfg["name"], hosts_done=len(H) - len(todo), hosts_total=len(H))
        _progress(state)
        if not todo:
            state["configs_done"] += 1
            continue
        model = model or ChronosBolt()
        t_cfg = time.time()
        for i, h in enumerate(todo):
            t1 = time.time()
            res = bc.run_one(cfg, model, h, S[S.host == h.host])
            p = d / f"{h.host}.npz"
            tmp = p.with_name(p.stem + ".tmp.npz")
            np.savez(tmp, **res, **{bc.INJECT_KEY: np.array(bc.INJECT_VERSION)})
            tmp.rename(p)
            state.update(hosts_done=len(H) - len(todo) + i + 1, last=f"{cfg['name']} {h.host} in {time.time() - t1:.0f} s",
                         elapsed_s=round(time.time() - t_start))
            _progress(state)
            print(state["last"], flush=True)
        state["configs_done"] += 1
        with open(bc.OUT / "runs.jsonl", "a") as f:  # measured here: not comparable with the laptop rows
            f.write(json.dumps({"config": cfg["name"], **cfg, "partial": True, "hosts": len(todo),
                                "wall_s": time.time() - t_cfg}) + "\n")
    if smoke:
        return
    state["phase"] = "score"
    bb.BRAW.mkdir(parents=True, exist_ok=True)
    for det in DETS:
        p = bb.BRAW / f"{det['name'].replace(':', '__')}.parquet"
        if p.exists():
            state["scored"].append(det["name"])
            continue
        state["config"] = det["name"]
        _progress(state)
        t1 = time.time()
        r = bc.score_detector(det, H, S)
        df = pd.concat([pd.DataFrame(r[0]).assign(window="calib"), pd.DataFrame(r[1]).assign(window="monitor")])
        tmp = p.with_suffix(".tmp")
        df.to_parquet(tmp)
        tmp.rename(p)
        state["scored"].append(det["name"])
        state["last"] = f"scored {det['name']} in {time.time() - t1:.0f} s"
        _progress(state)
        print(state["last"], flush=True)
    state.update(phase="done", finished=time.strftime("%F %T"))
    _progress(state)


def status() -> None:
    if not PROG.exists():
        print("no TSFM run yet")
        return
    s = json.loads(PROG.read_text())
    print(f"phase={s['phase']} config={s['config']} hosts {s['hosts_done']}/{s['hosts_total']} "
          f"configs {s['configs_done']}/{s['configs_total']} scored={s['scored']} finished={s['finished']}")
    print("last:", s["last"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "status"])
    ap.add_argument("--smoke", action="store_true", help="2 synthetic hosts + 1 real, forecasts only")
    a = ap.parse_args()
    bb.BOUT.mkdir(parents=True, exist_ok=True)
    run(a.smoke) if a.cmd == "run" else status()


if __name__ == "__main__":
    main()
