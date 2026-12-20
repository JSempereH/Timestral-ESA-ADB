"""E4 follow-ups to the SOTA review (docs/SOTA_PM.md section 8). All online and unsupervised, same hosts and
calibration as the other E4 detectors; results go to results/change/baselines/raw/ beside the other baselines.

    base-pcaf-fixed{7,26,60}:1h  PCA (T^2 + SPE) on 24-h windows plus shape and spectrum features (std, roughness,
                                 range, FFT components of the daily cycle and harmonics, 7-day mean/std), fitted
                                 once on the bank.
    base-glr-ar:1h / base-glr-pcaf:1h      windowed GLR (max over onsets in the last 72 h of S^2/k) on the standardised
                                 AR-short residual / on the PCA-shape score.
    base-bocpd-ar:1h / base-bocpd-pcaf:1h  Bayesian online changepoint detection (Adams & MacKay 2007, Normal-Inverse-
                                 Gamma, hazard 1/250, run lengths truncated at 240): logit of P(change in the last 24 h).
    base-cnn:5min                CNN one-step forecaster (conv-pool-conv-pool-linear on the last 100 five-minute bins,
                                 own implementation in the style of TSB-AD's CNN: TSB-AD pins numpy 1.x/pandas 3.0 and was not
                                 installed), trained once per host on the bank, CUSUM on its residuals.
GLR and BOCPD statistics have no restart state, so alarms use a 24-h refractory period instead of the CUSUM restart.
Fusion (OR of two detectors each at FA 1/100 d) is evaluated by `report`.

    python scripts/bench_change_next.py run [--workers 3] [--smoke]
    python scripts/bench_change_next.py status | report
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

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
from tsbench.changepoint import DAY, increments  # noqa: E402

NOUT = bb.BOUT / "next"
GLR_W, GLR_TH = 72, np.geomspace(3, 3000, 56)
BOC_TH = np.linspace(0.5, 28.0, 56)
REFRACTORY = 24

DETS = (
    [{"name": f"base-pcaf-fixed{b}:1h", "kind": "pcaf", "res": "1h", "bank": b} for b in (7, 26, 60)] +
    [{"name": "base-glr-ar:1h", "kind": "glr", "src": "ar", "res": "1h"},
     {"name": "base-bocpd-ar:1h", "kind": "bocpd", "src": "ar", "res": "1h"},
     {"name": "base-glr-pcaf:1h", "kind": "glr", "src": "pcaf", "res": "1h"},
     {"name": "base-bocpd-pcaf:1h", "kind": "bocpd", "src": "pcaf", "res": "1h"},
     {"name": "base-cnn:5min", "kind": "cnn", "res": "5min", "bank": 26}] +
    # resolution check (is the CNN's variance / wandering-host advantage the 5-min bins or the architecture?)
    [{"name": f"base-pca5-fixed{b}:5min", "kind": "pca5", "res": "5min", "bank": b} for b in (7, 26)] +
    [{"name": "base-ar5-short-fixed26:5min", "kind": "ar5", "res": "5min", "bank": 26, "lags": [1, 2, 3, 288, 576]},
     {"name": "base-ar5-day-fixed26:5min", "kind": "ar5", "res": "5min", "bank": 26, "lags": [288, 576, 864, 2016]}]
)


# ---------------------------------------------------------------- PCA with shape features

def shape_features(y: np.ndarray) -> np.ndarray:
    """Per hourly step: last 24 values, their std, roughness, range, FFT components of the 1-3 cycles/day, and the
    7-day mean and std."""
    E = bb.windows(y, 24)
    mean = E.mean(1, keepdims=True)
    F = np.fft.rfft(E - mean, axis=1)[:, 1:4]
    W7 = bb.windows(y, 168)
    return np.column_stack([E, E.std(1), np.abs(np.diff(E, axis=1)).mean(1), E.max(1) - E.min(1),
                            F.real, F.imag, W7.mean(1), W7.std(1)])


def pcaf_scores(tb: np.ndarray, y: np.ndarray, anchor: int, bank: int) -> np.ndarray:
    return bb.pca_scores(tb, shape_features(bb._ffill(y)), anchor, bank, 10_000, n_pc=8)


def _ref_z(u: np.ndarray, tb: np.ndarray, anchor: int, ref_d: int = 7) -> np.ndarray:
    """Robust z of a score stream against its own first `ref_d` days after the anchor (nominal, known online by then)."""
    day = np.floor(tb / DAY).astype(np.int64)
    m = (day >= anchor) & (day < anchor + ref_d) & np.isfinite(u)
    if m.sum() < 20:
        return np.full(len(u), np.nan)
    med = np.median(u[m])
    sc = 1.4826 * np.median(np.abs(u[m] - med)) or (np.std(u[m]) or 1.0)
    return (u - med) / sc


def source_stream(src: str, tb: np.ndarray, y: np.ndarray, anchor: int) -> np.ndarray:
    yf = bb._ffill(y)
    if src == "ar":
        return bb.ar_scores(tb, yf, anchor, 26, [1, 2, 3, 24, 48])
    return _ref_z(np.arcsinh(pcaf_scores(tb, y, anchor, 26)), tb, anchor)  # arcsinh tames the heavy right tail


# ---------------------------------------------------------------- change statistics

def glr_stat(z: np.ndarray, W: int = GLR_W) -> np.ndarray:
    """Windowed GLR for a mean shift of unit-variance data: max over the last k <= W steps of (sum z)^2 / k."""
    zz = np.nan_to_num(z)
    c = np.concatenate([[0.0], np.cumsum(zz)])
    G = np.zeros(len(z))
    for k in range(1, W + 1):
        s = c[k:] - c[:-k]
        G[k - 1:] = np.maximum(G[k - 1:], s * s / k)
    G[~np.isfinite(z)] = np.nan
    return G


def bocpd_stat(z: np.ndarray, hazard: float = 1 / 250, rmax: int = 240, L: int = REFRACTORY) -> np.ndarray:
    """Adams-MacKay BOCPD with a Normal-Inverse-Gamma model; returns logit P(run length <= L) at each step."""
    from scipy.special import gammaln, logsumexp
    n = len(z)
    out = np.full(n, np.nan)
    fin = np.flatnonzero(np.isfinite(z))
    if fin.size == 0:
        return out
    mu, kap, alp, bet = np.array([0.0]), np.array([1.0]), np.array([1.0]), np.array([1.0])
    logR = np.array([0.0])
    lh, l1h = np.log(hazard), np.log1p(-hazard)
    for t in range(fin[0], n):
        x = z[t]
        if not np.isfinite(x):
            continue
        df = 2 * alp
        s2 = bet * (kap + 1) / (alp * kap)
        lp = gammaln((df + 1) / 2) - gammaln(df / 2) - 0.5 * np.log(df * np.pi * s2) - (df + 1) / 2 * np.log1p((x - mu) ** 2 / (df * s2))
        new = np.concatenate([[logsumexp(logR + lp) + lh], logR + lp + l1h])
        new -= logsumexp(new)
        mu, kap, alp, bet = (np.concatenate([[0.0], (kap * mu + x) / (kap + 1)]), np.concatenate([[1.0], kap + 1]),
                             np.concatenate([[1.0], alp + 0.5]),
                             np.concatenate([[1.0], bet + kap * (x - mu) ** 2 / (2 * (kap + 1))]))
        if len(new) > rmax + 1:
            new, mu, kap, alp, bet = new[:rmax + 1], mu[:rmax + 1], kap[:rmax + 1], alp[:rmax + 1], bet[:rmax + 1]
            new -= logsumexp(new)
        logR = new
        p = float(np.exp(logsumexp(logR[:L + 1])))
        out[t] = np.log(p + 1e-12) - np.log1p(-p + 1e-12)
    return out


def alarms_refractory(stat: np.ndarray, th: np.ndarray, count_from: int, onset: int, refr: int = REFRACTORY):
    """Alarms (stat > threshold, then silent for `refr` steps) for every threshold: counts from `count_from`, first
    alarm index >= onset (-1 if none)."""
    n_alarm = np.zeros(len(th), np.int32)
    first = np.full(len(th), -1, np.int64)
    s = np.nan_to_num(stat, nan=-np.inf)
    for j, thr in enumerate(th):
        last = -10**9
        for i in np.flatnonzero(s > thr):
            if i - last >= refr:
                last = i
                if i >= count_from:
                    n_alarm[j] += 1
                if first[j] < 0 and i >= onset:
                    first[j] = i
    return n_alarm, first


def stat_streams(det: dict, H: pd.DataFrame, S: pd.DataFrame) -> dict:
    out = {}
    for h in H.itertuples():
        t, x, st = bc.load_host(h)
        anchor = int(np.floor((h.t0 - bb.ANCHOR_D * DAY) / DAY))
        for s in S[S.host == h.host].itertuples():
            tb, y, _ = bc._agg_series(h, s, t, x, st, "1h")
            z = source_stream(det["src"], tb, y, anchor)
            out[s.sid] = (tb, glr_stat(z) if det["kind"] == "glr" else bocpd_stat(z))
    return out


def score_stat(det: dict, H: pd.DataFrame, S: pd.DataFrame):
    th = GLR_TH if det["kind"] == "glr" else BOC_TH
    streams = stat_streams(det, H, S)
    hmap, sidx = H.set_index("host"), S.set_index("sid")
    rows_cal, rows_mon = [], []
    for sid, (tt, stat) in streams.items():
        s, h = sidx.loc[sid], hmap.loc[sidx.loc[sid].host]
        if s.kind in ("null", "real"):
            sel = (tt >= h.t0 - bc.CALIB_D[0] * DAY) & (tt < h.t0 - bc.CALIB_D[1] * DAY)
            n_alarm, _ = alarms_refractory(stat[sel], th, 0, 10**9)
            for j in range(len(th)):
                rows_cal.append({"detector": det["name"], "sid": sid, "host": h.name, "j": j, "alarms": int(n_alarm[j]),
                                 "days": float(bc.CALIB_D[0] - bc.CALIB_D[1])})
        sel = tt >= h.t0 - bc.WARM_D * DAY
        tsel, ssel = tt[sel], stat[sel]
        onset = int(np.searchsorted(tsel, h.t0))
        n_alarm, first = alarms_refractory(ssel, th, onset, onset)
        days = (tsel[-1] - h.t0) / DAY if len(tsel) else 0.0
        for j in range(len(th)):
            f = first[j]
            rows_mon.append({"detector": det["name"], "sid": sid, "host": h.name, "kind": s.kind, "j": j,
                             "alarms": int(n_alarm[j]), "days": float(days),
                             "delay_s": float(tsel[f] - h.t0) if f >= 0 else np.nan})
    return rows_cal, rows_mon


# ---------------------------------------------------------------- CNN forecaster

def _cnn_host(h, Sh: pd.DataFrame) -> dict:
    import torch
    from torch import nn
    torch.set_num_threads(2)
    torch.manual_seed(0)
    win = 100
    t, x, st = bc.load_host(h)
    anchor = int(np.floor((h.t0 - bb.ANCHOR_D * DAY) / DAY))
    base = next(s for s in Sh.itertuples() if s.kind in ("null", "real"))
    tb, y, _ = bc._agg_series(h, base, t, x, st, "5min")
    yf = bb._ffill(y)
    bank = bb._bank_mask(tb, anchor, 26)
    mu, sd = yf[bank].mean(), yf[bank].std() or 1.0
    Wn = np.lib.stride_tricks.sliding_window_view((yf - mu) / sd, win + 1)  # row r: values r..r+win, target last
    idx_target = np.arange(win, len(yf))
    tr = bank[idx_target]
    Xtr = torch.tensor(Wn[tr][:, :win], dtype=torch.float32).unsqueeze(1)
    ytr = torch.tensor(Wn[tr][:, win], dtype=torch.float32)
    net = nn.Sequential(nn.Conv1d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2), nn.Conv1d(32, 32, 3, padding=1),
                        nn.ReLU(), nn.MaxPool1d(2), nn.Flatten(), nn.Linear(32 * (win // 4), 1))
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    for _ in range(12):
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), 128):
            b = perm[i:i + 128]
            opt.zero_grad()
            nn.functional.mse_loss(net(Xtr[b]).squeeze(1), ytr[b]).backward()
            opt.step()
    net.eval()

    def resid(yy: np.ndarray, lo: int) -> np.ndarray:
        z = np.full(len(yy), np.nan)
        W = np.lib.stride_tricks.sliding_window_view((yy - mu) / sd, win + 1)
        ids = np.arange(max(lo, win), len(yy))
        with torch.no_grad():
            pred = np.concatenate([net(torch.tensor(W[ids[i:i + 4096] - win][:, :win], dtype=torch.float32).unsqueeze(1)).squeeze(1).numpy()
                                   for i in range(0, len(ids), 4096)])
        z[ids] = (yy[ids] - mu) / sd - pred
        return z

    zb = resid(yf, int(np.argmax(bank)))
    m = bank & np.isfinite(zb)
    scale = 1.4826 * np.median(np.abs(zb[m] - np.median(zb[m]))) or (np.std(zb[m]) or 1.0)
    out = {}
    for s in Sh.itertuples():
        tbs, ys, _ = bc._agg_series(h, s, t, x, st, "5min")
        lo = int(np.searchsorted(tbs, h.t0 - (27 * DAY if s.kind in ("null", "real") else 2 * DAY)))
        z = resid(bb._ffill(ys), lo) / scale
        z[np.floor(tbs / DAY) < anchor] = np.nan
        out[s.sid] = (tbs, increments(z, ("up", "down", "spread")))
    return out


_prev_streams = bc.detector_streams


def _dispatch(det: dict, H: pd.DataFrame, S: pd.DataFrame) -> dict:
    k = det.get("kind")
    if k == "pcaf":
        out = {}
        for h in H.itertuples():
            t, x, st = bc.load_host(h)
            anchor = int(np.floor((h.t0 - bb.ANCHOR_D * DAY) / DAY))
            for s in S[S.host == h.host].itertuples():
                tb, y, _ = bc._agg_series(h, s, t, x, st, "1h")
                out[s.sid] = (tb, increments(pcaf_scores(tb, y, anchor, det["bank"]), ("pos",)))
        return out
    if k in ("pca5", "ar5"):
        out = {}
        for h in H.itertuples():
            t, x, st = bc.load_host(h)
            anchor = int(np.floor((h.t0 - bb.ANCHOR_D * DAY) / DAY))
            for s in S[S.host == h.host].itertuples():
                tb, y, _ = bc._agg_series(h, s, t, x, st, "5min")
                yf = bb._ffill(y)
                if k == "pca5":
                    z = bb.pca_scores(tb, bb.windows(yf, 48), anchor, det["bank"], 10_000)
                    out[s.sid] = (tb, increments(z, ("pos",)))
                else:
                    z = bb.ar_scores(tb, yf, anchor, det["bank"], det["lags"])
                    out[s.sid] = (tb, increments(z, ("up", "down", "spread")))
        return out
    if k == "cnn":
        out = {}
        for h in H.itertuples():
            out.update(_cnn_host(h, S[S.host == h.host]))
        return out
    return _prev_streams(det, H, S)


bc.detector_streams = _dispatch


# ---------------------------------------------------------------- run / status

def _log(msg: str) -> None:
    with open(NOUT / "next.log", "a") as f:
        f.write(f"{time.strftime('%F %T')} {msg}\n")
    print(msg, flush=True)


def _progress(state: dict) -> None:
    tmp = NOUT / "progress.tmp"
    tmp.write_text(json.dumps(state, indent=1))
    tmp.rename(NOUT / "progress.json")


def _score_one(det: dict, smoke: bool) -> str:
    raw = bb.BRAW if not smoke else NOUT / "smoke_raw"
    raw.mkdir(parents=True, exist_ok=True)
    p = raw / f"{det['name'].replace(':', '__')}.parquet"
    if p.exists():
        return f"cached {det['name']}"
    t1 = time.time()
    H = pd.read_parquet(bc.OUT / "hosts.parquet")
    S = pd.read_parquet(bc.OUT / "scenarios.parquet")
    if smoke:
        keep = list(H[H.kind == "synthetic"].host[:3]) + list(H[H.kind == "real"].host[:1])
        H, S = H[H.host.isin(keep)], S[S.host.isin(keep)]
    r = score_stat(det, H, S) if det["kind"] in ("glr", "bocpd") else bc.score_detector(det, H, S)
    df = pd.concat([pd.DataFrame(r[0]).assign(window="calib"), pd.DataFrame(r[1]).assign(window="monitor")])
    tmp = p.with_suffix(".tmp")
    df.to_parquet(tmp)
    tmp.rename(p)
    return f"scored {det['name']} in {time.time() - t1:.0f} s"


def run(workers: int, only: list[str] | None, smoke: bool) -> None:
    from concurrent.futures import ProcessPoolExecutor, as_completed
    dets = [d for d in DETS if not only or any(o in d["name"] for o in only)]
    t0 = time.time()
    state = {"total": len(dets), "done": 0, "started": time.strftime("%F %T"), "finished": None,
             "running": [d["name"] for d in dets], "last": None, "elapsed_s": 0}
    _progress(state)
    _log(f"start {len(dets)} detectors, {workers} workers")
    done = 0
    with ProcessPoolExecutor(workers) as ex:
        futs = {ex.submit(_score_one, d, smoke): d["name"] for d in dets}
        for fut in as_completed(futs):
            try:
                msg = fut.result()
            except Exception as e:
                msg = f"FAILED {futs[fut]}: {type(e).__name__}: {e}"
            done += 1
            state["running"].remove(futs[fut])
            state.update(done=done, last=msg, elapsed_s=round(time.time() - t0))
            _progress(state)
            _log(f"[{done}/{len(dets)}] {msg}")
    state["finished"] = time.strftime("%F %T")
    _progress(state)
    _log("finished")


def status() -> None:
    p = NOUT / "progress.json"
    if not p.exists():
        print("no run yet")
        return
    s = json.loads(p.read_text())
    print(f"{s['done']}/{s['total']} detectors in {s['elapsed_s'] / 60:.0f} min; finished={s['finished']}")
    print("last:", s["last"])
    print("running/pending:", ", ".join(s["running"]) or "-")


# ---------------------------------------------------------------- report with fusion

REFS = ["ref-5min", "base-pca-fixed26:1h", "base-pca-fixed7:1h", "base-ar-short-fixed26:1h", "5M-5min:emb", "clim-1h:res", "ref-1h"]
FUSE = [("base-pcaf-fixed26:1h", "5M-5min:emb"), ("base-pca-fixed26:1h", "5M-5min:emb"),
        ("base-pcaf-fixed26:1h", "base-ar-short-fixed26:1h"), ("base-pcaf-fixed26:1h", "clim-1h:res"),
        ("base-pca-fixed26:1h", "clim-1h:res")]


def report() -> None:
    S = pd.read_parquet(bc.OUT / "scenarios.parquet")
    H = pd.read_parquet(bc.OUT / "hosts.parquet")
    W = pd.read_parquet(bc.OUT / "wander.parquet")
    steady = set(W.host[W.wander_sigma <= 1.0])
    A = pd.concat([pd.read_parquet(p) for p in sorted(bb.BRAW.glob("*.parquet"))], ignore_index=True)
    Cm = pd.concat([A[A.window == "calib"].drop(columns=["window", "kind", "delay_s"]), pd.read_parquet(bc.OUT / "calib_alarms.parquet")])
    Mo = pd.concat([A[A.window == "monitor"].drop(columns=["window"]), pd.read_parquet(bc.OUT / "monitor.parquet")])
    names = [d["name"] for d in DETS if d["name"] in set(A.detector)] + REFS
    Cm, Mo = Cm[Cm.detector.isin(names)], Mo[Mo.detector.isin(names)]
    base = Cm[Cm.alarms == 0].groupby(["detector", "host"]).j.min().rename("base").reset_index()
    M = Mo.merge(base, on=["detector", "host"])
    M["kk"] = M.j - M.base
    M = M[M.kk.between(0, bc.K_MAX)]
    op = bc.operating_points(M, S, H)
    split = H.set_index("host").split
    nulls = S[S.kind == "null"][["sid", "host"]].assign(split=lambda d: d.host.map(split))
    inj_all = S[~S.kind.isin(["null", "real"])]

    def metrics(m: pd.DataFrame) -> dict:
        """m: one row per sid with delay_s, alarms, kind, host (single detector at one operating point)."""
        twin = m[m.kind == "null"].set_index("host").delay_s
        out = {}
        for lab, kinds in (("level_ramp", ["level", "ramp"]), ("shape", ["amplitude", "period", "phase"]), ("variance", ["variance"])):
            inj = S[S.kind.isin(kinds)]
            inj = inj[inj.mag == inj.groupby("kind").mag.transform("max")] if lab != "level_ramp" else inj[inj.mag == 2.0]
            d = inj[["sid", "host"]].merge(m[["sid", "delay_s"]], on="sid", how="left")
            d["det"] = d.delay_s.notna() & ~(d.delay_s >= d.host.map(twin))
            out[lab + "_steady"] = d[d.host.isin(steady)].det.mean()
            out[lab + "_wander"] = d[~d.host.isin(steady)].det.mean()
        d = inj_all[["sid", "host", "kind", "mag"]].merge(m[["sid", "delay_s"]], on="sid", how="left")
        d["det"] = d.delay_s.notna() & ~(d.delay_s >= d.host.map(twin))
        out["mean_all"] = d.det.mean()
        a = m[m.kind == "null"].assign(split=lambda x: x.host.map(split)).groupby("split").alarms.sum() / (nulls.groupby("split").size() * 7.0)
        out["fa_calib"], out["fa_test"] = a.get("calib", np.nan), a.get("test", np.nan)
        return out

    rows = []
    for target in ("1/30d", "1/100d"):
        for o in op[op.target == target].itertuples():
            m = M[(M.detector == o.detector) & (M.kk == o.k)]
            rows.append({"detector": o.detector, "target": target, **metrics(m)})
    for a_, b_ in FUSE:
        if not ({a_, b_} <= set(M.detector)):
            continue
        ka = op[(op.detector == a_) & (op.target == "1/100d")].k
        kb = op[(op.detector == b_) & (op.target == "1/100d")].k
        if ka.empty or kb.empty:
            continue
        ma = M[(M.detector == a_) & (M.kk == int(ka.iloc[0]))][["sid", "host", "kind", "delay_s", "alarms"]]
        mb = M[(M.detector == b_) & (M.kk == int(kb.iloc[0]))][["sid", "delay_s", "alarms"]]
        f = ma.merge(mb, on="sid", suffixes=("_a", "_b"))
        f["delay_s"] = f[["delay_s_a", "delay_s_b"]].min(axis=1)
        f["alarms"] = f.alarms_a + f.alarms_b
        rows.append({"detector": f"OR({a_} , {b_}) each at 1/100d", "target": "fusion", **metrics(f)})
    T = pd.DataFrame(rows)
    cols = ["detector", "level_ramp_steady", "shape_steady", "variance_steady", "level_ramp_wander", "mean_all", "fa_calib", "fa_test"]
    lines = ["# E4: PCA with shape features, GLR/BOCPD, CNN and fusion\n",
             "Detection within 7 days (paired with the null twin). `level_ramp` = level and ramp of magnitude 2; `shape` = amplitude, "
             "period and phase at the largest magnitude; `variance` = largest magnitude; `_steady` = 29 steady hosts, `_wander` = 11 "
             "wandering hosts; `mean_all` = every injected scenario. FA = alarms per channel-day in the null test week "
             "(calib/test hosts). GLR and BOCPD use a 24-h refractory period instead of the CUSUM restart.\n"]
    for target in ("1/30d", "1/100d", "fusion"):
        sub = T[T.target == target]
        if len(sub):
            lines += [f"## Target {target}\n", bc.md(sub[cols].round(3), index=False), ""]
    (NOUT / "tables.md").write_text("\n".join(lines))
    print(f"wrote {NOUT / 'tables.md'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "status", "report"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    NOUT.mkdir(parents=True, exist_ok=True)
    {"run": lambda: run(a.workers, a.only, a.smoke), "status": status, "report": report}[a.cmd]()


if __name__ == "__main__":
    main()
