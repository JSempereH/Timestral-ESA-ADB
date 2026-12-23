"""E4 with noise-robust dynamic mode decomposition (DMD) across time windows.

Every detector is online and unsupervised. The model is PyDMD's `BOPDMD` through `tsbench.dmd`: total least-squares
start, optimized DMD with Re(w) <= 0, bagging. Its h-ahead residual goes through the same CUSUM, per-channel calibration and paired
attribution as every other E4 detector (`bench_change.score_detector`).

Families (names read dmd-<family>-d<delay span>-b<training days>-h<horizon>:<resolution>):
    dmd-fix    fitted once on the b days before t0 - 28 d. Horizon `free` = extrapolation of the training record,
               never updated with new data (how arXiv 2404.12396 forecasts).
    dmd-roll   same model (no bagging) refitted every day on the last b days (1 day lag).
    dmd-modes  modes re-estimated every 3 hours on the last 2 days; CUSUM on amplitude and frequency of the main
               oscillation and on the fit error (5 min).
    dmd-mv     one model of the 47 target channels (synthetic hosts); residual of the host channel.
    dmd-ls     exact DMD without noise correction, control only.
The configuration of each family is chosen on the calibration hosts and compared on the test hosts.

Usage:
    python scripts/bench_change_dmd.py run [--workers 4] [--smoke]
    python scripts/bench_change_dmd.py status | report
`run` is resumable per host; progress in results/change/dmd/progress.json.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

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
import bench_change_mv as mv  # noqa: E402
from tsbench.changepoint import DAY, increments, standardise  # noqa: E402
from tsbench.dmd import FAILED, delay_matrix, fit_dmd, main_oscillation  # noqa: E402

DOUT = bc.OUT / "dmd"
DRAW = DOUT / "raw"
NULLS = ("null", "real")
FREE = 0
GRID = {  # resolution -> bin seconds, delay lengths (steps), training days, horizons (steps), bagging refits,
         # one training snapshot every `stride` steps (each holds all its delays, so no sample is lost), most modes
    "1h": dict(bin=3600, d=(24, 48, 168), b=(7, 26, 60), h=(1, 6, 24, 72, 168, FREE), bag=5, stride=1, r=20),
    "5min": dict(bin=300, d=(12, 48, 288), b=(7, 26, 60), h=(1, 12, 36, 72, 288, 2016, FREE), bag=3, stride=12, r=8),
}
LS = {"1h": (48, 26), "5min": (288, 26)}
ROLL_B, ROLL_H = (7, 14, 26), (6, 24, 72)              # 1 h, 48 delays
MV_D, MV_H, MV_B = (6, 24), (1, 6, 24, 72), 26         # 1 h, 47 channels
MODE_W, MODE_D = 576, 72                               # 5 min: 2-day window, 6-h delays


def _lab(steps: int, sec: int) -> str:
    if steps == FREE:
        return "free"
    m = steps * sec // 60
    return f"{m}m" if m < 60 else f"{m // 60}h"


def _z(res: np.ndarray, scale: float) -> np.ndarray:
    return res / scale


def _scale(res: np.ndarray) -> float:
    r = res[np.isfinite(res)]
    if not len(r):
        return 1.0
    return float(1.4826 * np.median(np.abs(r - np.median(r))) or np.std(r) or 1.0)


def _resid(y, E, rows, model, h, steps):
    """y[i] - forecast made h steps earlier, for i in rows (E covers all steps from index 0 of `rows` - h)."""
    if h == FREE:
        return y[rows] - model.free_run(steps[rows])
    return y[rows] - E(rows - h) @ model.predictor(h)


# ---------------------------------------------------------------- streams of one host

def _series(h, s, host, res):
    tb, y, _ = bc._agg_series(h, s, *host, res)
    return tb, bb._ffill(y)


def _span(tb, h, s):
    """Scored steps: from t0 - 27 d for nominal streams, t0 - 1 d otherwise (what the CUSUM reads)."""
    return np.where(tb >= h.t0 - (bb.ANCHOR_D if s.kind in NULLS else 1) * DAY)[0]


def fixed_streams(h, S, host, res) -> dict:
    g, out, models, norm = GRID[res], {}, {}, None
    anchor = int(np.floor((h.t0 - bb.ANCHOR_D * DAY) / DAY))
    cfgs = [("fix", d, b, "bop") for d in g["d"] for b in g["b"]] + [("ls", *LS[res], "ls")]
    for s in S.itertuples():
        tb, y = _series(h, s, host, res)
        steps = np.round(tb / g["bin"]).astype(np.int64)
        if norm is None:
            m = bb._bank_mask(tb, anchor, 26)
            norm = (y[m].mean(), y[m].std() or 1.0)
        y = (y - norm[0]) / norm[1]
        rows = _span(tb, h, s)
        for fam, d, b, method in cfgs:
            def E(i, d=d, y=y):
                return delay_matrix(y, d, i)

            key = (fam, d, b)
            if key not in models:  # the first scenario is the null twin; data before t0 are common to all
                bank = np.where(bb._bank_mask(tb, anchor, b))[0]
                bank = bank[bank >= d - 1 + max(g["h"])]
                mod = fit_dmd(E(bank), steps[bank], method, g["bag"], g["r"], stride=g["stride"])
                models[key] = (mod, {} if mod is None else {q: _scale(_resid(y, E, bank, mod, q, steps)) for q in g["h"]})
            mod, sc = models[key]
            for q in g["h"]:
                name = f"dmd-{fam}-d{_lab(d, g['bin'])}-b{b}-h{_lab(q, g['bin'])}:{res}"
                z = np.zeros(len(rows)) if mod is None else _z(_resid(y, E, rows, mod, q, steps), sc[q])
                out.setdefault(name, {})[s.sid] = (tb[rows], increments(z))
    return out


def rolling_streams(h, S, host) -> dict:
    out, d, null = {}, 48, {}
    for s in S.itertuples():
        tb, y = _series(h, s, host, "1h")
        steps, day = np.round(tb / 3600).astype(np.int64), np.floor(tb / DAY).astype(int)
        rows = _span(tb, h, s)

        def E(i, y=y):
            return delay_matrix(y, d, i)

        for b in ROLL_B:
            Z = {q: np.zeros(len(rows)) for q in ROLL_H}
            for d0 in np.unique(day[rows]):
                cur = day[rows] == d0
                clean = (d0 - 1) * DAY <= h.t0         # training days all before t0: same fit as the null twin
                if clean and (b, d0) in null:
                    mod, sc = null[b, d0]
                else:
                    bank = np.where((day >= d0 - 1 - b) & (day < d0 - 1))[0]
                    bank = bank[bank >= d - 1 + max(ROLL_H)]
                    x = y[bank]
                    mu, sd = x.mean(), x.std() or 1.0
                    mod = fit_dmd((E(bank) - mu) / sd, steps[bank], "bop", 0)
                    if mod is None:
                        sc = None
                    else:
                        sc = {"mu": mu, "g": {q: mod.predictor(q) for q in ROLL_H}}
                        for q in ROLL_H:
                            sc[q] = _scale(y[bank] - mu - (E(bank - q) - mu) @ sc["g"][q])
                    if s.kind in NULLS:
                        null[b, d0] = (mod, sc)
                if mod is None:
                    continue
                i = rows[cur]
                for q in ROLL_H:
                    Z[q][cur] = (y[i] - sc["mu"] - (E(i - q) - sc["mu"]) @ sc["g"][q]) / sc[q]
            for q in ROLL_H:
                out.setdefault(f"dmd-roll-d48h-b{b}-h{q}h:1h", {})[s.sid] = (tb[rows], increments(Z[q]))
    return out


def mode_streams(h, S, host) -> dict:
    """Three-hourly amplitude, frequency and fit error of the main oscillation (periods up to 12 h; the reference
    frequency is the strongest one in the bank)."""
    out, null, f_min = {}, None, 4 / MODE_W              # at least 4 cycles in the window
    anchor = int(np.floor((h.t0 - bb.ANCHOR_D * DAY) / DAY))
    name = "dmd-modes-d6h-w2d:5min"

    def window(yz, i):
        r = np.arange(i - MODE_W + MODE_D, i + 1, 2)
        return delay_matrix(yz, MODE_D, r), r.astype(float)

    for s in S.itertuples():
        tb, y = _series(h, s, host, "5min")
        nominal = s.kind in NULLS
        if null is None:
            bank = np.where(bb._bank_mask(tb, anchor, 7))[0]
            mu, sd = y[bank].mean(), y[bank].std() or 1.0
            ends = [i for i in bank[:: MODE_W // 4] if i >= MODE_W]
            ref = [main_oscillation(*window((y - mu) / sd, i), f_min) for i in ends]
            ref = [q for q in ref if np.isfinite(q[1])]
            f_ref = float(np.median([q[1] for q in ref])) if ref else None
        at = np.arange(int(np.ceil(tb[0] / 10800)), int(tb[-1] // 10800) + 1) * 10800.0
        at = at[at >= h.t0 - (36 * DAY if nominal else 0)]       # 8 more days for the lagged reference
        F = np.full((len(at), 3), np.nan)
        if f_ref is not None:
            yz = (y - mu) / sd
            for n, i in enumerate(np.searchsorted(tb, at, side="right") - 1):
                if i >= MODE_W:
                    a, f, err = main_oscillation(*window(yz, i), f_min, f_ref)
                    F[n] = np.log(a + 0.01), f / f_ref, np.log(err + 1e-4)
        if nominal:
            null = (at, F)
        else:
            k = null[0] < h.t0
            at, F = np.concatenate([null[0][k], at]), np.vstack([null[1][k], F])
        inc = np.concatenate([increments(standardise(at, F[:, c]), ("up", "down")) for c in range(3)], 1)
        k = at >= h.t0 - (bb.ANCHOR_D if nominal else 1) * DAY
        out.setdefault(name, {})[s.sid] = (at[k], inc[k])
    return out


def mv_streams(h, S) -> dict:
    out = {}
    m, chans = mv._ctx()
    tb, X0 = mv.host_matrix(m, chans, h)
    j, anchor = chans.index(h.channel), int(np.floor((h.t0 - bb.ANCHOR_D * DAY) / DAY))
    bank0 = np.where(bb._bank_mask(tb, anchor, MV_B))[0]
    steps, models = np.arange(len(tb)), {}
    for s in S.itertuples():
        Xs = mv.scenario_matrix(h, s, tb, X0, j)
        rows = _span(tb, h, s)
        for var, lagref in mv.VARIANTS.items():
            X = mv.prep(tb, Xs, lagref)
            for d in MV_D:
                if (var, d) not in models:
                    mu, sd = X[bank0].mean(0), X[bank0].std(0)
                    sd = np.where(sd > 0, sd, 1.0)
                    Z = (X - mu) / sd
                    bank = bank0[bank0 >= d - 1 + max(MV_H)]
                    mod = fit_dmd(delay_matrix(Z, d, bank), steps[bank], "bop", 3)
                    o = (j + 1) * d - 1                  # newest value of the host channel in the state
                    G = {q: mod.predictor(q, o) for q in MV_H}
                    sc = {q: _scale(Z[bank, j] - delay_matrix(Z, d, bank - q) @ G[q]) for q in MV_H}
                    models[var, d] = (mu, sd, G, sc)
                mu, sd, G, sc = models[var, d]
                Z = (X - mu) / sd
                for q in MV_H:
                    z = (Z[rows, j] - delay_matrix(Z, d, rows - q) @ G[q]) / sc[q]
                    out.setdefault(f"dmd-mv-{var}-d{d}h-b{MV_B}-h{q}h:1h", {})[s.sid] = (tb[rows], increments(z))
    return out


# ---------------------------------------------------------------- run / status

PARTS = {"fix-1h": lambda h, S, x: fixed_streams(h, S, x, "1h"), "fix-5min": lambda h, S, x: fixed_streams(h, S, x, "5min"),
         "roll": rolling_streams, "modes": mode_streams, "mv": lambda h, S, x: mv_streams(h, S)}


def _tables():
    return pd.read_parquet(bc.OUT / "hosts.parquet"), pd.read_parquet(bc.OUT / "scenarios.parquet")


def _score_host(part: str, host: str) -> str:
    p = DRAW / part / f"{host}.parquet"
    if p.exists():
        return f"cached {part} {host}"
    t1 = time.time()
    FAILED["n"] = 0
    H, S = _tables()
    H, S = H[H.host == host], S[S.host == host]
    S = pd.concat([S[S.kind.isin(NULLS)], S[~S.kind.isin(NULLS)]])  # null twin first
    h = next(H.itertuples())
    frames = []
    for name, st in PARTS[part](h, S, bc.load_host(h)).items():
        bc.detector_streams = lambda det, H_, S_, st=st: st
        r = bc.score_detector({"name": name}, H, S)
        frames += [pd.DataFrame(r[0]).assign(window="calib"), pd.DataFrame(r[1]).assign(window="monitor")]
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    pd.concat(frames, ignore_index=True).to_parquet(tmp)
    tmp.rename(p)
    return f"scored {part} {host} in {time.time() - t1:.0f} s, {FAILED['n']} failed fits"


def _progress(**kw) -> None:
    p = DOUT / "progress.json"
    s = json.loads(p.read_text()) if p.exists() else {}
    s.update(kw)
    p.write_text(json.dumps(s, indent=1))


def run(workers: int, only: list[str] | None, smoke: bool) -> None:
    from concurrent.futures import ProcessPoolExecutor, as_completed
    H, _ = _tables()
    if smoke:
        H = pd.concat([H[H.periodic].head(1), H[H.kind == "real"].head(1)])
    jobs = [(p, h.host) for p in PARTS if not only or p in only for h in H.itertuples()
            if p != "mv" or h.kind == "synthetic"]
    t0, failed = time.time(), []
    _progress(total=len(jobs), done=0, failed=[], started=time.strftime("%F %T"), finished=None)
    with ProcessPoolExecutor(workers) as ex:
        futs = {ex.submit(_score_host, *j): j for j in jobs}
        for n, f in enumerate(as_completed(futs), 1):
            try:
                msg = f.result()
            except Exception as e:
                msg = f"FAILED {futs[f]}: {type(e).__name__}: {e}"
                failed.append(msg)
            _progress(done=n, last=msg, failed=failed, elapsed_s=round(time.time() - t0))
            print(f"[{n}/{len(jobs)}] {msg}", flush=True)
    _progress(finished=time.strftime("%F %T"))


def status() -> None:
    p = DOUT / "progress.json"
    print(p.read_text() if p.exists() else "no run yet")


# ---------------------------------------------------------------- report

REFS = ("base-pca-fixed26:1h", "base-pca-fixed7:1h", "base-pca5-fixed26:5min", "base-ar-short-fixed26:1h", "ref-1h", "ref-1min", "5M-5min:emb")


EXPLORE = ("dmd-fix-d24h-b26-hfree:5min", "dmd-fix-d24h-b7-hfree:5min")  # noticed after seeing the results


def _family(name: str) -> str:
    return "-".join(name.split("-")[:2]) + ("-" + name.split("-")[2] if name.startswith("dmd-mv") else "") + \
        (":" + name.split(":")[1] if name.startswith(("dmd-fix", "dmd-ls")) else "")


def _load() -> pd.DataFrame:
    parts = [pd.read_parquet(p) for p in sorted(DRAW.glob("*/*.parquet"))]
    for r in REFS:
        f = r.replace(":", "__") + ".parquet"
        parts.append(pd.read_parquet((bb.BRAW if r.startswith("base-") else bc.RAW / "score") / f))
    return pd.concat(parts, ignore_index=True)


def report() -> None:
    H, S = _tables()
    W = pd.read_parquet(bc.OUT / "wander.parquet")
    steady, split, rid = set(W.host[W.wander_sigma <= 1]), H.set_index("host").split, H.set_index("host").real_id
    A = _load()
    C = A[(A.window == "calib") & (A.alarms == 0)]
    base = C.groupby(["detector", "host"]).j.min().rename("base").reset_index()
    M = A[A.window == "monitor"].merge(base, on=["detector", "host"])
    M["kk"] = M.j - M.base
    M = M[M.kk.between(0, bc.K_MAX)]
    op = bc.operating_points(M, S, H)
    op = op[op.target == "1/30d"].set_index("detector")
    inj = S[~S.kind.isin(NULLS)].copy()
    inj["split"], inj["steady"] = inj.host.map(split), inj.host.isin(steady)
    big = inj.groupby("kind").mag.transform("max") == inj.mag
    small = (inj.kind.isin(["level", "ramp"]) & (inj.mag <= 0.5)) | ((inj.kind == "variance") & (inj.mag <= 1.5))
    rows, det, kinds = [], {}, {}
    for name, m in M.groupby("detector"):
        if name not in op.index:
            print("no operating point:", name)
            continue
        m = m[m.kk == op.k[name]]
        twin = m[m.kind == "null"].set_index("host").delay_s
        dl = inj.sid.map(m.set_index("sid").delay_s)
        d = dl.notna() & ~(dl >= inj.host.map(twin))
        det[name] = d
        cell = lambda sel: d[sel].groupby([inj.kind[sel], inj.mag[sel]]).mean().mean()  # noqa: E731
        grp = lambda ks: d[big & inj.steady & inj.kind.isin(ks)].mean()  # noqa: E731
        kinds[name] = d.groupby([inj.kind, inj.mag]).mean()
        re = m[m.kind == "real"]
        hit = re[re.delay_s <= DAY].host.map(rid).value_counts()
        rows.append({"detector": name, "family": _family(name) if name.startswith("dmd") else "reference",
                     "large": grp(["level", "ramp"]), "small": d[small & inj.steady].mean(),
                     "shape": grp(["amplitude", "period", "phase"]), "variance": grp(["variance"]), "mean": cell(inj.split != ""),
                     "mean_calib": cell(inj.split == "calib"), "mean_test": cell(inj.split == "test"),
                     "fa_calib": op.fa_calib[name], "fa_test": op.fa_test[name],
                     "id_633": int(hit.get("id_633", 0)), "id_635": int(hit.get("id_635", 0))})
    T = pd.DataFrame(rows).set_index("detector")
    T.to_parquet(DOUT / "summary.parquet")
    best = [g.mean_calib.idxmax() for f, g in T.groupby("family") if f != "reference"]
    cols = [c for c in T.columns if c != "family"]
    L = ["# E4: noise-robust DMD across time windows\n",
         "Detection within 7 days at 1 false alarm per 30 channel-days, paired with the null twin. `large` = level and ramp of "
         "magnitude 2, `small` = level and ramp up to 0.5 and variance up to 1.5, `shape` = largest amplitude, period and phase "
         "change, `variance` = largest variance change (all on steady hosts); `mean` = mean over the change types and magnitudes, "
         "all hosts; `id_*` = real channels flagged within 24 h (of 10 and 16; not scored for dmd-mv).\n",
         "## Best configuration of each family (chosen on the calibration hosts) and references\n",
         bc.md(T.loc[best + [r for r in REFS if r in T.index], cols].round(3).reset_index(), index=False), "",
         "## Paired difference in detection on the test hosts (95 % bootstrap over hosts)\n",
         "The free-run rows at 5 min were picked after seeing the results: exploratory, not a confirmed comparison.\n"]
    hosts = np.array(sorted(inj.host[inj.split == "test"].unique()))
    q = np.random.default_rng(0).integers(0, len(hosts), (4000, len(hosts)))
    diff = []
    for b in best + [e for e in EXPLORE if e in det]:
        for r in REFS:
            v = (det[b].astype(float) - det[r].astype(float)).groupby(inj.host).agg(["sum", "size"]).loc[hosts].to_numpy()
            s = v[q].sum(1)
            lo, hi = np.percentile(s[:, 0] / s[:, 1], [2.5, 97.5])
            diff.append({"dmd": b + (" (exploratory)" if b in EXPLORE and b not in best else ""), "reference": r, "difference": f"{v[:, 0].sum() / v[:, 1].sum():+.3f}",
                         "95% CI": f"[{lo:+.3f}, {hi:+.3f}]"})
    L += [bc.md(pd.DataFrame(diff), index=False), "", "## By change type and magnitude\n"]
    K = pd.DataFrame({k: kinds[k] for k in best + ["base-pca-fixed26:1h", "ref-1min"]}).round(2)
    L += [bc.md(K.reset_index(), index=False), "", "## Effect of the time windows (`mean`, all hosts; `large` in brackets)\n"]
    for res in GRID:
        F = T[T.family == f"dmd-fix:{res}"].copy()
        if F.empty:
            continue
        F[["delays", "train", "horizon"]] = [x.split(":")[0].split("-")[2:5] for x in F.index]
        F["v"] = [f"{a:.2f} ({b:.2f})" for a, b in zip(F["mean"], F.large)]
        P = F.pivot(index=["delays", "train"], columns="horizon", values="v")
        P = P[[f"h{_lab(x, GRID[res]['bin'])}" for x in GRID[res]["h"] if f"h{_lab(x, GRID[res]['bin'])}" in P]]
        L += [f"### {res}\n", bc.md(P.reset_index(), index=False), ""]
    L += ["## Every configuration\n", bc.md(T[cols].round(3).reset_index(), index=False), ""]
    (DOUT / "tables.md").write_text("\n".join(L))
    print(f"wrote {DOUT / 'tables.md'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "status", "report"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="+", choices=list(PARTS))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    DOUT.mkdir(parents=True, exist_ok=True)
    {"run": lambda: run(a.workers, a.only, a.smoke), "status": status, "report": report}[a.cmd]()


if __name__ == "__main__":
    main()
