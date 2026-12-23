"""E4 follow-up: why does the PCA beat DMD? The model or the way it is scored?

The PCA scores the whole 24-h window (T^2 + SPE); bench_change_dmd.py scores only the error of the newest value. Here both models get both scores, on the same
1-h series, 26 training days, calibration and paired rule (REPORT.md 7.10). Added after seeing the results of 7.10, so it explains them; it selects nothing.

    whole window            T^2 + SPE of the 24-h window on the subspace of the model (for DMD, the real span of its modes)
    last value              newest value minus its reconstruction (PCA) or its forecast made h hours before (DMD, OLS)
    forecast, whole window  DMD only: squared error of the 24 values of the window, forecast 24 h before
    OLS                     control of the implementation: best linear forecast from the same 24 lags

    python scripts/bench_change_dmd_pca.py run [--workers 6] | report
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_change_dmd as bd  # noqa: E402  (sets one BLAS thread per process)
from tsbench.changepoint import DAY, increments  # noqa: E402
from tsbench.dmd import delay_matrix, fit_dmd  # noqa: E402

bb, bc = bd.bb, bd.bc
OUT = bc.OUT / "dmd_pca"
RAW = OUT / "raw"
D, BANK, RANKS, SIGNED = 24, 26, (5, 20), ("up", "down", "spread")
PCA = "PCA rank 5, whole window"


def robust(bank: np.ndarray, x: np.ndarray) -> np.ndarray:
    m = np.median(bank)
    return (x - m) / (1.4826 * np.median(np.abs(bank - m)) or (np.std(bank) or 1.0))


def window_score(B: np.ndarray, X: np.ndarray, V: np.ndarray) -> np.ndarray:
    """The score of `bench_change_baselines.pca_scores` for any orthonormal basis V (lags, k)."""
    Ci = np.linalg.pinv(np.atleast_2d(np.cov((B @ V).T)))

    def parts(Z):
        P = Z @ V
        return np.einsum("ij,jk,ik->i", P, Ci, P), (Z * Z).sum(1) - (P * P).sum(1)
    (tb, sb), (tx, sx) = parts(B), parts(X)
    a, b = max(tb.mean(), 1e-12), max(sb.mean(), 1e-12)
    return robust(tb / a + sb / b, tx / a + sx / b)


def one_host(name: str) -> tuple[pd.DataFrame, dict]:
    H, S = bd._tables()
    H, S = H[H.host == name], S[S.host == name]
    S = pd.concat([S[S.kind.isin(bd.NULLS)], S[~S.kind.isin(bd.NULLS)]])          # the null twin sets the models
    h = next(H.itertuples())
    raw, out, basis, fits, err = bc.load_host(h), {}, None, {}, {"host": name}
    anchor = int(np.floor((h.t0 - bb.ANCHOR_D * DAY) / DAY))
    for s in S.itertuples():
        tb, y = bd._series(h, s, raw, "1h")
        steps, rows = np.round(tb / 3600).astype(np.int64), bd._span(tb, h, s)
        bank = np.where(bb._bank_mask(tb, anchor, BANK))[0]
        bank = bank[bank >= 2 * D]
        first = basis is None
        if first:
            mu, sd = y[bank].mean(), y[bank].std() or 1.0
        y = (y - mu) / sd
        E = lambda i, y=y: delay_matrix(y, D, i)  # noqa: E731
        B, X = E(bank), E(rows)
        if first:
            m, q = B.mean(0), B.std(0)
            q[q == 0] = 1.0
            basis = np.linalg.eigh(((B - m) / q).T @ ((B - m) / q))[1][:, ::-1][:, :5]
            ols = {g: np.linalg.lstsq(E(bank - g), y[bank], rcond=None)[0] for g in (1, 24)}
            for r in RANKS:
                f = fit_dmd(B, steps[bank], "bop", 5, r)
                if f is not None:
                    u, w, _ = np.linalg.svd(np.hstack([f.modes.real, f.modes.imag]), full_matrices=False)
                    fits[r] = f, u[:, w > w[0] * 1e-6][:, : len(f.rates)]
        Bz, Xz = (B - m) / q, (X - m) / q

        def add(n, z, kinds):
            out.setdefault(n, {})[s.sid] = (tb[rows], increments(z, kinds))

        def last(g, coef):
            return (y[rows] - E(rows - g) @ coef) / bd._scale(y[bank] - E(bank - g) @ coef)
        add(PCA, window_score(Bz, Xz, basis), ("pos",))
        rb, rx = ((Z - Z @ basis @ basis.T)[:, -1] for Z in (Bz, Xz))
        add("PCA rank 5, last value", rx / bd._scale(rb), SIGNED)
        for g in (1, 24):
            add(f"OLS, {g} h ahead, last value", last(g, ols[g]), SIGNED)
        for r in RANKS:
            t = f"DMD up to {r} modes"
            if r not in fits:                                                     # constant bank: no model, no alarm
                for n in ("whole window", "24 h ahead, whole window", "1 h ahead, last value", "24 h ahead, last value"):
                    add(f"{t}, {n}", np.zeros(len(rows)), ("pos",))
                continue
            f, V = fits[r]
            add(f"{t}, whole window", window_score(Bz, Xz, V), ("pos",))
            A = np.array([f.predictor(24, j) for j in range(D)])
            eb, ex = (((E(i) - E(i - 24) @ A.T) ** 2).sum(1) for i in (bank, rows))
            add(f"{t}, 24 h ahead, whole window", robust(eb, ex), ("pos",))
            for g in (1, 24):
                add(f"{t}, {g} h ahead, last value", last(g, f.predictor(g)), SIGNED)
        if first and 20 in fits:
            rms = lambda v: float(np.sqrt(np.mean(v**2)))  # noqa: E731
            err["modes"] = len(fits[20][0].rates)
            for g in (1, 24):
                err[f"DMD / OLS error, {g} h"] = rms(y[rows] - E(rows - g) @ fits[20][0].predictor(g)) / rms(y[rows] - E(rows - g) @ ols[g])
    frames = []
    for n, x in out.items():
        bc.detector_streams = lambda det, H_, S_, x=x: x
        r = bc.score_detector({"name": n}, H, S)
        frames += [pd.DataFrame(r[0]).assign(window="calib"), pd.DataFrame(r[1]).assign(window="monitor")]
    return pd.concat(frames), err


def run(workers: int) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as ex:
        R = list(ex.map(one_host, bd._tables()[0].host))
    pd.concat([r[0] for r in R], ignore_index=True).to_parquet(RAW / "alarms.parquet")
    pd.DataFrame([r[1] for r in R]).to_parquet(RAW / "errors.parquet")


def report() -> None:
    H, S = bd._tables()
    A = pd.concat([pd.read_parquet(RAW / "alarms.parquet"), pd.read_parquet(bb.BRAW / "base-pca-fixed26__1h.parquet")], ignore_index=True)
    b = A[(A.window == "calib") & (A.alarms == 0)].groupby(["detector", "host"]).j.min().rename("base").reset_index()
    M = A[A.window == "monitor"].merge(b, on=["detector", "host"])
    M["kk"] = M.j - M.base
    M = M[M.kk.between(0, bc.K_MAX)]
    op = bc.operating_points(M, S, H).query("target == '1/30d'").set_index("detector")
    inj = S[~S.kind.isin(bd.NULLS)].copy()
    split, W = inj.host.map(H.set_index("host").split), pd.read_parquet(bc.OUT / "wander.parquet")
    big = (inj.groupby("kind").mag.transform("max") == inj.mag) & inj.host.isin(W.host[W.wander_sigma <= 1])
    det, rows = {}, []
    for n, m in M[M.detector.isin(op.index)].groupby("detector"):
        m = m[m.kk == op.k[n]]
        t, twin = inj.sid.map(m.set_index("sid").delay_s), inj.host.map(m[m.kind == "null"].set_index("host").delay_s)
        d = det[n] = t.notna() & ~(t >= twin)
        cell = lambda k: d[k].groupby([inj.kind[k], inj.mag[k]]).mean().mean()  # noqa: E731
        rows.append({"detector": n, **{c: d[big & inj.kind.isin(k)].mean() for c, k in (("large", ["level", "ramp"]), ("shape", ["amplitude", "period", "phase"]),
                                                                                       ("variance", ["variance"]))},
                     "mean (all)": cell(split != ""), "mean (test hosts)": cell(split == "test"), "FA test": op.fa_test[n]})
    hosts = np.array(sorted(inj.host.unique()))
    i = np.random.default_rng(0).integers(0, len(hosts), (4000, len(hosts)))

    def diff(a, c):
        v = (det[a].astype(float) - det[c].astype(float)).groupby(inj.host).mean().loc[hosts].to_numpy()
        lo, hi = np.percentile(v[i].mean(1), [2.5, 97.5])
        return {"detector": a, "minus": c, "difference (95 % CI, bootstrap over hosts)": f"{v.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"}
    d5, d20 = (f"DMD up to {r} modes" for r in RANKS)
    pairs = [(f"{d}, whole window", PCA) for d in (d5, d20)] + [(f"{d}, whole window", f"{d}, 24 h ahead, last value") for d in (d5, d20)] + \
        [(f"{d20}, 24 h ahead, whole window", PCA), ("PCA rank 5, last value", PCA), (f"{d20}, 24 h ahead, last value", "OLS, 24 h ahead, last value")]
    F = pd.read_parquet(RAW / "errors.parquet").drop(columns="host").quantile([0.25, 0.5, 0.75]).round(2).rename_axis("quantile over hosts").reset_index()
    txt = ["# E4: DMD and PCA with the same score\n\n" + __doc__.split("\n\n    python")[0] + "\n",
           "`base-pca-fixed26:1h` is the published PCA: the first check is that ours gives the same numbers.\n",
           bc.md(pd.DataFrame(rows).sort_values("mean (all)", ascending=False).round(3), index=False), "\n## Paired differences\n",
           bc.md(pd.DataFrame([diff(*p) for p in pairs]), index=False), "\n## Forecast error of DMD (up to 20 modes) on data without injected change\n", bc.md(F, index=False), ""]
    (OUT / "tables.md").write_text("\n".join(txt))
    print("\n".join(txt[2:]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "report"))
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    run(a.workers) if a.cmd == "run" else report()
