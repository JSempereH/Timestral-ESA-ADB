"""How much do the E4 conclusions depend on the split between calibration and test?

Two defects of the original splits, found in an external audit (2026-12-23) and while checking it:
    1. E4 over 7 days: windows were split, not channels, so 7 channels are in both sides (at different dates).
    2. Slow drifts (REPORT.md 7.12): no channel is in both sides, but about half of the test channels have a near-copy (|r| > 0.95) in calibration.

Here the margin of each detector is fitted without the channel that is scored and without its near-copies (`cross-fitted`, 5 folds of whole clusters of
channels), and every window is scored once. Clusters: single linkage on the correlation of the daily changes over the whole mission.

    python scripts/audit_checks.py        # results/change/audit.md
"""
from __future__ import annotations

import functools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_change_athmos as ba  # noqa: E402
import run_monitor as rm  # noqa: E402

bs, bc = ba.bs, ba.bc
FOLDS, TWIN = 5, 0.95


@functools.lru_cache
def clusters() -> dict[str, int]:
    X = np.stack([np.median(rm.series(c)[0], 1) for c in rm.channels()], 1)
    r = np.abs(np.nan_to_num(np.corrcoef(np.diff(X, axis=0).T)))
    d = 1 - (r + r.T) / 2
    np.fill_diagonal(d, 0)
    return dict(zip(rm.channels(), fcluster(linkage(squareform(d, checks=False), "single"), 1 - TWIN, "distance")))


def folds() -> dict[str, int]:
    cl = clusters()
    order = np.random.default_rng(0).permutation(sorted(set(cl.values())))
    f = {c: i % FOLDS for i, c in enumerate(order)}
    return {ch: f[c] for ch, c in cl.items()}


def crossfit(M: pd.DataFrame, H: pd.DataFrame, S: pd.DataFrame, target: float, days: float, strict: bool, limit: float = np.inf) -> tuple[pd.DataFrame, float]:
    """(one row per injected change with `hit`, false alarms per 30 days) of one detector; the margin comes from the other folds."""
    f = H.set_index("host").channel.map(folds())
    M = M.assign(fold=M.host.map(f))
    null, out, fa = M[M.kind == "null"], [], 0
    for k in range(FOLDS):
        hosts = f.index[f == k]
        a = null[null.fold != k].groupby("kk").alarms.sum().reindex(range(bc.K_MAX + 1)).fillna(0) / ((f != k).sum() * days)
        r = S[S.host.isin(hosts) & ~S.kind.isin(["null", "real"])].copy()
        r["hit"] = False
        ok = a.index[a <= target]
        if len(ok):
            m = M[(M.fold == k) & (M.kk == int(ok[0]))]
            fa += m[m.kind == "null"].alarms.sum()
            t, n = r.sid.map(m.set_index("sid").delay_s), r.host.map(m[m.kind == "null"].set_index("host").delay_s)
            r["hit"] = (t.notna() & (n.isna() if strict else ~(t >= n))).to_numpy() & (t <= limit).to_numpy()
        out.append(r)
    R = pd.concat(out)
    R["channel"], R["cluster"] = R.host.map(H.set_index("host").channel), R.host.map(H.set_index("host").channel.map(clusters()))
    return R, 30 * fa / (len(f) * days)


def interval(a: pd.DataFrame, b: pd.DataFrame, n: int = 4000) -> str:
    """Difference in detections, 95 % bootstrap interval over clusters of channels."""
    x, y = (r.groupby("cluster").hit.agg(["sum", "size"]).to_numpy(float) for r in (a, b))
    i = np.random.default_rng(0).integers(len(x), size=(n, len(x)))
    d = x[i, 0].sum(1) / x[i, 1].sum(1) - y[i, 0].sum(1) / y[i, 1].sum(1)
    return f"{a.hit.mean() - b.hit.mean():+.2f} [{np.quantile(d, 0.025):+.2f}, {np.quantile(d, 0.975):+.2f}]"


def slow() -> tuple[pd.DataFrame, dict]:
    H = pd.read_parquet(bs.SOUT / "hosts.parquet")
    A = pd.concat([pd.read_parquet(p) for p in sorted((ba.OUT / "raw").glob("*.parquet"))], ignore_index=True)
    S = pd.concat([ba.scenarios(h) for h in H.host], ignore_index=True)
    b = A[(A.window == "calib") & (A.alarms == 0)].groupby(["detector", "host"]).j.min().rename("base").reset_index()
    M = A[A.window == "monitor"].drop(columns="window").merge(b, on=["detector", "host"])
    M["kk"] = M.j - M.base
    M, rows = M[M.kk.between(0, bc.K_MAX)], []
    for lab, target in bs.TARGETS.items():
        old = ba.operating(M, H, S, target)[0].set_index("detector")
        R = {d: crossfit(M[M.detector == d], H, S, target, ba.POST_D, True) for d in old.index if d != "athmos-365d"}
        ref, base = R["mann-kendall28 (1 h)"][0], R["profile-fixed26"][0]
        for d, (r, fa) in R.items():
            q, g = r[r.kind == "ramp"], r[r.kind == "growth"]
            rows.append({"target": lab, "detector": d, "level, original test": old["level: test"][d], "level, cross-fitted": q.hit.mean(),
                         "minus Mann-Kendall": interval(q, ref[ref.kind == "ramp"]), "growth, original test": old["growth: test"][d],
                         "growth, cross-fitted": g.hit.mean(), "minus profile": interval(g, base[base.kind == "growth"]),
                         "FA/30 d, original test": old["FA/30d test"][d], "FA/30 d, cross-fitted": fa})
    return pd.DataFrame(rows).round(2), {}


def week() -> pd.DataFrame:
    H, S = pd.read_parquet(bc.OUT / "hosts.parquet"), pd.read_parquet(bc.OUT / "scenarios.parquet")
    H = H[H.kind == "synthetic"]
    S, M = S[S.host.isin(H.host)], bc.monitor_table()
    M = M[M.host.isin(H.host)]
    P = pd.concat([pd.read_parquet(p) for p in sorted((bc.OUT / "baselines/raw").glob("base-*.parquet"))], ignore_index=True)
    b = P[(P.window == "calib") & (P.alarms == 0)].groupby(["detector", "host"]).j.min().rename("base").reset_index()
    P = P[(P.window == "monitor") & P.host.isin(H.host)].drop(columns="window").merge(b, on=["detector", "host"])
    P["kk"] = P.j - P.base
    M = pd.concat([M, P[P.kk.between(0, bc.K_MAX)]], ignore_index=True)
    both = set(H[H.split == "calib"].channel) & set(H[H.split == "test"].channel)
    test, clean = H[H.split == "test"], H[(H.split == "test") & ~H.channel.isin(both)]
    names = ["base-pca-fixed26:1h", "base-pca-fixed7:1h", "ref-1h", "ref-5min", "5M-1h-lag:1d", "28M-1h-lag:1d", "28M-1h-lag:7d", "5M-5min:emb", "5M-5min-c512:emb",
             "28M-5min:emb", "5M-1h:res", "clim-1h:res"]
    op, rows, res = bc.operating_points(M, S, H).query("target == '1/30d'").set_index("detector"), [], {}
    for d in [n for n in names if n in op.index]:
        k = int(op.k[d])

        def rate(hosts):
            m = M[(M.detector == d) & (M.kk == k) & M.host.isin(hosts)]
            r = S[S.host.isin(hosts) & (S.kind != "null")]
            t, n = r.sid.map(m.set_index("sid").delay_s), r.host.map(m[m.kind == "null"].set_index("host").delay_s)
            return (t.notna() & ~(t >= n)).mean(), 30 * m[m.kind == "null"].alarms.sum() / (len(hosts) * 7)
        res[d] = crossfit(M[M.detector == d], H, S, 1 / 30, 7, False)
        a, c = rate(test.host), rate(clean.host)
        rows.append({"detector": d, "original test": a[0], "test without the 7 shared channels": c[0], "cross-fitted, all windows": res[d][0].hit.mean(),
                     "minus PCA 26 d": interval(res[d][0], res[names[0]][0]), "FA/30 d, original test": a[1], "without the 7": c[1], "cross-fitted": res[d][1]})
    return pd.DataFrame(rows).round(2)


if __name__ == "__main__":
    cl = clusters()
    H = pd.read_parquet(bs.SOUT / "hosts.parquet").drop_duplicates("channel").set_index("channel").split
    cal = {cl[c] for c in H.index[H == "calib"]}
    n = sum(cl[c] in cal for c in H.index[H == "test"])
    W, Z = week(), slow()[0]
    text = ("# E4: does the split matter?\n\n" + __doc__.split("\n\n    python")[0] + f"\n\n{len(set(cl.values()))} clusters among the {len(cl)} channels. "
            f"{n} of the {(H == 'test').sum()} test channels of the slow drifts share a cluster with a calibration channel.\n\n## Changes over 7 days "
            f"(all injected changes, paired rule, target 1/30 d)\n\n{bc.md(W, index=False)}\n\n## Slow changes over 60 days (strict rule)\n\n{bc.md(Z, index=False)}\n")
    (bc.OUT / "audit.md").write_text(text)
    print(text)
