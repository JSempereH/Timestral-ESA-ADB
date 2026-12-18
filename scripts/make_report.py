#!/usr/bin/env python3
"""Figures + markdown tables from results/ (resources, E1 forecast, E2 anomaly).

Usage: python scripts/make_report.py   -> results/figures/*.png, results/tables.md
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import polars as pl  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)

SIZES = ["5M", "28M", "123M", "209M"]
COL = {"5M": "#257de0", "28M": "#f47230", "123M": "#00b894", "209M": "#f2a600"}
NAIVE, CLIMA = "#555555", "#9c9c9c"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "lines.linewidth": 2, "lines.markersize": 6, "figure.dpi": 130, "savefig.bbox": "tight",
})

md: list[str] = []


def table(df: pd.DataFrame, title: str, floatfmt: str = "{:.3f}") -> None:
    md.append(f"\n### {title}\n")
    cols = list(df.columns)
    md.append("| " + " | ".join(map(str, cols)) + " |")
    md.append("|" + "---|" * len(cols))
    for _, r in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) and np.isfinite(v) else
                 ("" if isinstance(v, float) and not np.isfinite(v) else str(v)) for v in r]
        md.append("| " + " | ".join(cells) + " |")


def end_label(ax, x, y, text, color=INK):
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=color)


# ====================================================================== resources


def resources() -> None:
    p = RES / "resources.jsonl"
    if not p.exists():
        return
    rows = [json.loads(line) for line in open(p)]
    chk = RES / "resources_check.jsonl"
    if chk.exists():  # idle re-measurements replace contaminated ones
        rows += [dict(json.loads(line), recheck=True) for line in open(chk)]
    load = pd.DataFrame([r for r in rows if r["kind"] == "load"]).drop_duplicates("model", keep="last")
    calls = pd.DataFrame([r for r in rows if r["kind"] == "call" and r.get("status") == "ok"])
    calls = calls.drop_duplicates(["model", "sweep", "ctx", "batch", "horizon", "sym", "threads"], keep="last")

    load = load[load.model.isin(SIZES + ["naive-empirical"])]
    t = load[["model", "n_params", "import_s", "load_s", "rss_after_load_mb", "load_peak_rss_mb"]].copy()
    t["n_params"] = (t.n_params / 1e6).round(1)
    table(t.rename(columns={"n_params": "params (M)", "rss_after_load_mb": "RSS after load (MB)",
                            "load_peak_rss_mb": "peak RSS during load (MB)"}), "Model loading (fresh process)",
          "{:.1f}")

    m = calls[calls.sweep == "ctx_x_batch"]
    best = m.loc[m.groupby(["model", "ctx"]).ms_per_series.idxmin()]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    for s in SIZES:
        d = best[best.model == s].sort_values("ctx")
        ax.plot(d.ctx, d.ms_per_series / 1000, "o-", color=COL[s])
        end_label(ax, d.ctx.iloc[-1], d.ms_per_series.iloc[-1] / 1000, f"Timestral-{s}")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([512, 2048, 8192, 32768], ["512", "2048", "8192", "32768"])
    ax.minorticks_off()
    ax.set_xlabel("context length (steps)")
    ax.set_ylabel("seconds per series (best batch)")
    ax.set_title("CPU latency per forecast (H=128, 4 threads)")
    ax.set_xlim(right=ax.get_xlim()[1] * 4)
    ax = axes[1]
    pk = m[(m.ctx == 32768) & (m.batch == 1)].set_index("model").peak_rss_mb.reindex(SIZES)
    lo = m[(m.ctx == 2048) & (m.batch == 8)].set_index("model").peak_rss_mb.reindex(SIZES)
    ax.bar(np.arange(4) - 0.2, lo / 1024, 0.38, color="#84b9f3", label="ctx 2048, batch 8")
    ax.bar(np.arange(4) + 0.2, pk / 1024, 0.38, color="#1b64be", label="ctx 32768, batch 1")
    for i, (a, b) in enumerate(zip(lo, pk)):
        ax.annotate(f"{a/1024:.2f}", (i - 0.2, a / 1024), ha="center", va="bottom", fontsize=8, color=INK2)
        ax.annotate(f"{b/1024:.2f}", (i + 0.2, b / 1024), ha="center", va="bottom", fontsize=8, color=INK2)
    ax.set_xticks(range(4), SIZES)
    ax.set_xlabel("Timestral variant")
    ax.set_ylabel("peak process RSS (GB)")
    ax.set_title("Memory footprint")
    ax.legend(frameon=False)
    fig.savefig(FIG / "resources.png")
    plt.close(fig)

    pv = m.pivot_table(index=["ctx", "batch"], columns="model", values="ms_per_series")[SIZES].reset_index()
    table(pv, "Milliseconds per series forecast (H=128, symmetric averaging, 4 threads)", "{:.0f}")
    pv = m.pivot_table(index=["ctx", "batch"], columns="model", values="peak_rss_mb")[SIZES].reset_index()
    table(pv, "Peak RSS (MB) during the call", "{:.0f}")
    for sw, idx in (("horizon", "horizon"), ("nosym", "ctx"), ("threads", "threads")):
        d = calls[calls.sweep == sw]
        if sw == "nosym":
            base = m[m.batch.isin([1, 8]) & m.ctx.isin([2048, 8192])]
            d = pd.concat([base.assign(sym=True), d])
            pv = d.pivot_table(index=["ctx", "batch", "sym"], columns="model", values="latency_median_s")
        else:
            ref = m[(m.ctx == 2048) & (m.batch == 8)]
            d = pd.concat([ref, d]) if sw in ("horizon", "threads") else d
            pv = d.pivot_table(index=idx, columns="model", values="latency_median_s")
        pv = pv[[c for c in SIZES if c in pv.columns]].reset_index()
        for col in ("ctx", "batch", "horizon", "threads"):
            if col in pv.columns:
                pv[col] = pv[col].astype(int)
        table(pv,
              f"Latency (s per call), sweep: {sw} (ctx 2048, batch 8 unless shown)", "{:.2f}")
    cu = m.groupby("model").cpu_util.median().reindex(SIZES)
    md.append("\nMedian CPU utilisation during calls (cores busy): " +
              ", ".join(f"{k} {v:.1f}" for k, v in cu.items()))


# ====================================================================== E1


def forecast() -> None:
    p = RES / "forecast" / "scores_long.parquet"
    if not p.exists():
        return
    df = pl.read_parquet(p).to_pandas()
    runs = pd.DataFrame([json.loads(line) for line in open(RES / "forecast" / "runs.jsonl")]).drop_duplicates(
        "name", keep="last").set_index("name")
    leads = ["1-8", "9-32", "33-128", "129-512", "513-1024"]
    naive = df[df.config == "naive-empirical"].set_index(["origin", "lead"])

    def skill(cfg: str, metric: str, lead_sel=None, sub=None) -> float:
        d = df[df.config == cfg].set_index(["origin", "lead"])
        if lead_sel:
            d = d[d.index.get_level_values(1).isin(lead_sel)]
        if sub is not None:
            d = d[d.index.get_level_values(0).isin(sub)]
        n = naive.loc[d.index]
        return 1 - d[metric].sum() / n[metric].sum()

    def win(cfg, metric, lead_sel):
        d = df[(df.config == cfg) & df.lead.isin(lead_sel)].set_index(["origin", "lead"])
        n = naive.loc[d.index]
        return float((d[metric] < n[metric] - 1e-9).mean())

    configs = list(dict.fromkeys(df.config))
    rows = []
    short = ["1-8", "9-32", "33-128"]
    for c in configs:
        d = df[df.config == c]
        r = {"config": c}
        for ld in leads:
            r[f"CRPS skill {ld}"] = skill(c, "ncrps", [ld])
        r["MAE skill 1-128"] = skill(c, "nmae", short)
        r["win-rate 1-128"] = win(c, "ncrps", short)
        r["cov80 (1-128)"] = d[d.lead.isin(short)].cov80.mean()
        r["cov98 (1-128)"] = d[d.lead.isin(short)].cov98.mean()
        r["s/origin"] = runs.loc[c, "s_per_origin"] if c in runs.index else np.nan
        rows.append(r)
    t = pd.DataFrame(rows)
    table(t, "E1 forecast skill vs naive (1 - CRPS_model/CRPS_naive; >0 = better than naive)")

    # by channel family (noisy continuous vs step-like)
    fam = {}
    samp = pl.read_parquet(ROOT / "data/processed/Mission2/sampling.parquet").to_pandas().set_index("channel")
    for ch in df.channel.unique():
        fr = samp.loc[ch, "frac_repeated"]
        fam[ch] = "continuous (<20% repeats)" if fr < 0.2 else ("step-like (20-95%)" if fr < 0.95 else
                                                                 "near-constant (>95% repeats)")
    d0 = df[df.config == "naive-empirical"].drop_duplicates("origin").set_index("origin").channel.map(fam)
    rows = []
    for c in [c for c in configs if c.endswith("ctx2048") or c in ("climatology",)]:
        r = {"config": c}
        for f in sorted(set(fam.values())):
            r[f] = skill(c, "ncrps", short, sub=d0[d0 == f].index)
        rows.append(r)
    table(pd.DataFrame(rows), "E1 CRPS skill (leads 1-128) by channel family")
    md.append("\nOrigins per family: " + ", ".join(f"{k}: {v}" for k, v in d0.value_counts().items()))

    # figure: skill by lead (ctx 2048) + context sweep
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    x = np.arange(len(leads))
    for s in SIZES:
        c = f"timestral-{s}-ctx2048"
        if c in configs:
            y = [skill(c, "ncrps", [ld]) for ld in leads]
            ax.plot(x, y, "o-", color=COL[s], label=f"Timestral-{s}")
    y = np.array([skill("climatology", "ncrps", [ld]) for ld in leads])
    ax.plot(x, np.maximum(y, -0.28), "s--", color=CLIMA, lw=1.5, label="climatology")
    for xi, yi in zip(x, y):
        if yi < -0.28:
            ax.annotate(f"{yi:.2f} ↓", (xi, -0.28), xytext=(6, 0), textcoords="offset points", fontsize=8,
                        color=INK2, va="center")
    ax.set_ylim(-0.3, 0.42)
    ax.legend(frameon=False, fontsize=8, loc="lower right", ncol=2)
    ax.axhline(0, color=NAIVE, lw=1.2)
    ax.annotate("naive (reference)", (0, 0), xytext=(2, 4), textcoords="offset points", fontsize=8, color=INK2)
    ax.set_xticks(x, leads)
    ax.set_xlabel("lead time (steps; 1 step ≈ 15 s)")
    ax.set_ylabel("CRPS skill vs naive")
    ax.set_title("Forecast skill by lead time (context 2048)")
    ax.set_xlim(-0.3, len(leads) - 0.5)
    ax = axes[1]
    for s in SIZES:
        cs = sorted([c for c in configs if c.startswith(f"timestral-{s}-ctx") and c.split("ctx")[1].isdigit()],
                    key=lambda c: int(c.split("ctx")[1]))
        if not cs:
            continue
        xs = [int(c.split("ctx")[1]) for c in cs]
        ys = [skill(c, "ncrps", short) for c in cs]
        ax.plot(xs, ys, "o-", color=COL[s], label=f"Timestral-{s}")
    ax.axhline(0, color=NAIVE, lw=1.2)
    ax.set_xscale("log", base=2)
    ax.set_xticks([128, 512, 2048, 8192, 32768], ["128", "512", "2048", "8192", "32768"])
    ax.minorticks_off()
    ax.set_xlabel("context length (steps)")
    ax.set_ylabel("CRPS skill vs naive, leads 1-128")
    ax.set_title("How much context is needed")
    ax.legend(frameon=False, fontsize=8, loc="center right")
    fig.savefig(FIG / "forecast_skill.png")
    plt.close(fig)


# ====================================================================== E2


def anomaly() -> None:
    p = RES / "anomaly" / "summary.parquet"
    if not p.exists() or not (RES / "anomaly" / "runs.jsonl").exists():
        return
    s = pl.read_parquet(p).to_pandas()
    runs = pd.DataFrame([json.loads(line) for line in open(RES / "anomaly" / "runs.jsonl")]).drop_duplicates(
        "name", keep="last").set_index("name")
    s["s/channel-day"] = s.config.map(runs.s_per_channel_day)
    cols = ["config", "score", "auc_pr_anomaly", "oracle_f05", "oracle_recall", "oracle_fa_day", "recall_at_0.1fa",
            "recall_at_1fa", "recall_at_5fa", "deploy_f05", "deploy_recall", "deploy_fa_day", "deploy_alarm_frac",
            "s/channel-day"]
    a = s[(s.events == "anomaly") & (s.postproc == "merge30m")]
    # best score kind per config chosen on oracle F0.5 is optimistic; report the fixed kind too
    table(a[a.score == "exceed98"][cols].sort_values("oracle_f05", ascending=False),
          "E2 anomalies-only, score = exceed98, alarms merged < 30 min")
    table(a.pivot_table(index="config", columns="score", values="oracle_f05").reset_index(),
          "E2 anomalies-only oracle F0.5 by anomaly-score definition")
    table(s[(s.events == "anomaly") & (s.score == "exceed98")].pivot_table(index="config", columns="postproc",
                                                                           values="oracle_f05").reset_index(),
          "E2 effect of post-processing (exceed98, anomalies only, oracle F0.5)")
    on = a[a.score == "exceed98"].copy()
    oc = ["config"] + [c for k in ("1", "1.5", "2", "3") for c in
                       (f"online_k{k}_f05", f"online_k{k}_recall", f"online_k{k}_fa_day", f"online_k{k}_alarm_frac")
                       if c in on.columns]
    if len(oc) > 1:
        table(on[oc].sort_values(oc[1], ascending=False),
              "E2 L2 production mode: unsupervised online threshold (k x rolling 99.9% of own past scores, 12 h "
              "window, 6 h warm-up), anomalies only, exceed98 + merge30m")
    al = s[(s.events == "all") & (s.postproc == "merge30m") & (s.score == "exceed98")]
    table(al[["config", "auc_pr_all", "oracle_f05", "oracle_recall", "recall_at_1fa", "deploy_f05", "deploy_recall"]]
          .sort_values("oracle_f05", ascending=False), "E2 all annotated events (anomalies + rare nominal events)")

    # figure: quality vs cost (oracle ceiling and production online mode)
    d = a[a.score == "exceed98"].copy()
    label_set = {"naive-empirical": "naive", "climatology": "climatology",
                 "timestral-5M-ctx2048-h128": "5M", "timestral-5M-ctx2048-h1024": "5M H=1024",
                 "timestral-28M-ctx2048-h128": "28M", "timestral-28M-ctx2048-h1024": "28M H=1024",
                 "timestral-5M-ctx8192-h128": "5M ctx 8192",
                 "timestral-123M-ctx2048-h128": "123M", "timestral-209M-nosym-ctx2048-h128": "209M"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for ax, metric, lab in ((axes[0], "oracle_f05", "F0.5, oracle threshold (ceiling)"),
                            (axes[1], "online_k3_f05", "F0.5, online unsupervised threshold (k=3)")):
        pts = []
        for _, r in d.iterrows():
            cost = max(r["s/channel-day"], 0.03)
            c = next((COL[k] for k in SIZES if f"-{k}-" in r.config), NAIVE if "naive" in r.config else CLIMA)
            ax.scatter(cost, r[metric], s=46 if r.config in label_set else 22, color=c, edgecolor="white",
                       linewidth=1.5, zorder=3)
            if r.config in label_set:
                pts.append((r[metric], cost, label_set[r.config]))
        for i, (y, x, txt) in enumerate(sorted(pts)):
            ax.annotate(txt, (x, y), xytext=(6, -9 if i % 2 else 3), textcoords="offset points", fontsize=8,
                        color=INK2)
        ax.set_xscale("log")
        ax.set_xlabel("CPU seconds per channel-day (log)")
        ax.set_ylabel(lab)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", color=COL[k], label=f"Timestral-{k}") for k in SIZES] + [
        Line2D([], [], marker="o", ls="", color=CLIMA, label="climatology"),
        Line2D([], [], marker="o", ls="", color=NAIVE, label="naive")]
    axes[1].legend(handles=handles, frameon=False, fontsize=8, loc="lower right")
    axes[0].set_title("Detection quality vs cost: ceiling")
    axes[1].set_title("Production mode (online, no labels)")
    fig.savefig(FIG / "anomaly_cost_quality.png")
    plt.close(fig)

    # threshold sweeps: recall vs false alarms/day
    sw = pl.read_parquet(RES / "anomaly" / "sweeps.parquet").to_pandas()
    sw = sw[(sw.events == "anomaly") & (sw.postproc == "merge30m") & (sw.score == "exceed98")]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    show = ["naive-empirical", "climatology"] + [f"timestral-{k}-ctx2048-h128" for k in SIZES[:3]] + [
        "timestral-209M-nosym-ctx2048-h128"]
    for c in show:
        q = sw[sw.config == c].sort_values("test_false_alarms_per_day")
        if q.empty:
            continue
        col = next((COL[k] for k in SIZES if f"-{k}-" in c), NAIVE if "naive" in c else CLIMA)
        name = c if c in ("climatology",) else ("naive" if c == "naive-empirical" else "Timestral-" + c.split("-")[1])
        ax.plot(q.test_false_alarms_per_day, q.test_recall, "--" if c == "climatology" else "-", color=col,
                lw=1.8, label=name)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_xscale("log")
    ax.set_xlim(0.02, 30)
    ax.axvline(1, color=AXIS, lw=1)
    ax.set_xlabel("false-alarm segments per channel-day (log)")
    ax.set_ylabel("anomaly events detected (recall)")
    ax.set_title("Recall vs false-alarm budget (anomalies only)")
    fig.savefig(FIG / "anomaly_recall_fa.png")
    plt.close(fig)


# ====================================================================== bootstrap


def bootstrap_forecast(n_boot: int = 2000) -> None:
    """Channel-cluster bootstrap of CRPS skill vs naive (leads 1-128)."""
    p = RES / "forecast" / "scores_long.parquet"
    if not p.exists():
        return
    df = pl.read_parquet(p).filter(pl.col("lead").is_in(["1-8", "9-32", "33-128"])).to_pandas()
    agg = df.groupby(["config", "channel"]).ncrps.sum().unstack("channel")
    if "naive-empirical" not in agg.index:
        return
    nv = agg.loc["naive-empirical"].values
    rng = np.random.default_rng(0)
    idx = rng.integers(0, agg.shape[1], size=(n_boot, agg.shape[1]))
    ref = agg.loc["timestral-5M-ctx2048"].values if "timestral-5M-ctx2048" in agg.index else None
    rows = []
    for c in agg.index:
        v = agg.loc[c].values
        sk = 1 - v[idx].sum(1) / nv[idx].sum(1)
        r = {"config": c, "skill": 1 - v.sum() / nv.sum(), "CI95 low": np.quantile(sk, 0.025),
             "CI95 high": np.quantile(sk, 0.975), "P(skill>0)": float((sk > 0).mean())}
        if ref is not None:
            d = (1 - v[idx].sum(1) / nv[idx].sum(1)) - (1 - ref[idx].sum(1) / nv[idx].sum(1))
            r["P(better than 5M-ctx2048)"] = float((d > 0).mean())
        rows.append(r)
    table(pd.DataFrame(rows), "E1 CRPS skill vs naive, leads 1-128, 95% channel-cluster bootstrap CI (47 channels)")


def bootstrap_anomaly(n_boot: int = 2000) -> None:
    """Cluster bootstrap (anomaly IDs + control episodes) of pooled event-wise metrics, paired vs naive."""
    p = RES / "anomaly" / "per_episode.parquet"
    if not p.exists():
        return
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from tsbench.metrics import pool_event_wise

    pe = pl.read_parquet(p).to_pandas()
    eps = pl.read_parquet(RES / "anomaly" / "episodes.parquet").to_pandas().set_index("episode")
    pe = pe[(pe.events == "anomaly") & ~pe.calib]
    pe["cluster"] = pe.episode.map(lambda k: eps.loc[k, "anomaly_id"] or f"ctrl{k}")
    clusters = np.array(sorted(pe.cluster.unique()))
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(clusters), size=(n_boot, len(clusters)))
    keys = ["n_events", "n_detected", "n_alarms", "n_hits", "n_false_alarms", "nominal_s", "fp_s", "span_s", "alarm_s"]
    rows = []
    for point in sorted(pe.point.unique()):
        res = {}
        for c in pe.config.unique():
            d = pe[(pe.config == c) & (pe.point == point)]
            if d.empty:
                continue
            by = d.groupby("cluster")[keys].sum().reindex(clusters).fillna(0)
            M = by.values
            out = []
            for dr in draws:
                tot = dict(zip(keys, M[dr].sum(0)))
                out.append(pool_event_wise([tot]))
            res[c] = (pool_event_wise([dict(zip(keys, M.sum(0)))]),
                      np.array([o["f05"] for o in out]), np.array([o["recall"] for o in out]))
        if "naive-empirical" not in res:
            continue
        nf, nr = res["naive-empirical"][1], res["naive-empirical"][2]
        cf = res["climatology"][1] if "climatology" in res else None
        for c, (full, f, r) in res.items():
            rows.append({"threshold": point, "config": c, "F0.5": full["f05"],
                         "F0.5 CI95": f"[{np.quantile(f, .025):.3f}, {np.quantile(f, .975):.3f}]",
                         "recall": full["recall"], "recall CI95": f"[{np.quantile(r, .025):.2f}, {np.quantile(r, .975):.2f}]",
                         "FA/day": full["false_alarms_per_day"],
                         "P(F0.5 > naive)": float((f > nf).mean()), "P(recall > naive)": float((r > nr).mean()),
                         "P(F0.5 > climatology)": float((f > cf).mean()) if cf is not None else np.nan})
    if rows:
        table(pd.DataFrame(rows).sort_values(["threshold", "F0.5"], ascending=[True, False]),
              f"E2 anomalies-only, exceed98 + merge30m, test episodes; 95% cluster-bootstrap CI over "
              f"{len(clusters)} clusters (anomaly IDs + control days), paired vs naive")


def main() -> None:
    md.append("# Generated tables\n")
    md.append("## Resources")
    resources()
    md.append("\n## E1 - forecasting")
    forecast()
    bootstrap_forecast()
    md.append("\n## E2 - anomaly detection")
    anomaly()
    bootstrap_anomaly()
    (RES / "tables.md").write_text("\n".join(md) + "\n")
    print(f"wrote {RES/'tables.md'} and figures in {FIG}")


if __name__ == "__main__":
    main()
