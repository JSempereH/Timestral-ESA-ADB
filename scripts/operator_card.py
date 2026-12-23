"""The card an operator would get with an alarm of Mission 2: evidence, not a verdict.

    1. where to look first    subsystem, and in it the channels, as operators inspect an anomaly (ESA-ADB, priorities 2a and 2b): channels ranked by their largest jump from the 6 h before, in units of the spread of those 6 h
                              and which of them had been moving for weeks (Mann-Kendall on 28 daily medians)
    2. what was planned       operations of the mission plan (events.csv) at that moment, up to 3 days long, with 10 min of tolerance; and telecommands of the 5 min before that are unusual at that time of day
    3. what it resembles      the three most similar past alarms (which channels move, and how much), and what the review said of them
    4. reading                always "the most similar", never "this has already happened": no similarity threshold gave 90 % correct claims
                              on 2000-2001 (results/patterns/tables.md). It never reassures either: anomalies often resemble nominal or unannotated alarms

The card uses data up to the end of the query window (45 min after the alarm, or its end, at most 6 h). Only past alarms with a label count as
reviewed: ESA-ADB does not say whether anybody looked at the others.
The label of the current alarm is printed apart, only to check the card. The examples are drawn at random within each kind, not chosen by hand.

    python scripts/operator_card.py [--per-kind 2]        # results/patterns/cards.md + figures/cards.png (needs bench_patterns.py prepare)
    python scripts/operator_card.py --alarm 2002-05-14    # first alarm from that moment on, printed
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_patterns as bp  # noqa: E402  (sets one BLAS thread per process)
from bench_patterns import C_, _index, window  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DAY, TREND_D, TOP = 86400, 28, 3
KENDALL_Z = 4.0          # descriptive only: 28 independent days would exceed it about once in 16 000, but real days are not independent


def when(t: float) -> str:
    return f"{pd.Timestamp(t, unit='s'):%Y-%m-%d %H:%M}"


def grids() -> dict[str, np.ndarray]:
    return {str(c): np.load(bp.RAW / "grid" / f"{c}.npz")["raw"].astype(float) for c in bp.Mission(bp.DATA).target_channels}


def jumps(x: np.ndarray, start: float, end: float) -> tuple[float, float, float]:
    """(signed largest departure in units of the spread of the 6 h before, usual value, extreme value)."""
    a, b, m = (int(_index(t)) for t in (start, end, start - 6 * 3600))
    p, w = window(x, m, a), window(x, a, b + 1)
    if not np.isfinite(p).any() or not np.isfinite(w).any():
        return 0.0, np.nan, np.nan
    med = np.nanmedian(p)
    d = w - med
    i = int(np.nanargmax(np.abs(d)))
    unit = np.subtract(*np.nanpercentile(p, (75, 25))) or np.nanstd(p)
    return float(d[i] / unit) if unit else 0.0, float(med), float(w[i])


def slow_trend(x: np.ndarray, start: float) -> float:
    """Mann-Kendall z of the medians of the 28 whole days before the alarm (0 if a day is missing)."""
    d = int(_index(start)) // bp.PER_DAY
    if d < TREND_D:
        return 0.0
    v = np.nanmedian(x[(d - TREND_D) * bp.PER_DAY: d * bp.PER_DAY].reshape(TREND_D, -1), 1)
    if not np.isfinite(v).all():
        return 0.0
    i, j = np.triu_indices(TREND_D, 1)
    return float(np.sign(v[j] - v[i]).sum() / np.sqrt(TREND_D * (TREND_D - 1) * (2 * TREND_D + 5) / 18))


class Memory:
    def __init__(self):
        self.d, self.x = bp.alarm_episodes(), grids()
        d = self.d
        s, e, ev = d.start.to_numpy(float), d.end.to_numpy(float), d.event.to_numpy()
        past = (e[None, :] <= s[:, None]) & ~((ev[None, :] == ev[:, None]) & (ev[:, None] >= 0))
        self.S = bp.similarity(bp.channel_vectors(s, e, 0.0)[0], past)
        self.names = np.array(list(bp.telecommands()))
        info = pd.read_csv(ROOT / "data/raw/ESA-Mission2/channels.csv").set_index("Channel")
        self.subsystem = info.Subsystem.str.replace("_", " ").to_dict()
        p = pd.read_csv(ROOT / "data/raw/ESA-Mission2/events.csv")
        p["a"], p["b"] = ((pd.to_datetime(p[c], utc=True).dt.tz_localize(None) - pd.Timestamp(0)) / pd.Timedelta("1s") for c in ("StartTime", "EndTime"))
        self.plan = p[p.b - p.a <= 3 * DAY]

    def similar(self, i: int) -> list[int]:
        """The most similar past alarms, one per event."""
        out, seen = [], set()
        for j in np.argsort(-np.nan_to_num(self.S[i], nan=-1.0), kind="stable"):
            if not np.isfinite(self.S[i, j]) or len(out) == TOP:
                break
            v = int(self.d.event[j])
            if v < 0 or v not in seen:
                out.append(int(j))
                seen.add(v)
        return out

    def rank(self, i: int) -> tuple[dict, list[str]]:
        r = self.d.iloc[i]
        J = {c: jumps(x, r.start, r.end) for c, x in self.x.items()}
        return J, sorted(J, key=lambda c: -abs(J[c][0]))[:TOP]

    def card(self, i: int) -> dict:
        r, (J, first) = self.d.iloc[i], self.rank(i)
        S = C_.surprise(bp.telecommands(), np.array([r.alarm]), 300.0)[0]
        cmd = [str(self.names[k]) for k in np.argsort(-S, kind="stable") if S[k] > 0][:TOP]
        sim, before = self.similar(i), self.d[self.d.end <= r.start]
        plan = self.plan[(self.plan.a - 600 <= r.alarm) & (r.alarm <= self.plan.b + 600)]
        where = list(dict.fromkeys(self.subsystem[c] for c in first))
        L = [f"**Alarm {when(r.alarm)}** (card issued {when(r.end)})", "", f"1. Look first at {where[0]}" + (f" (then {', '.join(where[1:])})" if where[1:] else "") + ":"]
        for c in first:
            z, usual, ext = J[c]
            t = slow_trend(self.x[c], r.start)
            slow = f"; it had been drifting {'up' if t > 0 else 'down'} for weeks" if abs(t) > KENDALL_Z else ""
            L.append(f"   - {c} ({self.subsystem[c]}): {'up' if z > 0 else 'down'}, {abs(z):.0f} times the spread of the previous 6 h ({usual:.4g} to {ext:.4g}){slow}")
        L.append("2. In the mission plan at that moment: " + ("; ".join(f"{q.Event}, {when(q.a)} to {when(q.b)}" for q in plan.itertuples()) + ". An anomaly can "
                 "also happen during a planned operation." if len(plan) else "nothing."))
        L.append("   Commanded in the 5 min before, unusual at that time of day: " + (", ".join(cmd) + ". It may be an operation "
                 "that is not in the plan." if cmd else "nothing. That does not make it a fault: most unlabelled alarms have none either."))
        L.append("3. Most similar past alarms:")
        for j in sim:
            q, k = self.d.iloc[j], self.d.Class[j]
            after = self.d.alarm[self.d.alarm > q.end]
            # What followed can only be told if it happened before the current alarm.
            nxt = f"next alarm {(after.iloc[0] - q.end) / 3600:.0f} h later" if len(after) and after.iloc[0] < r.start else "no other alarm since"
            what = "no annotation (it may never have been reviewed)" if k == "none" else (
                f"reviewed as {k} ({q.Category}), {before.event[before.Class == k].nunique()} earlier occurrences with an alarm")
            L.append(f"   - {when(q.alarm)}, similarity {self.S[i, j]:.2f}: {what}; {nxt}")
        votes = {str(self.d.Class[j]) for j in sim}
        if not sim:
            read = "no past alarm to compare with."
        elif len(votes) > 1:
            read = "the similar cases do not agree. No known explanation."
        else:
            read = (f"the three most similar {'have no annotation' if votes == {'none'} else 'were all ' + votes.pop()}. This is the most similar known case, not a "
                    "confirmed repetition.")
        if sim and not any(self.d.Category[j] == "anomaly" for j in sim):
            read += " It does not rule out a fault: past anomalies have often resembled nominal or unannotated alarms."
        L.append("4. Reading: " + read)
        return {"text": "\n".join(L), "first": first, "similar": sim}


def examples(M: Memory, n: int) -> list[tuple[str, int]]:
    d, rng = M.d, np.random.default_rng(0)
    f = d[(d.event >= 0) & d.test].drop_duplicates("event")
    f = f.assign(hit=[bool(s) and d.Class[s[0]] == c for s, c in zip((M.similar(i) for i in f.index), f.Class)])
    sets = {"seen before, first match right": f[f.seen & f.hit], "seen before, first match wrong": f[f.seen & ~f.hit],
            "first time (nothing to find)": f[~f.seen], "anomaly": f[f.Category == "anomaly"], "unlabelled alarm": d[(d.event < 0) & d.test]}
    return [(k, int(i)) for k, g in sets.items() for i in sorted(rng.permutation(g.index.to_numpy())[:n])]


def figure(M: Memory, picks: list, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    now, past, ink, muted, grid = "#257de0", "#f47230", "#191919", "#666666", "#e1e0d9"
    kinds = list(dict.fromkeys(k for k, _ in picks))
    ncol = max(sum(k == q for k, _ in picks) for q in kinds)
    fig, ax = plt.subplots(len(kinds), ncol, figsize=(5.6 * ncol, 2.35 * len(kinds)), squeeze=False, facecolor="#fcfcfb", layout="constrained")
    for a in ax.flat:
        a.set_axis_off()
    for r, q in enumerate(kinds):
        for c, i in enumerate(i for k, i in picks if k == q):
            a, k = ax[r, c], M.card(i)
            a.set_axis_on()
            a.set_facecolor("#fcfcfb")
            ch = k["first"][0]
            for j, col, lab in [(j, past, "most similar past alarm") for j in k["similar"][:1]] + [(i, now, "this alarm")]:
                e = M.d.iloc[j]
                lo, hi = int(_index(e.alarm - 2 * 3600)), int(_index(e.alarm + 3 * 3600))
                v = window(M.x[ch], lo, hi)
                a.plot((np.arange(len(v)) - 120) / 60, v, color=col, lw=2, label=lab, solid_joinstyle="round")
            a.axvline(0, color=muted, lw=1)
            truth = M.d.Class[i]
            m = M.d.Class[k["similar"][0]] if k["similar"] else "no precedent"
            a.set_title(f"{q}\n{when(M.d.alarm[i])}, {ch}; label {truth}, match {m}", fontsize=9, color=ink, loc="left")
            a.grid(axis="y", color=grid, lw=0.8)
            a.tick_params(colors=muted, labelsize=8, length=0)
            for s in a.spines.values():
                s.set_visible(False)
            if r == len(kinds) - 1:
                a.set_xlabel("hours from the alarm", fontsize=8, color=muted)
    h, lab = ax[0, 0].get_legend_handles_labels()
    fig.legend(h[::-1], lab[::-1], loc="outside upper left", ncol=2, frameon=False, fontsize=9, labelcolor=ink)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alarm")
    ap.add_argument("--per-kind", type=int, default=2)
    a = ap.parse_args()
    M = Memory()
    if a.alarm:
        i = int(np.searchsorted(M.d.alarm.to_numpy(float), pd.Timestamp(a.alarm).timestamp()))
        if i == len(M.d):
            sys.exit("no alarm after that moment")
        print(M.card(i)["text"])
        return
    picks = examples(M, a.per_kind)
    # How often would the similar cases point away from a fault? First alarm of every anomaly of 2000-2003.
    an = M.d[M.d.Category == "anomaly"].drop_duplicates("event").index
    kinds = [[M.d.Category[j] for j in M.similar(i)] for i in an]
    note = (f"First alarm of the {len(an)} anomalies of 2000-2003: the most similar past alarm has no annotation in {sum(k[:1] == ['none'] for k in kinds)}, a "
            f"nominal event in {sum(k[:1] == ['rare event'] for k in kinds)} and an anomaly in {sum(k[:1] == ['anomaly'] for k in kinds)}. None of the three "
            f"most similar is an anomaly in {sum('anomaly' not in k for k in kinds)}.")
    # Does the first channel of the card point at the right subsystem and channel? First alarm of every labelled event.
    from bench_change import md
    ev, S = bp.episodes(), M.subsystem
    f = M.d[M.d.event >= 0].drop_duplicates("event")
    ids = [set(ev.channels.iloc[k]) for k in f.event]
    top = [M.rank(i)[1][0] for i in f.index]
    ok = pd.DataFrame({"kind": f.Category.to_numpy(), "Class": f.Class.to_numpy(), "right subsystem": [S[c] in {S[x] for x in L} for c, L in zip(top, ids)],
                       "right channel": [c in L for c, L in zip(top, ids)]})
    n = pd.Series([s for L in ids for s in {S[x] for x in L}]).value_counts().index[0]
    ok[f"always {n}"] = [n in {S[x] for x in L} for L in ids]
    num = ok.columns[2:]
    where = pd.concat([ok.groupby("kind")[list(num)].mean(), ok.groupby("Class")[list(num)].mean().mean().rename("mean over classes").to_frame().T,
                       ok[list(num)].mean().rename("all").to_frame().T]).round(2).assign(events=[*ok.groupby("kind").size(), ok.Class.nunique(), len(ok)])
    note += "** \n\n" + "Where the first channel of the card points, first alarm of every labelled event:\n\n" + md(where) + "\n\n**The label is used only for this check."
    T = ["# Operator cards: random examples of 2002-2003\n\n" + __doc__.split("\n\n    python")[0].split("\n\n", 1)[1] + f"\n\n**{note}**\n"]
    for k, i in picks:
        r = M.d.iloc[i]
        T.append(f"## {k}\n\n{M.card(i)['text']}\n\n*Label, not shown to the operator: {r.Class} ({r.Category}).*\n")
    (bp.OUT / "cards.md").write_text("\n".join(T))
    figure(M, picks, bp.OUT / "figures/cards.png")
    print("\n".join(T))


if __name__ == "__main__":
    main()
