"""The unattended monitor (src/tsbench/monitor.py) over the whole of Mission 2, exactly as it would run: day by day, 47 channels, 3.5 years.

    prepare  daily noise of every channel (needs the grid of `bench_patterns.py prepare` and the hourly means of `bench_change_slow.py`)
    run      1. the real telemetry   2. the same drifts as in REPORT.md 7.12, injected one channel at a time in the running system
    report   results/monitor/{tables.md,incidents.parquet,cards.md}

Parts of the system that are compared, all with the same thresholds (chosen before this experiment): the trends alone, and with the fixed
reference, the refitted one or both (the configuration that was proposed). Labels are used only to evaluate.

    python scripts/run_monitor.py prepare | run | report [--workers 6]
"""
from __future__ import annotations

import argparse
import copy
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import bench_patterns as bp  # noqa: E402  (sets one BLAS thread per process)
from tsbench.changepoint import K_ALLOW  # noqa: E402
from tsbench.monitor import Channel, Config, incidents, kendall  # noqa: E402

OUT = ROOT / "results/monitor"
RAW = OUT / "raw"
SLOW = ROOT / "results/change/slow"
DAY, POST = 86400, 60
ORIGIN = pd.Timestamp("2000-01-01").timestamp()
SLOPES, GROWTH = (0.02, 0.05, 0.1), (0.01, 0.02, 0.04)
SYSTEMS = {"trends only": ("level", "noise"), "trends + fixed reference": ("level", "noise", "fixed"),
           "trends + refitted reference": ("level", "noise", "refit"), "all (proposed)": ("level", "noise", "fixed", "refit")}


def _noise(ch: str) -> tuple[str, np.ndarray]:
    from tsbench.athmos import features
    x = np.load(bp.RAW / "grid" / f"{ch}.npz")["raw"].astype(float)
    e, F = features(x, 90, 30)
    v = pd.Series(F[:, 26]).groupby((e - 1) // 1440).median()
    return ch, v.reindex(range(len(x) // 1440)).ffill().bfill().to_numpy()   # bfill only touches a mission start without data


def prepare(workers: int) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        np.savez(RAW / "noise.npz", **dict(ex.map(_noise, channels())))


def channels() -> list[str]:
    return [str(c) for c in np.load(SLOW / "raw/hourly.npz")["chans"]]


def series(ch: str) -> tuple[np.ndarray, np.ndarray]:
    z = np.load(SLOW / "raw/hourly.npz")
    y = z["X"][:, [str(c) for c in z["chans"]].index(ch)]
    assert z["tb"][0] == ORIGIN + 3600
    y = pd.Series(y).bfill().to_numpy()
    n = len(y) // 24
    return y[: n * 24].reshape(n, 24), np.load(RAW / "noise.npz")[ch][:n]


def one_channel(ch: str) -> tuple:
    y, noise = series(ch)
    H = pd.read_parquet(SLOW / "hosts.parquet")
    H = H[H.channel == ch]
    start = {int((h.t0 - ORIGIN) // DAY): h for h in H.itertuples()}
    c, alarms, checks, tests = Channel(), [], [], []
    for d in range(len(y)):
        if d in start:
            h = start[d]
            mu, k = y[d - 28: d].mean(), np.arange(POST)
            t = (np.arange(POST * 24) + 1).reshape(POST, 24) / 24
            Y, N = y[d: d + POST], noise[d: d + POST]
            S = [("ramp", m, s, Y + s * m * h.sigma * t, N) for m in SLOPES for s in (1, -1)]
            S += [("growth", g, 1, mu + (Y - mu) * (1 + g * t), N * (1 + g * (k + 1))) for g in GROWTH]
            for kind, mag, sign, a, b in S:
                q = copy.deepcopy(c)
                got = [r for i in range(len(a)) for r in q.step(a[i], b[i])]
                tests.append({"host": h.host, "channel": ch, "split": h.split, "kind": kind, "mag": mag, "sign": sign, "t0": d, "alarms": got})
        alarms += [{"channel": ch, **a} for a in c.step(y[d], noise[d])]
        if d > Config().live and (d - Config().live) % 30 == 0:
            checks.append({"channel": ch, "day": d, "result": c.self_check()})
    info = {"channel": ch, "fast": c.kind or "none", "level": c.trend["level"].limit is not None, "noise": c.trend["noise"].limit is not None,
            "level limit": c.trend["level"].limit}
    return alarms, checks, tests, info


def run(workers: int) -> None:
    A, C, T, info = [], [], [], []
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        for n, (a, c, t, i) in enumerate(ex.map(one_channel, channels()), 1):
            A, C, T, info = A + a, C + c, T + t, info + [i]
            print(f"[{n}/47] {i['channel']}: {len(a)} alarms", flush=True)
    pd.DataFrame(A).to_parquet(RAW / "alarms.parquet")
    pd.DataFrame(C).to_parquet(RAW / "checks.parquet")
    pd.DataFrame(info).to_parquet(RAW / "channels.parquet")
    pd.to_pickle(T, RAW / "tests.pkl")


# ---------------------------------------------------------------- evaluation

def reachable(days: int = POST) -> float:
    """Largest CUSUM that a perfect trend can reach in `days` days after a flat past: a channel with a higher threshold cannot see it."""
    x, n = np.r_[np.zeros(Config().trend_days), np.arange(1, days + 1)], Config().trend_days
    return float(sum(max(kendall(x[i - n: i]) - K_ALLOW, 0) for i in range(n + 1, len(x) + 1)))


def opened_with(I: list[dict], ch: str, lo: int, hi: int) -> float | None:
    """First hour in (lo, hi] at which an incident includes the channel."""
    t = [max(i["opened"], min(a["hour"] for a in i["alarms"] if a["channel"] == ch)) for i in I if ch in i["channels"]]
    t = [v for v in t if lo < v <= hi]
    return min(t) if t else None


def evaluate_system(parts: tuple, A: list[dict], T: list[dict], ev: pd.DataFrame, days: int) -> tuple[dict, list[dict], pd.DataFrame]:
    live, A = Config().live, [a for a in A if a["detector"] in parts]
    I, months = incidents(A), (days - live) / 30
    test = {t["channel"] for t in T if t["split"] == "test"}
    s, e = (ev.start.to_numpy() - ORIGIN) / 3600, (ev.end.to_numpy() - ORIGIN) / 3600
    an = (ev.Category == "anomaly").to_numpy() & (s > live * 24)
    op = np.sort([i["opened"] for i in I])

    def found(shift):                                       # an incident opens between the start of the anomaly and a day after its end
        a = live * 24 + (s[an] - live * 24 + shift) % ((days - live) * 24)
        return (np.searchsorted(op, a + (e - s)[an] + 24, "right") > np.searchsorted(op, a)).mean()
    rng = np.random.default_rng(0)
    is_open = np.zeros(days * 24 + 24 * 8, bool)
    for i in I:
        is_open[i["opened"]: i["last"] + 7 * 24] = True
    near = np.array([((s < i["opened"] + 1) & (e + 24 > i["opened"])).any() for i in I])
    rows = []
    for t in T:                                             # strict: the same channel is silent in those 60 days without the change
        lo, hi, ch = t["t0"] * 24, (t["t0"] + POST) * 24, t["channel"]
        null = [a for a in A if a["channel"] == ch and lo < a["hour"] <= hi]
        got = [a for a in t["alarms"] if a["detector"] in parts]
        r = {k: t[k] for k in ("host", "channel", "split", "kind", "mag")}
        r |= {"hit": bool(got) and not null, "day": (got[0]["hour"] - lo) / 24 if got else np.nan}
        near_a = [a for a in A if lo - 24 * 30 < a["hour"] <= hi and not (a["channel"] == ch and a["hour"] > lo)]
        J = incidents(near_a + [{"channel": ch, **a} for a in got])
        when = opened_with(J, ch, lo, hi)
        r |= {"incident": when is not None and opened_with(I, ch, lo, hi) is None, "incident day": (when - lo) / 24 if when else np.nan}
        rows.append(r)
    R = pd.DataFrame(rows)
    q = R[R.split == "test"]
    row = {"alarms / 30 d per channel, test": sum(a["channel"] in test for a in A) / len(test) / months, "incidents / 30 d": len(I) / months,
           "share of time with an open incident": is_open[live * 24: days * 24].mean(),
           "incidents near a labelled event": near.mean(), "anomalies found": f"{found(0):.2f} of {an.sum()}",
           "same, at random dates": np.mean([found(v) for v in rng.uniform(0, days * 24, 300)])}
    for kind, lab in (("ramp", "drift"), ("growth", "growing noise")):
        g = q[q.kind == kind]
        row |= {f"{lab}: alarm": g.hit.mean(), f"{lab}: incident": g.incident.mean(), f"{lab}: median day of the incident": g[g.incident]["incident day"].median()}
    return row, I, R


def bootstrap(a: pd.DataFrame, b: pd.DataFrame, col: str) -> str:
    """Difference on test channels, 95 % interval over channels."""
    def w(r):
        return r[r.split == "test"].groupby("channel")[col].agg(["sum", "size"]).to_numpy(float)
    x, y = w(a), w(b)
    i = np.random.default_rng(0).integers(len(x), size=(4000, len(x)))
    d = x[i, 0].sum(1) / x[i, 1].sum(1) - y[i, 0].sum(1) / y[i, 1].sum(1)
    return f"{x[:, 0].sum() / x[:, 1].sum() - y[:, 0].sum() / y[:, 1].sum():+.2f} [{np.quantile(d, 0.025):+.2f}, {np.quantile(d, 0.975):+.2f}]"


# ---------------------------------------------------------------- what is written for each incident

def stamp(h: float) -> str:
    return f"{pd.Timestamp(ORIGIN + 3600 * h, unit='s'):%Y-%m-%d %H:%M}"


def shift_vectors(I: list[dict]) -> np.ndarray:
    """(n, 47) level of the last 24 h against the 28 days before, in robust units, compressed: which channels moved."""
    X = np.stack([series(c)[0].ravel() for c in channels()], 1)
    V = []
    for i in I:
        p, w = X[i["opened"] - 29 * 24: i["opened"] - 24], X[i["opened"] - 24: i["opened"]]
        med = np.median(p, 0)
        mad = 1.4826 * np.median(np.abs(p - med), 0)
        V.append(np.arcsinh((np.median(w, 0) - med) / np.where(mad > 0, mad, np.where(p.std(0) > 0, p.std(0), np.inf))))
    return np.array(V)


WORDS = {("level", "up"): "level rising for weeks", ("level", "down"): "level falling for weeks", ("noise", "up"): "getting noisier for weeks",
         ("noise", "down"): "getting quieter for weeks"}


def card(n: int, I: list[dict], S: np.ndarray, checks: pd.DataFrame) -> str:
    """Written when the incident opens, with what was known then."""
    i, t = I[n], I[n]["opened"]
    A = [a for a in i["alarms"] if a["hour"] <= t]
    sub = pd.read_csv(ROOT / "data/raw/ESA-Mission2/channels.csv").set_index("Channel").Subsystem.str.replace("_", " ")
    chans = list(dict.fromkeys(a["channel"] for a in A))
    L = [f"### Incident {n + 1}, opened {stamp(t)}\n", f"**Subsystems:** {', '.join(sub[chans].value_counts().index)}\n", "**What changed**"]
    for ch in sorted(chans, key=lambda c: list(sub[chans].value_counts().index).index(sub[c])):
        g = [a for a in A if a["channel"] == ch]
        what = dict.fromkeys(WORDS.get((a["detector"], a["branch"]), "daily behaviour unlike the " + (
            "original reference" if a["detector"] == "fixed" else "reference of two months ago")) for a in g)
        L.append(f"- {ch} ({sub[ch]}): {', '.join(what)}; estimated start {stamp(min(a['since'] for a in g))}")
    fast = [a["hour"] for a in A if a["detector"] in ("fixed", "refit")]
    if fast:
        sp = bp.C_.surprise(bp.telecommands(), np.array([ORIGIN + 3600 * fast[-1]]), 3600.0)[0]
        names = [n_ for n_, v in zip(bp.telecommands(), sp) if v > 0]
        L.append("\n**Commanded in that hour, unusual at that time of day:** " + (", ".join(names[:5]) + " (possible operation; not silenced)" if names else "nothing"))
    past = [j for j in np.argsort(-S[n]) if I[j]["last"] < t][:3]
    L.append("\n**Most similar earlier incidents** (nobody reviewed them, and similarity does not rule out a fault): " + (
        "; ".join(f"{stamp(I[j]['opened'])}, {S[n, j]:.2f}, lasted {(I[j]['last'] - I[j]['opened']) / 24:.0f} d" for j in past) or "none"))
    q = checks[(checks.day * 24 <= t) & checks.channel.isin(i["channels"])].groupby("channel").result.last()
    if (q == "blind").any():
        L.append("\n**Limits:** a slow drift would not be seen now in " + ", ".join(q.index[q == "blind"]))
    return "\n".join(L) + "\n"


def report() -> None:
    from bench_change import md
    A, C = pd.read_parquet(RAW / "alarms.parquet"), pd.read_parquet(RAW / "checks.parquet")
    T, info = pd.read_pickle(RAW / "tests.pkl"), pd.read_parquet(RAW / "channels.parquet")
    ev, days, rows, keep = bp.episodes(), len(series(channels()[0])[0]), [], {}
    AA = A.to_dict("records")
    for name, parts in SYSTEMS.items():
        r, I, R = evaluate_system(parts, AA, T, ev, days)
        rows.append({"system": name} | r)
        keep[name] = I, R
    K = pd.DataFrame(rows).set_index("system")
    K = K.map(lambda v: f"{v:.2f}" if isinstance(v, float) else v).T.reset_index(names="")
    I, R = keep["all (proposed)"]
    ref = keep["trends only"][1]
    D = pd.DataFrame([{"system": n, **{f"{lab}, incident": bootstrap(r[r.kind == k], ref[ref.kind == k], "incident") for k, lab in
                                       (("ramp", "drift"), ("growth", "growing noise"))}} for n, (_, r) in keep.items() if n != "trends only"])
    by = R[R.split == "test"].groupby(["kind", "mag"])[["hit", "incident"]].mean().round(2).reset_index()
    live = Config().live
    rate = A.groupby("detector").size().div(47 * (days - live) / 30).round(2).rename("alarms / 30 d per channel").reset_index()
    year = pd.Series([stamp(i["opened"])[:4] for i in I]).value_counts().sort_index().rename_axis("year").rename("incidents").reset_index()
    ch = pd.DataFrame([{"PCA": (info.fast == "pca").sum(), "profile instead": (info.fast == "profile").sum(), "no fast detector": (info.fast == "none").sum(),
                        "level trend muted": (~info.level).sum(), "noise trend muted": (~info.noise).sum(),
                        f"level threshold out of reach of any drift in {POST} days": (info["level limit"] > reachable()).sum()}])
    chk = C.result.value_counts(normalize=True).round(2).rename_axis("monthly self-check").rename("share").reset_index()
    pd.DataFrame([{"opened": stamp(i["opened"]), "last alarm": stamp(i["last"]), "channels": sorted(i["channels"]), "alarms": len(i["alarms"])} for i in I]
                 ).to_parquet(OUT / "incidents.parquet")
    (OUT / "tables.md").write_text("# Unattended monitor on the whole of Mission 2\n\n" + "\n\n".join(f"## {h}\n\n{md(x, index=False)}" for h, x in (
        ("Systems (changes: test channels, strict rule, 60 days)", K), ("Difference with the trends alone, test channels, 95 % interval", D),
        ("Proposed system by size of the change", by), ("Alarms by detector", rate), ("Incidents by year, proposed system", year), ("Channels", ch),
        ("Self-check", chk))) + "\n")
    V = shift_vectors(I)
    S = bp.similarity(V, np.ones((len(I), len(I)), bool))
    pick = sorted(np.random.default_rng(0).permutation(len(I))[:6])
    (OUT / "cards.md").write_text("# Incident cards: six drawn at random\n\n" + "\n".join(card(n, I, S, C) for n in pick))
    print((OUT / "tables.md").read_text(), (OUT / "cards.md").read_text())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("prepare", "run", "report"))
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    {"prepare": lambda: prepare(a.workers), "run": lambda: run(a.workers), "report": report}[a.cmd]()
