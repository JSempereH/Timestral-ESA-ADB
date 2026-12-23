"""The detectors of E3 under the official ESA-ADB protocol, and what the mission plan adds.

ESA-ADB (Kotowski et al., 2024, papers/ESA-ADB.pdf) ranks detectors by the priorities of the spacecraft operators: few false alarms and events found, then the
affected subsystems and channels, then one alarm per event, then timing. Its metrics are used here as published (src/tsbench/esa_adb), on its test half of
Mission 2 (from 2001-10-01) and its two channel sets (all 47, and the lightweight 18-28).

    alarms  alarm intervals of every channel, whole mission: the two E3 detectors at k = 2 and 3, and GlobalSTD, which checks our pipeline against the paper
    score   official metrics, all events and anomalies only
    plan    alarms explained by the mission plan (events.csv: operations and their times, from the operators), against the same plan moved to other dates
    report  results/esa_adb/tables.md

GlobalSTD uses the labels of the training half, as in the paper; it is a control, not a candidate. The others never see a label.

    python scripts/bench_esa_adb.py alarms | score | plan | report [--workers 6]
"""
from __future__ import annotations

import argparse
import contextlib
import io
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import run_full_mission as fm  # noqa: E402

OUT = ROOT / "results/esa_adb"
RAW = OUT / "raw"
TEST = pd.Timestamp("2001-10-01").timestamp()
LIGHT = [f"channel_{i}" for i in range(18, 29)]
NAMES = {"climatology": "Climatology", "timestral-5M-ctx2048-h1024": "Timestral 5M H1024"}
DAY, MAX_PLAN, TOL = 86400, 3 * 86400, 600      # plan entries longer than 3 days are mission phases, not operations; 10 min for propagation delays


def one_channel(c: str) -> dict:
    m, out = fm.Mission(fm.DATA), {}
    df = fm.pl.read_parquet(fm.DATA / "channels" / f"{c}.parquet")
    ts, y, lab = fm._times_s(df), df["value"].to_numpy().astype(float), df["label_code"].to_numpy()
    dt, t = float(np.median(np.diff(ts))), ts[fm.CTX_PAD:]
    for name, title in NAMES.items():
        s = fm.pl.read_parquet(fm.RAW / name / f"{c}.parquet")["score"].to_numpy()[fm.CTX_PAD:]
        for k in (2.0, 3.0):
            f = s > fm.online_quantile_threshold(s, t, k=k, warmup_s=fm.WARMUP_S)
            out[f"{title}, k={k:g}"] = fm.alarm_intervals(f, t, dt, merge_gap_s=1800)
    fit = (ts < TEST) & (lab == 0)
    mu, sd = y[fit].mean(), y[fit].std()
    end = np.r_[ts[1:], ts[-1] + dt]                                    # a value holds until the next one (zero-order hold)
    for k in (3, 5):
        p = np.diff(np.r_[0, (np.abs(y - mu) > k * sd).astype(int), 0])
        out[f"GlobalSTD{k} (control)"] = np.stack([ts[p[:-1] == 1], end[np.where(p == -1)[0] - 1]], 1)
    return {"channel": c, "end": float(ts[-1]), "alarms": out, "target": c in m.target_channels}


def alarms(workers: int) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        R = list(ex.map(one_channel, fm.Mission(fm.DATA).target_channels))
    pd.to_pickle(R, RAW / "alarms.pkl")


def stamp(x) -> pd.Series:
    return pd.to_datetime(np.round(np.asarray(x) * 1e6).astype("int64"), unit="us").astype("datetime64[ns]")


def steps(iv: np.ndarray, a: float, b: float) -> np.ndarray:
    """Alarm intervals as the (timestamp, 0/1) list of changes that the official code expects."""
    iv = fm.merge_intervals(np.clip(iv[(iv[:, 1] > a) & (iv[:, 0] < b)], a, b)) if len(iv) else np.zeros((0, 2))
    t = np.r_[a, iv.ravel(), b]
    v = np.r_[0, np.tile([1, 0], len(iv)), 0]
    out = np.empty((len(t), 2), object)
    out[:, 0], out[:, 1] = list(stamp(t)), v
    keep = np.r_[t[1:] > t[:-1], True]                                  # an alarm on the very edge replaces the edge
    return out[keep]


class Rows(pd.DataFrame):
    """Same table with a fast `iterrows`: the official code walks it millions of times. The values it sees are the same."""
    @property
    def _constructor(self):
        return Rows

    def iterrows(self):
        return zip(self.index, self.itertuples(index=False, name=None))


def truth(chans: list[str], b: float) -> pd.DataFrame:
    e = fm.pl.read_parquet(fm.DATA / "events.parquet").to_pandas()
    e = e[e.Channel.isin(chans) & (e.StartTime >= stamp([TEST])[0]) & (e.EndTime <= stamp([b])[0])].copy()
    for c in ("StartTime", "EndTime"):
        e[c] = e[c].astype("datetime64[ns]")
    return Rows(e.reset_index(drop=True))


def one_score(job) -> dict:
    from tsbench.esa_adb import ADTQC, ChannelAwareFScore, ESAScores
    name, subset, only = job
    R = [r for r in pd.read_pickle(RAW / "alarms.pkl") if subset == "full" or r["channel"] in LIGHT]
    chans, b = [r["channel"] for r in R], min(r["end"] for r in R)
    Y, sel = truth(chans, b), {"Category": ["anomaly"]} if only else None
    A = {r["channel"]: r["alarms"][name] for r in R}
    whole = steps(np.concatenate(list(A.values())), TEST, b)
    info = pd.read_csv(ROOT / "data/raw/ESA-Mission2/channels.csv")
    info = info[info.Channel.isin(chans)]
    with contextlib.redirect_stdout(io.StringIO()):                     # the official code prints its intermediate lists
        s = ESAScores(betas=0.5, select_labels=sel).score(Y.drop(columns="Channel"), whole)
        q = ADTQC(select_labels=sel).score(Y.assign(Channel="global"), {"global": whole.copy()})
        c = ChannelAwareFScore(0.5, sel).score(Y, {c: steps(a, TEST, b) for c, a in A.items()},
                                               {k: list(v) for k, v in info.groupby("Subsystem").Channel})
    days = (b - TEST) / DAY
    return {"detector": name, "channels": subset, "events": "anomalies" if only else "all", "n": Y[Y.Category == "anomaly"].ID.nunique() if only else Y.ID.nunique(),
            **s, "ADTQC": q["Total"], "after": q["AfterRate"], **c, "alarms / day": int((whole[:, 1] == 1).sum()) / days}


def score(workers: int) -> None:
    names = list(pd.read_pickle(RAW / "alarms.pkl")[0]["alarms"])
    # GlobalSTD3 raises 64 000 alarms on the full set: the official code would need hours, and the control is covered by the other three cases
    jobs = [(n, s, o) for s in ("light", "full") for o in (False, True) for n in names if not (s == "full" and n.startswith("GlobalSTD3"))]
    done = []
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        for f in as_completed([ex.submit(one_score, j) for j in jobs]):
            done.append(f.result())
            print(f"[{len(done)}/{len(jobs)}] {done[-1]['detector']}, {done[-1]['channels']}, {done[-1]['events']}", flush=True)
            pd.DataFrame(done).to_parquet(RAW / "scores.parquet")


# ---------------------------------------------------------------- mission plan

def mission_plan() -> np.ndarray:
    p = pd.read_csv(ROOT / "data/raw/ESA-Mission2/events.csv")
    iv = np.stack([pd.to_datetime(p[c], utc=True).dt.tz_localize(None).astype("datetime64[ns]").astype("int64") / 1e9 for c in ("StartTime", "EndTime")], 1)
    return iv[iv[:, 1] - iv[:, 0] <= MAX_PLAN]


def starts_in(t: np.ndarray, plan: np.ndarray) -> np.ndarray:
    p = fm.merge_intervals(plan + [-TOL, TOL])
    k = np.searchsorted(p[:, 0], t, "right") - 1
    return (k >= 0) & (t <= p[np.maximum(k, 0), 1])


def touches(a: np.ndarray, iv: np.ndarray) -> np.ndarray:
    if not len(iv):
        return np.zeros(len(a), bool)
    iv = fm.merge_intervals(iv)
    k = np.searchsorted(iv[:, 0], a[:, 1], "right") - 1
    return (k >= 0) & (iv[np.maximum(k, 0), 1] >= a[:, 0])


def plan(n_shift: int = 200) -> None:
    R, P = pd.read_pickle(RAW / "alarms.pkl"), mission_plan()
    e = fm.pl.read_parquet(fm.DATA / "events.parquet").to_pandas()
    for c in ("StartTime", "EndTime"):
        e[c] = e[c].astype("datetime64[ns]").astype("int64") / 1e9
    e["first"] = e.groupby("ID").StartTime.transform("min")
    order = e.drop_duplicates("ID").sort_values("first")
    e["repeat"] = e.ID.isin(order[order.duplicated("Class")].ID)        # not the first event of its class
    T0, T1 = pd.Timestamp("2000-01-01").timestamp(), min(r["end"] for r in R)
    rng, rows = np.random.default_rng(0), []
    shifts = rng.uniform(30 * DAY, T1 - T0 - 30 * DAY, n_shift)
    for half, a, b in (("2000-01 to 2001-09", T0, TEST), ("2001-10 to 2003-06 (test)", TEST, T1)):
        E = e[(e["first"] >= a) & (e["first"] < b)]
        rare, anom = E[E.Category != "anomaly"], E[E.Category == "anomaly"]
        for name in [n for n in R[0]["alarms"] if "control" not in n]:
            Q = []                                                       # one row per alarm
            for r in R:
                v = r["alarms"][name]
                v = v[(v[:, 0] >= a) & (v[:, 0] < b)]
                g = lambda E_: E_[E_.Channel == r["channel"]][["StartTime", "EndTime"]].to_numpy()  # noqa: E731
                Q.append(pd.DataFrame({"channel": r["channel"], "s": v[:, 0], "e": v[:, 1], "rare": touches(v, g(rare)), "anomaly": touches(v, g(anom))}))
            Q = pd.concat(Q, ignore_index=True)
            Q["planned"] = starts_in(Q.s.to_numpy(), P)

            def found(K, E_):                                            # events with an alarm in one of their own channels
                got = set()
                for c, G in E_.groupby("Channel"):
                    v = K[K.channel == c][["s", "e"]].to_numpy()
                    if len(v):
                        got |= set(G.ID[touches(G[["StartTime", "EndTime"]].to_numpy(), v)])
                return len(got)
            other = Q[~Q.rare & ~Q.anomaly]
            moved = [starts_in(T0 + (other.s.to_numpy() - T0 + d) % (T1 - T0), P).mean() for d in shifts]
            kept = Q[~Q.planned]
            days = (b - a) / DAY * len(R)
            rep = rare[rare.repeat]
            rows.append({"period": half, "detector": name, "alarms / channel-day": len(Q) / days, "with the plan": len(kept) / days,
                         "repeated rare events alarmed": found(Q, rep) / rep.ID.nunique(), "with the plan ": found(kept, rep) / rep.ID.nunique(),
                         "alarms with no annotation in the plan": other.planned.mean(), "plan on other dates, mean (95 %)":
                         f"{np.mean(moved):.3f} ({np.quantile(moved, 0.025):.3f}-{np.quantile(moved, 0.975):.3f})",
                         "anomalies found": f"{found(Q, anom)} of {anom.ID.nunique()}", "with the plan  ": found(kept, anom),
                         "alarms on anomalies": f"{Q.anomaly.mean():.4f}", "with the plan   ": f"{kept.anomaly.mean():.4f}"})
    pd.DataFrame(rows).to_parquet(RAW / "plan.parquet")
    ids = e[e.ID.isin(["id_591", "id_618", "id_609", "id_631", "id_644"])]   # events that the paper lists as hard
    H = [{"event": i, "category": G.Category.iloc[0], "channels": G.Channel.nunique(), "in the plan": bool(touches(G[["StartTime", "EndTime"]].to_numpy(), P).any()),
          **{n: sum(touches(x[["StartTime", "EndTime"]].to_numpy(), next(r for r in R if r["channel"] == c)["alarms"][n]).any() for c, x in G.groupby("Channel"))
             for n in R[0]["alarms"] if "control" not in n}} for i, G in ids.groupby("ID")]
    pd.DataFrame(H).to_parquet(RAW / "hard.parquet")


def report() -> None:
    from bench_change import md
    S, txt = pd.read_parquet(RAW / "scores.parquet"), ["# ESA-ADB protocol on Mission 2 (generated by scripts/bench_esa_adb.py)\n\n" + __doc__.split("\n\n    python")[0] + "\n"]
    S = S.sort_values(["channels", "events", "detector"], key=lambda c: c.map({"full": 0, "light": 1, "all": 0, "anomalies": 1}).fillna(2) if c.name != "detector" else c)
    for (sub, ev), d in S.groupby(["channels", "events"], sort=False):
        d = d.drop(columns=["channels", "events", "n"]).dropna(axis=1, how="all")
        txt.append(f"## {sub} channel set, {ev} ({S[(S.channels == sub) & (S.events == ev)].n.iloc[0]} events)\n\n{md(d.round(4), index=False)}\n")
    for title, f in (("Mission plan", "plan"), ("Events that the paper lists as hard: channels with an alarm", "hard")):
        txt.append(f"## {title}\n\n{md(pd.read_parquet(RAW / f'{f}.parquet').round(3), index=False)}\n")
    (OUT / "tables.md").write_text("\n".join(txt))
    print("\n".join(txt[1:]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("alarms", "score", "plan", "report"))
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    {"alarms": lambda: alarms(a.workers), "score": lambda: score(a.workers), "plan": plan, "report": report}[a.cmd]()
