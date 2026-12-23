"""The official ESA-ADB metrics through our adapter: same result with the fast table, and the expected value on a small case."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import bench_esa_adb as be  # noqa: E402
from tsbench.esa_adb import ADTQC, ChannelAwareFScore, ESAScores  # noqa: E402

H = 3600.0
A = be.TEST
EVENTS = [("e1", "c1", 10, 12, "anomaly"), ("e1", "c2", 10, 13, "anomaly"), ("e2", "c1", 40, 41, "rare event"), ("e3", "c2", 70, 75, "anomaly")]
ALARMS = np.array([[11, 11.5], [12.2, 12.5], [40.2, 40.4], [90, 91]]) * H + A        # e1 twice, the rare event, one false alarm; e3 is missed


def table(cls):
    e = pd.DataFrame(EVENTS, columns=["ID", "Channel", "StartTime", "EndTime", "Category"])
    for c in ("StartTime", "EndTime"):
        e[c] = be.stamp(e[c].to_numpy() * H + A)
    return cls(e)


def test_fast_table_gives_the_same_scores():
    y = be.steps(ALARMS, A, A + 100 * H)
    for sel in (None, {"Category": ["anomaly"]}):
        a, b = (ESAScores(0.5, sel).score(table(c).drop(columns="Channel"), y.copy()) for c in (pd.DataFrame, be.Rows))
        assert a == b
        a, b = (ChannelAwareFScore(0.5, sel).score(table(c), {"c1": y.copy(), "c2": y.copy()}, {"s": ["c1", "c2"]}) for c in (pd.DataFrame, be.Rows))
        assert a == b
        a, b = (ADTQC(select_labels=sel).score(table(c).assign(Channel="g"), {"g": y.copy()}) for c in (pd.DataFrame, be.Rows))
        assert a == b


def test_alarms_on_rare_events_are_ignored_for_anomalies_only():
    s = ESAScores(0.5, {"Category": ["anomaly"]}).score(table(be.Rows).drop(columns="Channel"), be.steps(ALARMS, A, A + 100 * H))
    nominal = 100 - 3 - 1 - 5
    assert np.isclose(s["EW_recall"], 1 / 2)
    assert np.isclose(s["EW_precision"], 1 / 2 * (1 - 1 / nominal))                 # one event found, one false alarm: the rare event does not count
    assert np.isclose(s["alarming_precision"], 1 / 2)                               # two alarms for the same event


def test_steps_keep_the_alarm_time():
    y = be.steps(ALARMS, A, A + 100 * H)
    on = sum((y[i + 1, 0] - y[i, 0]).total_seconds() for i in range(len(y) - 1) if y[i, 1])
    assert np.isclose(on, (ALARMS[:, 1] - ALARMS[:, 0]).sum())


def test_invalid_segments_are_not_events():
    e = table(be.Rows)
    bad = pd.concat([e, e.iloc[[2]].assign(ID="gap", Category="communication gap", StartTime=be.stamp([95 * H + A]), EndTime=be.stamp([96 * H + A]))], ignore_index=True)
    y = be.steps(ALARMS, A, A + 100 * H)
    recall = lambda d, sel: ESAScores(0.5, sel).score(be.Rows(d).drop(columns="Channel"), y.copy())["EW_recall"]  # noqa: E731
    assert np.isclose(recall(bad, {"Category": be.EVENTS}), 2 / 3) and np.isclose(recall(bad, None), 2 / 4)
    assert recall(e, {"Category": be.EVENTS}) == recall(e, None)                    # Mission 2 has only these two categories


def test_only_rare_events_of_a_known_class_repeat():
    e = pd.DataFrame([("a", "k", "anomaly", 1), ("b", "k", "rare event", 2), ("c", "k", "rare event", 3), ("d", None, "rare event", 4), ("e", None, "rare event", 5),
                      ("f", "unknown", "rare event", 6), ("g", "unknown", "rare event", 7)], columns=["ID", "Class", "Category", "first"])
    assert be.repeated(e) == {"c"}


def test_moved_plan_keeps_the_hour_of_the_day():
    day = np.arange(100) * 86400.0
    plan = np.stack([day + 10 * H, day + 11 * H], 1)                                # one operation a day at 10 h
    assert (be.moved_plan(day + 10.5 * H, plan, 0, 100 * 86400) == 1).all()
    assert (be.moved_plan(day + 15 * H, plan, 0, 100 * 86400) == 0).all()
