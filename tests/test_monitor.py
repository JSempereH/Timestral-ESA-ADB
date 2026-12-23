import copy

import numpy as np

from tsbench.monitor import Channel, Config, incidents


def _data(days, seed=0, drift_from=None, slope=0.0, growth=0.0):
    rng = np.random.default_rng(seed)
    t = np.arange(days * 24)
    y = np.sin(2 * np.pi * t / 24) + 0.3 * rng.standard_normal(len(t))
    noise = 1 + 0.02 * rng.standard_normal(days)
    if drift_from is not None:
        d = np.maximum(t / 24 - drift_from, 0)
        y, noise = y + slope * d, noise * (1 + growth * np.maximum(np.arange(days) - drift_from, 0))
    return y.reshape(days, 24), noise


def _run(y, noise, c=None):
    c = c or Channel()
    return c, [a for d in range(len(y)) for a in c.step(y[d], noise[d])]


def test_quiet_channel_is_almost_silent_and_starts_after_calibration():
    n = 0
    for seed in range(4):
        _, a = _run(*_data(200, seed))
        assert all(r["hour"] > Config().live * 24 for r in a)
        n += len(a)
    assert n <= 4                                        # 4 channels x 112 days


def test_finds_a_drift_and_growing_noise():
    _, a = _run(*_data(180, 1, drift_from=110, slope=0.05))
    assert any(r["detector"] == "level" and r["branch"] == "up" and r["hour"] > 110 * 24 for r in a)
    _, a = _run(*_data(180, 1, drift_from=110, growth=0.02))
    assert any(r["detector"] == "noise" and r["branch"] == "up" for r in a)


def test_only_the_past_is_used():
    y, n = _data(170, 2, drift_from=100, slope=0.05)
    _, a = _run(y, n)
    y2, n2 = y.copy(), n.copy()
    y2[150:], n2[150:] = 1e3, 1e3
    _, b = _run(y2, n2)
    assert [r for r in a if r["hour"] <= 150 * 24] == [r for r in b if r["hour"] <= 150 * 24]


def test_a_copy_of_the_state_continues_identically():
    y, n = _data(170, 3, drift_from=100, slope=0.05)
    c, _ = _run(y[:120], n[:120])
    assert _run(y[120:], n[120:], copy.deepcopy(c))[1] == _run(y[120:], n[120:], c)[1]


def test_refit_leaves_out_recent_and_flagged_days():
    y, n = _data(130, 4)
    c, _ = _run(y, n)
    c.flagged = set(range(40, 60))
    seen = []
    c._windows = lambda d: seen.append(list(d)) or Channel._windows(c, d)
    c._refit()
    assert len(seen[0]) == 26 and max(seen[0]) < 130 - 60 and not set(seen[0]) & c.flagged


def test_self_check():
    c, _ = _run(*_data(150, 5))
    assert c.self_check() == "sees it"
    c.trend["level"].limit = 1e9
    assert c.self_check() == "blind"
    c.trend["level"].limit = None
    assert c.self_check() == "muted"


def _a(ch, h, det="level"):
    return {"channel": ch, "detector": det, "hour": h}


def test_incident_rules():
    assert incidents([_a("a", 10)]) == []                                   # alone: only recorded
    assert incidents([_a("a", 10, "fixed"), _a("a", 12, "refit")]) == []       # the same evidence twice
    assert len(incidents([_a("a", 10), _a("b", 20)])) == 1                  # two channels in a day
    assert incidents([_a("a", 10), _a("b", 60)]) == []
    assert len(incidents([_a("a", 10), _a("a", 12, "fixed")])) == 1         # two kinds of evidence
    i = incidents([_a("a", 10), _a("a", 60), _a("a", 200), _a("b", 210), _a("a", 500), _a("a", 530)])
    assert [x["opened"] for x in i] == [60, 530] and i[0]["channels"] == {"a"} and i[0]["last"] == 200
