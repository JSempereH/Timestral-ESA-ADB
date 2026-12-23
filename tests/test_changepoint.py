import numpy as np

from tsbench.changepoint import (
    DAY, alpha_lambda, crossing_time, cusum_batch, daily_reference, increments, standardise,
)
from tsbench.engine import aggregate
from tsbench.inject import host_stats, inject


def _host(days=40, period=3 * 3600.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(0, days * DAY, 18.0)
    x = 0.3 * np.sin(2 * np.pi * t / period) + rng.normal(0, 0.1, t.size)
    return t, x


def test_cusum_detects_step_and_counts_false_alarms():
    rng = np.random.default_rng(1)
    n, onset = 4000, 2000
    z = rng.normal(size=(2, n))
    z[1, onset:] += 1.0  # 1-sigma shift in stream 1
    inc = np.stack([increments(zz) for zz in z])
    th = np.array([5.0, 10.0, 20.0])
    n_alarm, first = cusum_batch(inc, th, start=np.zeros(2, np.int64), onset=np.array([onset, onset]))
    # the shifted stream is caught within ~100 steps at every threshold
    assert (first[1] >= onset).all() and (first[1] - onset < 150).all()
    # more alarms at lower thresholds on the null stream
    assert n_alarm[0, 0] >= n_alarm[0, 1] >= n_alarm[0, 2]


def test_daily_reference_is_lagged():
    t = np.arange(0, 20 * DAY, 600.0)
    v = np.where(t >= 15 * DAY, 10.0, 0.0) + np.random.default_rng(0).normal(0, 1, t.size)
    m, s = daily_reference(t, v)
    day = (t // DAY).astype(int)
    assert np.isnan(m[day < 8]).all()               # needs 8 days of history (7 + 1 lag)
    assert np.nanmax(np.abs(m[(day >= 8) & (day <= 15)])) < 1.0  # day 15 still uses days 7-13
    z = standardise(t, v)
    assert np.nanmean(z[day == 15]) > 5              # the shift stands out on its first day


def test_aggregate_is_causal_and_absolute():
    t = np.array([0.0, 10, 59, 60, 61, 180])
    v = np.array([1.0, 3, 5, 7, 9, 11])
    b, mean, std, cnt = aggregate(t, v, 60.0)
    assert list(b) == [0, 1, 2, 3]
    np.testing.assert_allclose(mean[:2], [3.0, 8.0])
    assert np.isnan(mean[2]) and cnt[2] == 0


def test_injection_leaves_pre_onset_bit_identical():
    t, x = _host()
    t0 = 30 * DAY
    st = host_stats(t, x, t0)
    assert abs(st["period_s"] - 3 * 3600) < 120 and st["sigma"] > 0
    for kind, mag in [("level", 1.0), ("ramp", 1.0), ("variance", 2.0), ("amplitude", 0.5),
                      ("phase", 0.25), ("period", 0.1)]:
        y = inject(t, x, t0, kind, mag, 1.0, st)
        pre = t < t0
        assert np.array_equal(y[pre], x[pre]), kind
        assert np.abs(y[~pre] - x[~pre]).max() > 0, kind
    y = inject(t, x, t0, "level", 2.0, -1.0, st)
    np.testing.assert_allclose((y - x)[~(t < t0)], -2.0 * st["sigma"])


def test_injection_keeps_sample_and_hold_runs():
    t, x = _host()
    x = np.repeat(x[::76], 76)[: len(x)]  # hold each value for 76 samples (~19 min at 15 s)
    t0 = 30 * DAY
    st = host_stats(t, x, t0)
    for kind, mag in [("ramp", 1.0), ("variance", 2.0), ("amplitude", 0.5), ("phase", 0.25), ("period", 0.1)]:
        y = inject(t, x, t0, kind, mag, 1.0, st)
        same_x = np.diff(x) == 0
        assert np.array_equal(np.diff(y)[same_x & (t[1:] > t0)], np.zeros((same_x & (t[1:] > t0)).sum())), kind


def test_prognostic_helpers():
    t = np.arange(0, 10 * 3600.0, 3600.0)
    y = np.arange(10.0)
    assert crossing_time(t, y, 4.5, 1.0, 0.0, persist=3) == 5 * 3600.0
    ok = alpha_lambda(np.array([10.0, 13.0]), np.array([10.0, 10.0]), alpha=0.2)
    assert ok.tolist() == [True, False]


def test_embedding_hook_does_not_change_forecasts():
    import pytest

    from tsbench import ROOT
    if not (ROOT / "models" / "hf" / "hub" / "models--mistralai--Timestral-5M").exists():
        pytest.skip("Timestral-5M weights not downloaded (scripts/download_models.py)")
    from tsbench.models import TimestralModel

    x = np.cumsum(np.random.default_rng(0).normal(size=(3, 1, 512)), -1)
    m = TimestralModel("5M")
    a = m.forecast(x, 32)
    m.enable_embeddings()
    b = m.forecast(x, 32)
    assert np.array_equal(a, b)
    assert m.last_embeddings.shape == (3, 1, 194)


def test_aggregate_std_is_exactly_zero_on_constant_bins():
    # E[v^2] - E[v]^2 leaves rounding noise on constant bins of non-float32 values, which a log-spread
    # detector picks up as a change whatever the injected magnitude
    t = np.arange(0, 3000.0, 18.0)
    v = np.full(t.size, 0.123456789 * np.pi)
    _, mean, std, _ = aggregate(t, v, 300.0)
    assert np.all(std == 0.0) and np.allclose(mean, v[0])
    x = np.random.default_rng(0).normal(5.0, 2.0, t.size)
    b = np.floor(t / 300.0).astype(int)
    _, _, std, _ = aggregate(t, x, 300.0)
    assert np.allclose(std, [x[b == k].std() for k in range(b[-1] + 1)])


def test_spread_increment_is_clipped_on_both_sides():
    inc = increments(np.array([-1000.0, 1000.0, -3.0, 3.0]), ("spread",))[:, 0]
    assert inc[0] == inc[1] and inc[2] == inc[3]
