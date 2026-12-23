import numpy as np

from tsbench.metrics import (
    alarm_intervals, anomaly_scores, event_wise_corrected, forecast_errors, intersect_length,
    merge_intervals, summarize_sweep,
)
from tsbench.models import QUANTILE_LEVELS, ContextClimatology, NaiveEmpirical

DAY = 86400.0


def test_merge_and_intersect():
    a = merge_intervals(np.array([[0, 2], [1, 3], [5, 6]], float))
    assert a.tolist() == [[0, 3], [5, 6]]
    assert intersect_length(a, np.array([[2.5, 5.5]])) == 1.0


def test_alarm_intervals_runs():
    t = np.arange(10, dtype=float)
    f = np.array([0, 1, 1, 0, 0, 1, 0, 0, 0, 1], bool)
    iv = alarm_intervals(f, t, dt=1.0)
    assert iv.tolist() == [[1, 3], [5, 6], [9, 10]]
    assert alarm_intervals(f, t, dt=1.0, merge_gap_s=2.5).tolist() == [[1, 6], [9, 10]]


def test_perfect_detector():
    ev = np.array([[100.0, 200.0]])
    r = event_wise_corrected(ev.copy(), ev, np.array([1]), (0, DAY))
    assert r["recall"] == 1 and r["raw_precision"] == 1 and abs(r["tnr_t"] - 1) < 1e-12
    assert abs(r["f05"] - 1) < 1e-12


def test_flag_everything_is_punished():
    ev = np.array([[100.0, 200.0]])
    r = event_wise_corrected(np.array([[0, DAY]]), ev, np.array([1]), (0, DAY))
    assert r["recall"] == 1 and r["raw_precision"] == 1
    assert r["tnr_t"] < 1e-6 and r["f05"] < 1e-5


def test_multisegment_event_counts_once():
    ev = np.array([[100.0, 200.0], [300.0, 400.0]])
    r = event_wise_corrected(np.array([[150.0, 160.0]]), ev, np.array([7, 7]), (0, DAY))
    assert r["n_events"] == 1 and r["recall"] == 1


def test_false_alarm_rate():
    al = np.array([[10.0, 11.0], [5000.0, 5001.0]])
    r = event_wise_corrected(al, np.zeros((0, 2)), np.array([]), (0, 2 * DAY))
    assert r["n_false_alarms"] == 2 and r["false_alarms_per_day"] == 1.0
    s = summarize_sweep([{**r, "threshold": 1.0}])
    assert s["recall_at_1fa_day"] == 0.0


def test_forecast_errors_and_scores():
    y = np.array([0.0, 1.0, 2.0])
    qf = np.repeat(np.asarray(QUANTILE_LEVELS)[None] - 0.5, 3, 0) + y[:, None]  # centred on y
    e = forecast_errors(y, qf, scale=1.0)
    assert e["nmae"] == 0 and e["cov98"] == 1
    s = anomaly_scores(y + np.array([0, 0, 10]), qf, "exceed98", 1.0)
    assert s[0] == 0 and s[2] > 9


def test_baselines_shapes_and_monotone():
    x = np.random.default_rng(0).standard_normal((3, 2, 500)).cumsum(-1)
    x[0, 0, 100:120] = np.nan
    for m in (NaiveEmpirical(), ContextClimatology()):
        f = m.forecast(x, 40)
        assert f.shape == (3, 2, 40, 21) and np.isfinite(f).all()
        assert (np.diff(f, axis=-1) >= -1e-9).all()


def test_rolling_forecast_alignment_with_gap():
    from tsbench.engine import rolling_forecast, virtual_positions
    from tsbench.models import NaiveEmpirical

    t = np.concatenate([np.arange(0, 1000.0), np.arange(1500.0, 2500.0)])  # 500 s gap
    pos, period = virtual_positions(t, "nan")
    assert period == 1.0 and pos[1000] - pos[999] == 501
    pos2, _ = virtual_positions(t, "nan", max_fill=64)
    assert pos2[1000] - pos2[999] == 65
    y = np.where(t < 1200, 1.0, 5.0)  # level shift after the gap
    r = rolling_forecast(NaiveEmpirical(), y, t, 600, 2000, context=256, horizon=50)
    assert r.valid.all()
    med = r.qf[:, 10]
    assert np.allclose(med[:400], 1.0)          # before the gap: last value 1
    assert np.allclose(med[400:450], 1.0)       # first horizon after gap: context still 1
    assert np.allclose(med[-100:], 5.0)


def test_online_threshold_is_causal_and_warms_up():
    from tsbench.metrics import online_quantile_threshold

    t = np.arange(0, 48 * 3600, 15.0)
    s = np.random.default_rng(0).random(t.size) * 0.5
    s[-100:] = 50.0  # late spike must not raise earlier thresholds
    base = online_quantile_threshold(s, t, k=2.0, window_s=12 * 3600, warmup_s=6 * 3600, step=32)
    assert np.isinf(base[t < 6 * 3600]).all()
    assert np.isfinite(base[t >= 6 * 3600 + 32 * 15]).all()
    assert base[: -200][np.isfinite(base[:-200])].max() < 2.0
    assert (s[-100:] > base[-100:]).all()  # sustained anomaly is not absorbed into its own threshold


def test_event_longer_than_span_is_clipped():
    ev = np.array([[-10 * DAY, 10 * DAY]])  # annotation much longer than the evaluated day
    r = event_wise_corrected(np.array([[100.0, 200.0]]), ev, np.array([1]), (0, DAY))
    assert r["nominal_s"] >= 0 and r["recall"] == 1 and r["fp_s"] == 0


def test_alarms_outside_the_span_are_not_counted():
    al = np.array([[0.0, 10.0], [20.0, 30.0], [95.0, 120.0], [500.0, 600.0]])
    r = event_wise_corrected(al, np.array([[22.0, 25.0]]), np.array([1]), (50.0, 200.0))
    assert r["n_alarms"] == 1 and r["n_false_alarms"] == 1
    r = event_wise_corrected(al, np.array([[45.0, 60.0]]), np.array([1]), (50.0, 90.0))
    assert r["n_alarms"] == 0 and r["n_detected"] == 0           # before the fix, an empty alarm at 50 detected the event
