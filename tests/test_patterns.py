import numpy as np
import pytest

from tsbench import patterns as P

RNG = np.random.default_rng(0)


def shape(n=120):
    u = np.linspace(0, 1, n)
    return 5 * np.exp(-((u - 0.3) / 0.08) ** 2) - 3 * (u > 0.6) * (u < 0.85)


def planted(noise=0.3, at=(1003, 2500), n=4000):
    x = RNG.normal(0, noise, n)
    for a in (*at, 3700):
        x[a:a + 120] += shape()
    return x


@pytest.mark.parametrize("m", P.METHODS)
def test_exact_copy_has_quality_one_and_noise_less(m):
    q = P.resample(shape() + RNG.normal(0, 0.1, 120))[0]
    C = np.vstack([q, P.resample(RNG.normal(0, 3, (20, 120)))])
    v = P.quality(q, C, m)
    assert v[0] == pytest.approx(1, abs=1e-6)
    assert np.all((v >= 0) & (v <= 1)) and v[1:].max() < 0.9


@pytest.mark.parametrize("m", ["euclid", "dtw", "apca", "haar"])
def test_finds_planted_patterns_with_noise_shift_and_gaps(m):
    x = planted()
    x[1020:1030] = np.nan                       # gap inside a true match
    x[1500:1800] = np.nan                       # long gap: never a match
    hits = P.search(x, 3700, 3820, m, threshold=0.0)
    assert {min((1003, 2500), key=lambda a: abs(a - h.start)) for h in hits[:2]} == {1003, 2500}
    assert all(min(abs(h.start - a) for a in (1003, 2500)) <= 15 for h in hits[:2])
    assert not any(h.start >= 1500 and h.end <= 1800 for h in hits)


def test_only_the_past_is_used():
    x = planted()
    a = P.scan(x, 2500, 2620, "dtw")
    y = x.copy()
    y[2620:] = 1e6
    b = P.scan(y, 2500, 2620, "dtw")
    assert np.array_equal(a[1], b[1]) and a[0].max() + 120 <= 2500


def test_dtw_matches_direct_computation():
    q, c = P.resample(RNG.normal(size=(2, 64)).cumsum(1))
    w = int(P.WARP * 64)
    D = np.full((65, 65), np.inf)
    D[0, 0] = 0
    for i in range(1, 65):
        for j in range(max(1, i - w), min(64, i + w) + 1):
            D[i, j] = (q[i - 1] - c[j - 1]) ** 2 + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    want = max(0, 1 - np.sqrt(D[64, 64]) / np.linalg.norm(q))
    assert P.quality(q, c[None], "dtw")[0] == pytest.approx(want, abs=1e-9)


def test_apca_recovers_a_step_signal():
    q = np.repeat([0.0, 4, -2, 1], [8, 16, 24, 16])      # limits a Haar basis can hold
    e = P.apca_edges(q, 8)
    assert {8, 24, 48} <= set(e.tolist()) and len(e) <= 9


def test_flat_query_is_not_comparable():
    assert np.isnan(P.quality(np.zeros(64), RNG.normal(size=(3, 64)), "dtw")).all()


def test_resample_means_and_interpolation():
    assert np.allclose(P.resample(np.arange(128.0))[0], np.arange(64) * 2 - 63)
    assert np.allclose(np.diff(P.resample(np.arange(20.0))[0]), 19 / 63)


def test_groups_and_smart_walk():
    s, q = np.arange(0, 100, 5), np.zeros(20)
    q[3:6], q[12] = (0.6, 0.9, 0.7), 0.8
    best = P.select(s, q, 20, 0.5)
    assert [m.start for m in best] == [20, 60]
    comb = P.select(s, q, 20, 0.5, post="combine")
    assert (comb[0].start, comb[0].end, comb[0].quality) == (15, 45, 0.9)
    assert len(P.select(s, q, 20, 0.5, post="none")) == 4
    assert len(P.select(s, q, 20, 0.5, walk="smart", post="none")) == 2


def test_daily_residual_removes_the_cycle_causally():
    n, d = 24, 40
    x = np.tile(np.sin(np.arange(n) / n * 6.28), d) + RNG.normal(0, 0.01, n * d)
    r, s = P.daily_residual(x, n)
    assert np.nanstd(r) < 0.02 and np.isnan(r[: 3 * n]).all()
    y = x.copy()
    y[30 * n:] += 5
    r2, s2 = P.daily_residual(y, n)
    assert np.array_equal(r[: 30 * n], r2[: 30 * n], equal_nan=True) and np.array_equal(s[: 31 * n], s2[: 31 * n], equal_nan=True)
