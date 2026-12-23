import numpy as np

from tsbench.dmd import delay_matrix, fit_dmd, main_oscillation


def _series(noise, seed=0, n=26 * 24 + 48):
    t = np.arange(n)
    clean = np.sin(2 * np.pi * t / 24) + 0.6 * np.sin(2 * np.pi * t / 2.9 + 1)
    return clean, clean + noise * np.random.default_rng(seed).standard_normal(n)


def _fit(y, method="bop", **kw):
    E = delay_matrix(y, 48, np.arange(47, len(y)))
    return fit_dmd(E, np.arange(47, len(y)), method, **kw)


def test_delay_matrix_layout():
    y = np.arange(12.0).reshape(6, 2)
    E = delay_matrix(y, 3)
    assert np.isnan(E[:2]).all()
    assert E[2].tolist() == [0, 2, 4, 1, 3, 5]  # channel 0 oldest to newest, then channel 1


def test_recovers_periods_and_stays_stable_under_noise():
    lam = _fit(_series(1.0)[1]).eigenvalues
    assert (np.abs(lam) <= 1 + 1e-12).all()
    for p in (24, 2.9):
        k = lam[np.argmin(np.abs(lam - np.exp(2j * np.pi / p)))]
        assert abs(2 * np.pi / np.angle(k) / p - 1) < 5e-3
        assert abs(k) > 0.999


def test_robust_fit_beats_exact_dmd_at_long_horizons():
    # at 24 steps both are limited by the noise of the current state; the eigenvalue bias shows at 168 steps
    err = {m: [] for m in ("bop", "ls")}
    for seed in range(5):
        clean, y = _series(1.0, seed, n=26 * 24 + 48 + 400)
        n = 26 * 24 + 48
        E = delay_matrix(y, 48)
        for m in err:
            g = _fit(y[:n], m).predictor(168)
            err[m].append(np.mean((E[n:-168] @ g - clean[n + 168:]) ** 2))
    assert np.mean(err["bop"]) < 0.8 * np.mean(err["ls"])


def test_free_run_extrapolates():
    clean, y = _series(0.3, n=26 * 24 + 48 + 72)
    n = 26 * 24 + 48
    f = _fit(y[:n]).free_run(np.arange(n, n + 72))
    assert np.sqrt(np.mean((f - clean[n:]) ** 2)) < 0.15


def test_constant_series_gives_no_model():
    assert _fit(np.ones(700)) is None


def test_main_oscillation_follows_period_and_amplitude_changes():
    n, rng = 648, np.random.default_rng(0)
    rows = np.arange(71, n, 2)

    def track(period, amp):
        y = amp * np.sin(2 * np.pi * np.arange(n) / period) + rng.standard_normal(n)  # noise as large as the signal
        return main_oscillation(delay_matrix(y, 72, rows), rows.astype(float), 4 / 576, 1 / 35)

    for period, amp in ((35, 1.4), (38.5, 1.4), (31.5, 1.4), (35, 2.1)):
        a, f, _ = track(period, amp)
        assert abs(f * period - 1) < 0.01
        assert abs(a / (amp / np.sqrt(2)) - 1) < 0.15


def test_stride_keeps_the_fit():
    lam = _fit(_series(0.5)[1], stride=6, n_bag=0).eigenvalues
    for p in (24, 2.9):  # 2.9 steps is far below the 6-step spacing: the delays resolve it
        k = lam[np.argmin(np.abs(lam - np.exp(2j * np.pi / p)))]
        assert abs(2 * np.pi / np.angle(k) / p - 1) < 5e-3


def test_bagging_with_an_odd_number_of_modes():
    t = np.arange(600)
    y = 1 + np.sin(2 * np.pi * t / 24) + 0.1 * np.random.default_rng(0).normal(size=600)
    E = delay_matrix(y, 48, np.arange(47, 600))
    m = fit_dmd(E, np.arange(47, 600), n_bag=3, r_max=3)  # constant plus one oscillation
    assert m is not None and len(m.rates) == 3 and np.isfinite(m.modes).all()
    assert np.isclose(np.abs(m.rates.imag).max(), 2 * np.pi / 24, rtol=0.01)
