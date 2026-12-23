import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bench_change_slow import mann_kendall, peer_differences  # noqa: E402


def test_mann_kendall_value_and_causality():
    t = (np.arange(24 * 60) + 1.0) * 3600
    y = np.random.default_rng(0).normal(size=len(t))
    z = mann_kendall(t, y)
    k = np.flatnonzero(np.isfinite(z))[3]
    day = np.floor((t - 1) / 86400).astype(int)
    med = np.array([np.median(y[day == d]) for d in range(day[k] - 28, day[k])])
    s = sum(np.sign(med[j] - med[i]) for i in range(28) for j in range(i + 1, 28))
    assert np.isclose(z[k], s / np.sqrt(28 * 27 * 61 / 18))
    later = y.copy()
    later[k:] += 100
    assert np.array_equal(mann_kendall(t, later)[:k + 1], z[:k + 1], equal_nan=True)


def test_peers_cancel_a_shared_movement_and_keep_an_own_drift():
    rng, n = np.random.default_rng(0), 24 * 60
    shared = np.cumsum(rng.normal(size=n)) * 0.2
    X = shared[:, None] * rng.uniform(0.5, 2, 8) + rng.normal(size=(n, 8)) * 0.1
    y = shared + rng.normal(size=n) * 0.1
    bank = np.arange(24 * 26)
    drift = np.where(np.arange(n) > 24 * 40, 1.0, 0.0)
    base, moved = peer_differences(y, X, bank), peer_differences(y + drift, X, bank)
    for k in ("ridge", "top5"):
        assert base[k][bank].std() < 0.5 * y[bank].std()
        assert np.allclose(moved[k] - base[k], drift)       # the watched channel's own drift is kept whole
    X2 = X.copy()
    X2[bank[-1] + 100:] += 50                               # later peer data do not change earlier differences
    assert np.allclose(peer_differences(y, X2, bank)["top5"][:bank[-1] + 100], base["top5"][:bank[-1] + 100])
