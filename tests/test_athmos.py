import numpy as np
import pytest
from scipy.special import erf

from tsbench import athmos as A

RNG = np.random.default_rng(1)


def test_opvid_matches_the_formulas():
    T = RNG.normal(size=(300, 4))
    m = A.Athmos(T)
    q = np.array([0.5, 0.1, -0.3, 2.5])
    z = (q - m.mu) / m.sd

    def dim(p, skip_self):
        d = np.sort(np.linalg.norm(m.Z - p, axis=1))[1 if skip_self else 0:][:10]
        return -1 / (sum(np.log(d[i] / d[9]) for i in range(9)) / 10)

    def near(p, skip_self):
        return np.argsort(np.linalg.norm(m.Z - p, axis=1))[1 if skip_self else 0:][:10]

    def pidos(p, skip_self):
        return dim(p, skip_self) - np.mean([dim(m.Z[j], True) for j in near(p, skip_self)])

    s = np.std([pidos(m.Z[j], True) for j in near(z, False)])
    want = max(0, erf(pidos(z, False) / (A.LAMBDA * np.sqrt(2) * s)))
    assert m.score(q[None])[0][0] == pytest.approx(want, rel=1e-6)


def test_dimension_of_a_plane_and_outliers():
    P = np.c_[RNG.uniform(size=(2000, 2)), np.zeros((2000, 2))]
    assert 1.5 < np.median(A.intrinsic_dimension(A.NearestNeighbors(n_neighbors=30).fit(P).kneighbors()[0])) < 2.6
    m = A.Athmos(RNG.normal(size=(1000, 5)))
    assert m.score(np.full((1, 5), 8.0))[0][0] > 0.99
    assert np.median(m.score(RNG.normal(size=(200, 5)))[0]) < 0.5


def test_dbscan_drops_small_clusters():
    Z = np.vstack([RNG.normal(0, 1, (500, 3)), RNG.normal(30, 0.3, (15, 3))])
    k = A.drop_small_clusters(Z)
    assert k[:500].mean() > 0.95 and not k[500:].any()


def test_features_are_causal_and_skip_gaps():
    x = RNG.normal(size=2000)
    e, F = A.features(x, 90, 30)
    y = x.copy()
    y[1200:] += 9
    G = A.features(y, 90, 30)[1]
    assert np.array_equal(F[e <= 1200], G[e <= 1200]) and not np.allclose(F[e > 1200], G[e > 1200])
    assert np.allclose(F[0, 2], x[:90].mean()) and F.shape[1] == 27
    y[300:400] = np.nan
    assert np.isnan(A.features(y, 90, 30)[1][10]).all()


def test_confirmation_needs_neighbours():
    assert np.nanmax(A.confirmed(np.array([0, 9, 9, 0, 0.0]))) == 0
    assert A.confirmed(np.array([0, 9, 8, 7, 0.0]))[3] == 7


def test_clusters_match_sklearn():
    from sklearn.cluster import DBSCAN
    Z = np.vstack([RNG.normal(0, 1, (300, 2)), RNG.normal(9, 1, (60, 2)), RNG.normal(-9, 0.5, (12, 2)), RNG.uniform(-20, 20, (30, 2))])
    lab = DBSCAN(eps=0.9, min_samples=10).fit_predict(Z)
    n = np.bincount(lab + 1)
    n[0] = 0
    assert np.array_equal(A.drop_small_clusters(Z, eps=0.9), n[lab + 1] >= 0.05 * len(Z))
