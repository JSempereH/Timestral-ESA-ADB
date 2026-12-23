"""Approximate replica of ATHMoS, the telemetry monitor of DLR/GSOC (O'Meara et al. 2016; Schlag et al. 2025).

    1. windows of 90 min every 30 min, each described by summary statistics of the signal, its Savitzky-Golay smoothing and the
       remaining noise
    2. DBSCAN drops the training windows that fall in clusters below 5 %
    3. OPVID: local intrinsic dimension (ID) of a new window in the training set, against that of its neighbours
    4. an alarm needs neighbouring windows to agree

DLR has not published its code. Not given in the papers, and chosen here: neighbours kr = kc, lambda = 3, the DBSCAN radius (from the
distances to the k-th neighbour) and the robust scaling of the features.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter
from scipy.special import erf
from sklearn.neighbors import NearestNeighbors

KC = 10
KR = 10
LAMBDA = 3.0
MIN_CLUSTER = 0.05
FEATURES = ("max", "min", "mean", "median", "q25", "q75", "midrange", "mad", "std")


def _stats(W: np.ndarray) -> np.ndarray:
    q25, med, q75 = np.percentile(W, (25, 50, 75), axis=1)
    mx, mn = W.max(1), W.min(1)
    return np.stack([mx, mn, W.mean(1), med, q25, q75, (mx + mn) / 2, np.median(np.abs(W - med[:, None]), 1), W.std(1)], 1)


def features(x: np.ndarray, width: int, step: int, smooth: int = 21) -> tuple[np.ndarray, np.ndarray]:
    """(index just after each window, (n, 27) statistics of signal, smoothing and noise) on a regular grid; every window is smoothed
    on its own, so nothing after its end is used. Windows with more than 25 % missing samples are NaN."""
    s = np.arange(0, len(x) - width + 1, step)
    W = np.lib.stride_tricks.sliding_window_view(np.asarray(x, np.float64), width)[s].copy()
    bad = np.isnan(W)
    drop, i = bad.mean(1) > 0.25, np.arange(width)
    for r in np.flatnonzero(bad.any(1) & ~drop):
        W[r, bad[r]] = np.interp(i[bad[r]], i[~bad[r]], W[r, ~bad[r]])
    W[drop] = 0.0
    S = savgol_filter(W, smooth, 3, axis=1)
    F = np.concatenate([_stats(W), _stats(S), _stats(W - S)], 1)
    F[drop] = np.nan
    return s + width, F


def intrinsic_dimension(D: np.ndarray) -> np.ndarray:
    """Maximum-likelihood ID from the (n, k) increasing distances to the k nearest neighbours (Eq. 2 of the 2016 paper)."""
    D = np.maximum(D, 1e-9)
    return -1.0 / np.minimum(np.log(D[:, :-1] / D[:, -1:]).sum(1) / D.shape[1], -1e-6)


def squared_distances(Z: np.ndarray) -> np.ndarray:
    Z = Z.astype(np.float32)
    n = (Z * Z).sum(1)
    D = n[:, None] + n - 2 * (Z @ Z.T)
    np.fill_diagonal(D, 0)
    return np.maximum(D, 0, out=D)


def drop_small_clusters(Z: np.ndarray, share: float = MIN_CLUSTER, k: int = KC, eps: float | None = None) -> np.ndarray:
    """Mask of the training windows kept by DBSCAN: those in clusters with at least `share` of the windows. Same clusters as
    scikit-learn's DBSCAN, much faster when most windows are neighbours (a border point joins its nearest core point)."""
    D = squared_distances(Z)
    if eps is None:
        eps = max(2 * float(np.sqrt(np.quantile(np.partition(D, k, axis=1)[:, k], 0.9))), 1e-6)
    near = D <= eps ** 2
    core = near.sum(1) >= k
    lab, c = np.full(len(Z), -1), 0
    for i in np.flatnonzero(core):
        if lab[i] < 0:
            new = np.zeros(len(Z), bool)
            new[i] = True
            while new.any():
                lab[new] = c
                new = near[new].any(0) & core & (lab < 0)
            c += 1
    border = np.flatnonzero(~core & (near & core).any(1))
    if len(border):
        lab[border] = lab[np.where(core, D[border], np.inf).argmin(1)]
    n = np.bincount(lab + 1, minlength=2)
    n[0] = 0
    keep = n[lab + 1] >= share * len(Z)
    return keep if keep.sum() > 5 * k else np.ones(len(Z), bool)


class Athmos:
    """Model of one channel: fitted on training feature vectors (n, d), scores new ones."""

    def __init__(self, F: np.ndarray, kc: int = KC, kr: int = KR) -> None:
        F = F[np.isfinite(F).all(1)]
        self.kc, self.kr = kc, kr
        self.mu = np.median(F, 0)
        q = np.subtract(*np.percentile(F, (75, 25), axis=0)) / 1.349
        self.sd = np.where(q > 0, q, np.where(F.std(0) > 0, F.std(0), np.maximum(np.abs(self.mu) * 1e-6, 1e-12)))
        Z = (F - self.mu) / self.sd
        self.Z = Z[drop_small_clusters(Z)]
        self.nn = NearestNeighbors(n_neighbors=max(kc, kr)).fit(self.Z)
        D, I = self.nn.kneighbors()                      # the point itself is left out
        self.id = intrinsic_dimension(D[:, :kc])
        self.pidos = self.id - self.id[I[:, :kr]].mean(1)

    def score(self, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(OPVID in [0, 1), its argument PIDOS / (lambda * std)) of new windows; NaN stays NaN."""
        out = np.full(len(F), np.nan)
        ok = np.isfinite(F).all(1)
        if ok.any():
            D, I = self.nn.kneighbors((F[ok] - self.mu) / self.sd)
            p = intrinsic_dimension(D[:, :self.kc]) - self.id[I[:, :self.kr]].mean(1)
            out[ok] = p / (LAMBDA * np.maximum(self.pidos[I[:, :self.kr]].std(1), 1e-9))
        return np.maximum(0.0, erf(out / np.sqrt(2))), out


def confirmed(v: np.ndarray, k: int = 3) -> np.ndarray:
    """Smallest of the last k values: high only if k overlapping windows in a row are."""
    out = np.full(len(v), np.nan)
    if len(v) >= k:
        out[k - 1:] = np.lib.stride_tricks.sliding_window_view(np.nan_to_num(v, nan=0.0), k).min(1)
    return out
