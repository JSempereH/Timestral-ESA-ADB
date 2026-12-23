"""Pattern recall: has something like this interval already happened?

Implements the time-series matching of Schefels, Schlag et al., "To Catch Them All" (DLR, SpaceOps 2021): given a query interval,
rank the past intervals of the same length by a quality in [0, 1].

    preprocessing   window resampled to N_POINTS and mean removed (no amplitude normalisation, as in the paper)
    measure         distances: (|Q| - |Q - S|) / |Q| on the samples (DTW), on Haar coefficients or on APCA segment means
                    probabilistic: likelihood of S over likelihood of Q under a GMM or an HMM fitted to Q, capped at 1
    scanning        fixed walk, or smart walk (steps over the pattern after a match)
    postprocessing  none, best-in-group or combine-group for overlapping matches

Where the paper leaves a choice open: the likelihood ratio is taken per sample (geometric mean), otherwise it depends on the number of
samples; the wavelet keeps the coarsest approximation and detail coefficients; windows with gaps get no quality.

Only the past is searched: every candidate ends before the query starts.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pywt
from dtaidistance import dtw
from hmmlearn.hmm import GaussianHMM
from sklearn.mixture import GaussianMixture

N_POINTS = 64
SEGMENTS = 8            # APCA
STATES = 3              # GMM and HMM
WARP = 0.1              # DTW band, fraction of the window
MAX_GAP = 0.25          # fraction of missing samples tolerated in a window
ENSEMBLE = ("dtw", "apca", "gmm")


def resample(W: np.ndarray, n: int = N_POINTS) -> np.ndarray:
    """(B, L) windows on a regular grid, NaN = missing -> (B, n), means of equal parts (or linear interpolation when L < n)
    with the mean removed. Rows with too many gaps are NaN."""
    W = np.atleast_2d(np.asarray(W, np.float64))
    B, L = W.shape
    bad = np.isnan(W)
    drop = bad.mean(1) > MAX_GAP
    if bad.any():
        W, i = W.copy(), np.arange(L)
        for r in np.flatnonzero(bad.any(1) & ~drop):
            W[r, bad[r]] = np.interp(i[bad[r]], i[~bad[r]], W[r, ~bad[r]])
        W[drop] = 0.0
    if L != n:
        # Area average: exact for L >= n, and piecewise linear in between for short windows.
        if L > n:
            c = np.concatenate([np.zeros((B, 1)), np.cumsum(W, 1)], 1)
            e = np.linspace(0, L, n + 1)
            lo = np.minimum(e.astype(int), L - 1)
            v = c[:, lo] + (e - lo) * W[:, lo]
            W = np.diff(v, axis=1) / (L / n)
        else:
            p = np.linspace(0, L - 1, n)
            lo = np.minimum(p.astype(int), max(L - 2, 0))
            hi = np.minimum(lo + 1, L - 1)
            W = W[:, lo] + (p - lo) * (W[:, hi] - W[:, lo])
    W = W - W.mean(1, keepdims=True)
    W[drop] = np.nan
    return W


# ============================================================ measures: (query (n,), candidates (B, n)) -> quality (B,)


def _quality(dist: np.ndarray, norm: float) -> np.ndarray:
    return np.clip((norm - dist) / norm, 0.0, 1.0)


def _euclid(q, C):
    return _quality(np.linalg.norm(C - q, axis=1), np.linalg.norm(q))


def _dtw(q, C):
    n = len(q)
    S = np.ascontiguousarray(np.vstack([q, C]))
    d = dtw.distance_matrix_fast(S, window=max(1, int(WARP * n)) + 1, block=((0, 1), (1, len(S))), compact=True, parallel=False)
    return _quality(np.asarray(d), np.linalg.norm(q))


def _haar_coefs(X):
    a, d = pywt.wavedec(X, "haar", level=4, axis=-1)[:2]
    return np.concatenate([a, d], axis=-1)


def _haar(q, C):
    h = _haar_coefs(q)
    norm = np.linalg.norm(h)
    return _quality(np.linalg.norm(_haar_coefs(C) - h, axis=1), norm) if norm > 0 else np.zeros(len(C))


def apca_edges(q: np.ndarray, k: int = SEGMENTS) -> np.ndarray:
    """Limits of the k constant segments: largest k Haar coefficients, then the cheapest merges down to k segments."""
    flat, spec = pywt.coeffs_to_array(pywt.wavedec(q, "haar"))
    keep = np.argsort(-np.abs(flat))[:k]
    f = np.zeros_like(flat)
    f[keep] = flat[keep]
    r = pywt.waverec(pywt.array_to_coeffs(f, spec, output_format="wavedec"), "haar")[: len(q)]
    e = [0, *(np.flatnonzero(np.abs(np.diff(r)) > 1e-9 * (np.abs(q).max() or 1.0)) + 1), len(q)]
    c = np.concatenate([[0], np.cumsum(q)])
    while len(e) - 1 > k:
        n = np.diff(e)
        m = np.diff(c[e]) / n
        e.pop(int(np.argmin(n[:-1] * n[1:] / (n[:-1] + n[1:]) * np.diff(m) ** 2)) + 1)
    return np.array(e)


def _apca(q, C):
    e = apca_edges(q)
    n = np.diff(e)
    mean = lambda X: np.add.reduceat(X, e[:-1], axis=-1) / n * np.sqrt(n)  # noqa: E731
    a = mean(q)
    return _quality(np.linalg.norm(mean(C) - a, axis=1), np.linalg.norm(a))


def _gmm(q, C):
    g = GaussianMixture(STATES, reg_covar=1e-3 * q.var(), random_state=0, max_iter=50).fit(q[:, None])
    mu, prec = g.means_[:, 0], g.precisions_.ravel()
    c = np.log(g.weights_) + 0.5 * np.log(prec / (2 * np.pi))
    X, prec, mu, c = (np.asarray(v, np.float32) for v in (np.vstack([q, C]), prec, mu, c))
    L = [c[k] - 0.5 * prec[k] * (X - mu[k]) ** 2 for k in range(STATES)]
    top = np.maximum.reduce(L)
    ll = (top + np.log(sum(np.exp(l - top) for l in L))).mean(1)
    return np.exp(np.minimum(ll[1:] - ll[0], 0.0))


def _forward(lp0, lA, lE):
    """Log-likelihood of B sequences: lE (B, n, K) emissions, scaled forward recursion."""
    m = lE.max(2, keepdims=True)
    E, A, a, ll = np.exp(lE - m), np.exp(lA), None, m[..., 0].sum(1)
    for i in range(E.shape[1]):
        a = (np.exp(lp0) if a is None else a @ A) * E[:, i]
        s = np.maximum(a.sum(1, keepdims=True), 1e-300)
        a, ll = a / s, ll + np.log(s[:, 0])
    return ll


def _hmm(q, C):
    # Started from time-ordered quantiles of the query and floored variances: robust with 64 samples.
    s = q.std()
    h = GaussianHMM(STATES, covariance_type="diag", n_iter=20, random_state=0, min_covar=1e-3, init_params="tmc")
    lab = np.digitize(q, np.quantile(q, np.arange(1, STATES) / STATES))
    h.startprob_ = np.bincount([lab[0]], minlength=STATES) * 0.94 + 0.02
    h.fit((q / s)[:, None])
    X = np.vstack([q, C]) / s
    mu, var = h.means_[:, 0], np.maximum(np.array([np.atleast_2d(c)[0, 0] for c in h.covars_]), 1e-3)
    lE = -0.5 * (np.log(2 * np.pi * var) + (X[..., None] - mu) ** 2 / var)
    A = (h.transmat_ + 1e-3) / (h.transmat_ + 1e-3).sum(1, keepdims=True)
    p0 = (h.startprob_ + 1e-3) / (h.startprob_ + 1e-3).sum()
    ll = _forward(np.log(p0), np.log(A), lE) / len(q)
    return np.exp(np.minimum(ll[1:] - ll[0], 0.0))


METHODS = {"euclid": _euclid, "haar": _haar, "dtw": _dtw, "apca": _apca, "gmm": _gmm, "hmm": _hmm}


def quality(q: np.ndarray, C: np.ndarray, method: str) -> np.ndarray:
    """Quality in [0, 1] of candidates C (B, n) for the query q (n,), both from `resample`; NaN where not comparable
    (flat query, or window with gaps)."""
    out = np.full(len(C), np.nan)
    ok = np.isfinite(C).all(1)
    if np.isfinite(q).all() and np.linalg.norm(q) > 1e-9 and ok.any():
        out[ok] = METHODS[method](q, C[ok])
    return out


def ensemble(Q: dict[str, np.ndarray], scale: dict[str, float] | None = None) -> np.ndarray:
    """OR of the ensemble members: mean of their qualities, each divided by its own usual level (`scale`)."""
    return np.mean([np.clip(Q[m] / (scale or {}).get(m, 1.0), 0, 1) for m in ENSEMBLE], axis=0)


def fuse(Q: np.ndarray, weight: np.ndarray | None = None) -> np.ndarray:
    """(channels, B) qualities -> (B,) weighted mean over the channels that can be compared."""
    w = np.ones(len(Q)) if weight is None else np.asarray(weight, float)
    ok = np.isfinite(Q)
    W = ok * w[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(W.sum(0) > 0, (np.where(ok, Q, 0) * W).sum(0) / W.sum(0), np.nan)


def rank_fuse(Q: np.ndarray, k: int = 60) -> np.ndarray:
    """Reciprocal-rank fusion of (channels, B) qualities; not a quality, only an order."""
    r = np.argsort(np.argsort(-np.nan_to_num(Q, nan=-1.0), axis=1, kind="stable"), axis=1, kind="stable")
    return (np.isfinite(Q) / (k + 1 + r)).sum(0) / len(Q)


# ============================================================ search


@dataclass
class Match:
    start: int              # grid index
    end: int
    quality: float
    amplitude: float        # spread of the match over the spread of the query


def scan(x: np.ndarray, start: int, end: int, method: str = "dtw", stride: float = 1 / 8, before: int | None = None,
         chunk: int = 4096) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fixed walk over the past of x (regular grid, NaN = missing) for the query x[start:end].
    Returns (starts, qualities, amplitude ratios) of every candidate, all ending at or before `before` (default: the query start)."""
    L, stop = end - start, start if before is None else min(before, start)
    s = np.arange(0, stop - L + 1, max(1, int(round(L * stride))))
    q = resample(x[start:end])[0]
    out, amp = np.full(len(s), np.nan), np.full(len(s), np.nan)
    for i in range(0, len(s), chunk):
        C = resample(np.lib.stride_tricks.sliding_window_view(x[: stop], L)[s[i:i + chunk]])
        out[i:i + chunk] = quality(q, C, method)
        with np.errstate(invalid="ignore", divide="ignore"):
            amp[i:i + chunk] = C.std(1) / q.std()
    return s, out, amp


def select(s: np.ndarray, q: np.ndarray, length: int, threshold: float, amp: np.ndarray | None = None, walk: str = "fixed",
           post: str = "best") -> list[Match]:
    """Candidates over the threshold, best first. `smart` steps over a whole query length after a match."""
    amp = np.full(len(s), np.nan) if amp is None else amp
    hit, i = [], 0
    over = np.flatnonzero(np.nan_to_num(q, nan=-1.0) > threshold)
    nxt = -np.inf
    for i in over:
        if walk == "smart" and s[i] < nxt:
            continue
        nxt = s[i] + length
        hit.append(Match(int(s[i]), int(s[i]) + length, float(q[i]), float(amp[i])))
    if post != "none" and hit:
        groups = [[hit[0]]]
        for m in hit[1:]:
            if m.start < groups[-1][-1].end:
                groups[-1].append(m)
            else:
                groups.append([m])
        best = [max(g, key=lambda m: m.quality) for g in groups]
        hit = best if post == "best" else [Match(g[0].start, g[-1].end, b.quality, b.amplitude) for g, b in zip(groups, best)]
    return sorted(hit, key=lambda m: -m.quality)


def search(x: np.ndarray, start: int, end: int, method: str = "dtw", threshold: float = 0.5, top: int | None = None, **kw) -> list[Match]:
    """Past intervals of x that resemble x[start:end], best first (see `scan` and `select`)."""
    how = {k: kw.pop(k) for k in ("walk", "post") if k in kw}
    s, q, amp = scan(x, start, end, method, **kw)
    return select(s, q, end - start, threshold, amp, **how)[:top]


# ============================================================ normal daily cycle


def daily_residual(x: np.ndarray, per_day: int, days: int = 14) -> tuple[np.ndarray, np.ndarray]:
    """(x minus the median of the previous `days` days at the same time of day, usual size of that residual).

    x starts at midnight. Both only use earlier days; the first days, without a past, are NaN."""
    n = int(np.ceil(len(x) / per_day))
    D = np.full((n, per_day), np.nan)
    D.ravel()[: len(x)] = x
    R, scale = np.full_like(D, np.nan), np.full(n, np.nan)
    with np.errstate(all="ignore"):
        for d in range(3, n):
            P = D[max(0, d - days): d]
            R[d] = D[d] - np.nanmedian(P, axis=0)
        size = np.array([np.nanmedian(np.abs(r)) if np.isfinite(r).any() else np.nan for r in R]) * 1.4826
        for d in range(4, n):
            scale[d] = np.nanmedian(size[max(0, d - 28): d]) if np.isfinite(size[max(0, d - 28): d]).any() else np.nan
    return R.ravel()[: len(x)], np.repeat(scale, per_day)[: len(x)]
