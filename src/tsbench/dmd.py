"""Noise-robust dynamic mode decomposition (DMD) of delay-embedded series with PyDMD.

The decomposition is PyDMD's `BOPDMD` (optimized DMD, optionally with bagging), with eigenvalues
constrained so that no mode can grow (the variant that works in arXiv 2404.12396) and to conjugate pairs. Three details matter in practice:

- **Start.** The default start of `BOPDMD` (trapezoidal rule) misses fast cycles: with periods of 24 h and 2.9 h sampled
  hourly it does not find the second one. The fit starts here from the eigenvalues of PyDMD's total least-squares `DMD`.
- **Rank.** PyDMD silently ignores a rank given as a numpy integer, hence the `int()`.
- **Conditioning.** On 5-min data 20 modes include near-duplicates, and forecasts from a recent state amplify noise. The
  conjugate-pair constraint, a lower `r_max` and `RCOND` fix it; they were chosen on nominal data of calibration hosts.
- **Bagging.** PyDMD's own pair constraint breaks bagging when the number of modes is odd (see `_constrain`).

This module only arranges the data and turns the modes into forecasts from a recent state, which PyDMD does not provide.
`method="ls"` is PyDMD's plain `DMD`, kept as a control.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from pydmd import BOPDMD, DMD
from pydmd.bopdmd import BOPDMDOperator
from pydmd.utils import compute_rank

RCOND = 0.1  # singular values of the mode matrix below this fraction are dropped when estimating the state
FAILED = {"n": 0}  # fits that PyDMD could not complete (reported by the benchmark script)


def delay_matrix(y: np.ndarray, d: int, rows: np.ndarray | None = None) -> np.ndarray:
    """Rows [y[i-d+1], ..., y[i]] for the requested steps i (default all); NaN where history is missing.

    `y` may be (n,) or (n, C); channels are concatenated, so a row has d * C values."""
    y = np.asarray(y, np.float64)
    y = y[:, None] if y.ndim == 1 else y
    rows = np.arange(len(y)) if rows is None else rows
    idx = rows[:, None] - np.arange(d - 1, -1, -1)[None, :]
    E = y[np.maximum(idx, 0)]                      # (rows, d, C)
    E[idx[:, 0] < 0] = np.nan
    return E.transpose(0, 2, 1).reshape(len(rows), -1)


@dataclass
class DMDModel:
    """Modes (state, r), rates per step (r,) and amplitudes (r,) of a fitted PyDMD model."""
    modes: np.ndarray
    rates: np.ndarray
    amplitudes: np.ndarray
    origin: int = 0                                  # step index where t = 0
    rates_std: np.ndarray | None = None              # bagging spread, if any

    @property
    def eigenvalues(self) -> np.ndarray:
        return np.exp(self.rates)

    def predictor(self, h: int, out: int = -1) -> np.ndarray:
        """Row g with forecast(x[i + h][out]) = g @ x[i]: least-squares amplitudes of the state, advanced h steps."""
        return np.real((self.modes[out] * np.exp(self.rates * h)) @ np.linalg.pinv(self.modes, rcond=RCOND))

    def free_run(self, steps: np.ndarray, out: int = -1) -> np.ndarray:
        """Extrapolation from the training record alone (`BOPDMD.forecast` without its random draws)."""
        t = np.maximum(np.asarray(steps, float) - self.origin, 0.0)  # decaying modes explode before the record
        return np.real(np.exp(np.outer(t, self.rates)) @ (self.modes[out] * self.amplitudes))


def _rank(X: np.ndarray, r_max: int) -> int:
    s = np.linalg.svd(X, compute_uv=False)
    return max(1, min(int(np.clip(compute_rank(X, 0), 2, r_max)), int((s > s[0] * 1e-6).sum())))


def _start(X: np.ndarray, r: int) -> np.ndarray:
    """Rates per step from total least-squares DMD on evenly spaced snapshots X (state, time)."""
    lam = DMD(svd_rank=r, tlsq_rank=r).fit(X).eigs.astype(complex)
    return np.log(np.where(np.abs(lam) < 1e-6, 1e-6, lam))


def _constrain(w: np.ndarray) -> np.ndarray:
    """PyDMD's "conjugate_pairs" and "stable" constraints, applied to a copy.

    With an odd number of modes PyDMD 2025.8.1 writes NaN into the vector it receives, which is also the start of every
    bag, so each fit with two or more bags failed."""
    w = BOPDMDOperator._force_conj_pairs(None, np.array(w, complex))
    return np.where(w.real > 0, 1j * w.imag, w)


def _bopdmd(X, t, r, w0, n_bag, seed, maxiter=10, tol=1e-4) -> BOPDMD:
    """X (state, time) at times t (steps); time is rescaled to [0, 1] for conditioning."""
    np.random.seed(seed)  # BOPDMD draws its bags from the global generator
    b = BOPDMD(svd_rank=int(r), init_alpha=w0 * t[-1], num_trials=n_bag, trial_size=0.5, eig_constraints=_constrain,
               varpro_opts_dict={"maxiter": maxiter, "tol": tol})
    return b.fit(X, t / t[-1])


def fit_dmd(E: np.ndarray, steps: np.ndarray, method: str = "bop", n_bag: int = 10, r_max: int = 20,
            seed: int = 0, stride: int = 1) -> DMDModel | None:
    """Fit DMD to delay snapshots E (rows, no NaN) taken at integer `steps`. None if there is no signal.

    `stride` > 1 gives BOPDMD one snapshot in `stride`, which loses no sample while stride <= number of delays; the
    start still uses consecutive snapshots (the last 2 000 at most)."""
    if len(E) < 30 or not E.std() > 1e-12:
        return None
    gap = np.where(np.diff(steps) != 1)[0]
    run = E[(gap[-1] + 1 if len(gap) else 0):][-2000:].T   # last stretch without gaps
    X, t = E[::-1][::stride][::-1].T, (steps[::-1][::stride][::-1]).astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            r = _rank(X, r_max)
            if run.shape[1] < 2 * r + 2:
                return None
            if method == "ls":
                m = DMD(svd_rank=r).fit(run)
                w = np.log(np.where(np.abs(m.eigs) < 1e-6, 1e-6, m.eigs.astype(complex)))
                return DMDModel(m.modes, np.minimum(w.real, 0) + 1j * w.imag, m.amplitudes, int(steps[-1]) - run.shape[1] + 1)
            if method != "bop":
                raise ValueError(method)
            b = _bopdmd(X, t - t[0], r, _start(run, r), n_bag, seed)
        except np.linalg.LinAlgError:
            FAILED["n"] += 1
            return None
    T, sd = t[-1] - t[0], b.eigenvalues_std
    return DMDModel(b.modes, b.eigs / T, b.amplitudes, int(t[0]), None if sd is None else sd / T)


def main_oscillation(E: np.ndarray, t: np.ndarray, f_min: float, f_ref: float | None = None, band: float = 0.3,
                     r_max: int = 8) -> tuple[float, float, float]:
    """(amplitude, frequency, relative fit error) of the strongest oscillation in evenly spaced delay snapshots E.

    Frequencies are in cycles per unit of t. Only modes faster than f_min count and, with f_ref, only those within
    +-band of it. (0, nan, error) if there is none."""
    if not E.std() > 1e-12:
        return 0.0, np.nan, 1.0
    X, dt = E.T, t[1] - t[0]
    n = np.arange(X.shape[1], dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            r = _rank(X, r_max)
            b = _bopdmd(X, n, r, _start(X, r), 0, 0, maxiter=15, tol=1e-4)
        except np.linalg.LinAlgError:
            FAILED["n"] += 1
            return 0.0, np.nan, 1.0
    w = b.eigs / n[-1]
    D = np.exp(np.outer(n, w))
    err = float(np.sum((E.T - np.real((b.modes * b.amplitudes) @ D.T)) ** 2) / np.sum(E**2))
    f = w.imag / (2 * np.pi * dt)
    ok = f > f_min if f_ref is None else np.abs(f / f_ref - 1) <= band
    if not ok.any():
        return 0.0, np.nan, err
    rms = np.sqrt(2 * np.mean(np.abs(D) ** 2, 0)) * np.abs(b.modes[-1] * b.amplitudes)  # pair of conjugate modes
    j = np.where(ok)[0][np.argmax(rms[ok])]
    return float(rms[j]), float(f[j]), err
