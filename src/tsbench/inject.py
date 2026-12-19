"""Semi-synthetic subtle changes injected into real telemetry (E4, predictive maintenance).

A host is one real target channel around an onset time t0. Its reference statistics are
measured on the 28 days before t0 and only on those (nothing after t0 is looked at):

- `sigma`: robust std of 5-min means around a centred 1-day rolling median, i.e. the
  noise plus short-term variability with slow trends and resets removed. Magnitudes of
  level shifts and ramps are expressed in this unit.
- `period_s`: dominant period from the autocorrelation of detrended 1-min means (first
  local maximum after the first zero crossing, between 20 min and 1 day, kept if its
  autocorrelation is >= 0.3), or 0 if the channel is not periodic.
- `profile`: the seasonal profile S(phase) on 64 phase bins (mean of the detrended
  1-min means per phase over the last 3 days, with the period refined there: the cycle
  drifts in phase over weeks), with phase 0 at t0.

Every change is persistent from t0 and leaves the samples before t0 bit-identical:

    level     x + s * m * sigma
    ramp      x + s * m * sigma * (t - t0) / 1 day
    variance  m_smooth + f * (x - m_smooth)    (m_smooth: centred 30-min rolling mean)
    amplitude x + a * S(phase)                 (S' = (1 + a) S)
    phase     x - S(phase) + S(phase + d)
    period    x - S(phase) + S(phase')         (phase' advances at period * (1 + e))

Periodic changes edit the estimated seasonal component only; the rest of the real signal
(noise, events, slow trends) is untouched.
"""
from __future__ import annotations

import numpy as np

DAY = 86400.0
N_PHASE = 64
REF_DAYS = 28
PROFILE_DAYS = 3


def _bin_means(t: np.ndarray, x: np.ndarray, bin_s: float):
    b = np.floor(t / bin_s).astype(np.int64)
    b -= b[0]
    n = int(b[-1]) + 1
    c = np.bincount(b, minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.bincount(b, x, minlength=n) / c
    return m


def _rolling_median(m: np.ndarray, w: int) -> np.ndarray:
    import pandas as pd
    return pd.Series(m).rolling(w, center=True, min_periods=max(1, w // 4)).median().to_numpy()


def host_stats(t: np.ndarray, x: np.ndarray, t0: float) -> dict:
    """Reference statistics from [t0 - 28 d, t0). `t` in epoch seconds."""
    sel = (t >= t0 - REF_DAYS * DAY) & (t < t0)
    tr, xr = t[sel], x[sel].astype(np.float64)
    m5 = _bin_means(tr, xr, 300.0)
    r5 = m5 - _rolling_median(m5, 288)
    r5 = r5[np.isfinite(r5)]
    sigma = float(1.4826 * np.median(np.abs(r5 - np.median(r5)))) if r5.size else 0.0
    if sigma == 0.0 and r5.size:  # heavily quantised channels: fall back to the plain std
        sigma = float(np.std(r5))

    # periodicity on detrended 1-min means
    m1 = _bin_means(tr, xr, 60.0)
    d1 = m1 - _rolling_median(m1, 1440)
    d1 = np.where(np.isfinite(d1), d1, 0.0)
    d1 = d1 - d1.mean()
    period_s, ac_peak = 0.0, 0.0
    if d1.std() > 0:
        f = np.fft.rfft(d1, 2 * d1.size)
        ac = np.fft.irfft(f * np.conj(f))[: d1.size]
        ac = ac / ac[0]
        neg = np.flatnonzero(ac < 0)
        if neg.size:
            lag = np.arange(ac.size)
            w = (lag > neg[0]) & (lag >= 20) & (lag <= 1440)
            if w.any():
                k = int(lag[w][np.argmax(ac[w])])
                ac_peak = float(ac[k])
                if ac_peak >= 0.3:
                    # refine on 1-s resolution with a parabolic fit around the peak
                    if 1 <= k < ac.size - 1:
                        y0, y1, y2 = ac[k - 1], ac[k], ac[k + 1]
                        den = y0 - 2 * y1 + y2
                        off = 0.5 * (y0 - y2) / den if den != 0 else 0.0
                    else:
                        off = 0.0
                    period_s = float((k + off) * 60.0)

    profile = np.zeros(N_PHASE)
    amp = 0.0
    if period_s > 0:
        # The cycle is not phase-stable over weeks (its period wanders by 1-3 %), so a
        # 28-day profile averages itself out. Estimate it on the last PROFILE_DAYS before
        # t0, refining the period by maximising the profile amplitude within +-3 %.
        tb = np.floor(tr[0] / 60.0) * 60.0 + 60.0 * np.arange(m1.size) + 30.0
        recent = (tb >= t0 - PROFILE_DAYS * DAY) & np.isfinite(m1 - _rolling_median(m1, 1440))
        tb_r, d_r = tb[recent], d1[recent]
        best = (-1.0, period_s, profile)
        for P in period_s * np.linspace(0.97, 1.03, 121):
            kb = np.minimum((np.mod((tb_r - t0) / P, 1.0) * N_PHASE).astype(int), N_PHASE - 1)
            c = np.bincount(kb, minlength=N_PHASE)
            prof = np.bincount(kb, d_r, minlength=N_PHASE) / np.maximum(c, 1)
            prof -= prof.mean()
            a = (np.percentile(prof, 95) - np.percentile(prof, 5)) / 2
            if a > best[0]:
                best = (a, P, prof)
        amp, period_s, profile = float(best[0]), float(best[1]), best[2]
    return {"sigma": sigma, "period_s": period_s, "ac_peak": ac_peak, "profile": profile, "amp": amp}


def _profile_at(profile: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """Circular linear interpolation of the seasonal profile."""
    p = np.mod(phase, 1.0) * N_PHASE - 0.5
    i0 = np.floor(p).astype(int)
    w = p - i0
    return (1 - w) * profile[i0 % N_PHASE] + w * profile[(i0 + 1) % N_PHASE]


def _centred_mean(t: np.ndarray, x: np.ndarray, half_s: float) -> np.ndarray:
    c = np.concatenate([[0.0], np.cumsum(x)])
    lo = np.searchsorted(t, t - half_s, "left")
    hi = np.searchsorted(t, t + half_s, "right")
    return (c[hi] - c[lo]) / np.maximum(hi - lo, 1)


def inject(t: np.ndarray, x: np.ndarray, t0: float, kind: str, mag: float, sign: float, stats: dict) -> np.ndarray:
    """Return a modified copy of `x` (native samples, epoch seconds `t`)."""
    y = np.asarray(x, np.float64).copy()
    post = t >= t0
    if not post.any() or kind == "null":
        return y
    tp = t[post]
    dt = tp - t0
    sig, P, S = stats["sigma"], stats["period_s"], stats["profile"]
    if kind == "level":
        y[post] += sign * mag * sig
    elif kind == "ramp":
        y[post] += sign * mag * sig * dt / DAY
    elif kind == "variance":
        sm = _centred_mean(t, y, 900.0)[post]
        y[post] = sm + mag * (y[post] - sm)
    elif kind in ("amplitude", "phase", "period"):
        if P <= 0:
            raise ValueError(f"{kind} change needs a periodic host")
        ph = dt / P
        base = _profile_at(S, ph)
        if kind == "amplitude":
            y[post] += sign * mag * base
        elif kind == "phase":
            y[post] += _profile_at(S, ph + sign * mag) - base
        else:  # period: the cycle runs (1 + e) times slower (or faster for sign < 0)
            y[post] += _profile_at(S, dt / (P * (1 + sign * mag))) - base
    else:
        raise ValueError(kind)
    return _hold_like(x, y, post)


def _hold_like(x: np.ndarray, y: np.ndarray, post: np.ndarray) -> np.ndarray:
    """Keep the host's sample-and-hold structure: the injected delta only changes where `x` does.

    Most Mission 2 channels repeat their value between updates (98 % of consecutive samples are
    equal on the periodic channels). A smooth delta would put variation inside those held runs,
    an artefact any variance or native-resolution detector picks up regardless of the change size.
    """
    x = np.asarray(x, np.float64)
    i = np.flatnonzero(post)
    d = y[i] - x[i]
    new_run = np.ones(len(i), bool)
    new_run[1:] = (x[i[1:]] != x[i[:-1]]) | (np.diff(i) > 1)
    d = d[np.maximum.accumulate(np.where(new_run, np.arange(len(i)), 0))]
    out = x.copy()
    out[i] = x[i] + d
    return out


# change grid: kind -> magnitudes (units in the module docstring)
CHANGES = {
    "ramp": (0.25, 0.5, 1.0, 2.0),      # sigma per day
    "level": (0.25, 0.5, 1.0, 2.0),     # sigma
    "variance": (1.25, 1.5, 2.0),       # factor on the short-term deviations
    "amplitude": (0.1, 0.25, 0.5),      # fraction of the seasonal profile
    "period": (0.01, 0.03, 0.10),       # relative period change
    "phase": (0.05, 0.15, 0.45),        # fraction of a period
}
PERIODIC_KINDS = ("amplitude", "period", "phase")
