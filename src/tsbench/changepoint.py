"""Sequential change detection and its evaluation (E4).

Every detector turns a stream of standardised scores into CUSUM statistics and raises an
alarm when the largest statistic crosses a threshold h; after an alarm every statistic
restarts at 0 (the usual restart convention for ARL / Lorden-type evaluation).

Components (all with allowance k = 0.5 on unit-variance inputs):
    mean up     S+ = max(0, S+ + z - k)
    mean down   S- = max(0, S- - z - k)
    spread      Sv = max(0, Sv + (z^2 - 1) / sqrt(2) - k)
and any extra one-sided stream (e.g. an embedding distance) the same way.

References are online and lagged: the statistics used to standardise day d come from the
days [d - 8, d - 1), so a slow change is compared with what the channel looked like up to a
day earlier, as an operations team would with a weekly baseline.
"""
from __future__ import annotations

import numpy as np

DAY = 86400.0
K_ALLOW = 0.5


# ---------------------------------------------------------------- references

def daily_reference(t: np.ndarray, v: np.ndarray, lag_days: int = 1, window_days: int = 7,
                    min_n: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Robust (median, scale) of `v` over [day - lag - window, day - lag) for every sample.

    Scale = 1.4826 * MAD, falling back to the std, then to 1 when the window is flat.
    NaN where the window holds fewer than `min_n` finite values.
    """
    day = np.floor(t / DAY).astype(np.int64)
    d0, d1 = int(day.min()), int(day.max())
    med = np.full(d1 - d0 + 1, np.nan)
    sc = np.full(d1 - d0 + 1, np.nan)
    order = np.argsort(day, kind="stable")
    ds = day[order]
    bounds = np.searchsorted(ds, np.arange(d0, d1 + 2))
    for d in range(d0, d1 + 1):
        lo_day, hi_day = d - lag_days - window_days, d - lag_days
        if lo_day < d0:  # not enough history yet
            continue
        w = v[order[bounds[lo_day - d0]:bounds[hi_day - d0]]]
        w = w[np.isfinite(w)]
        if w.size < min_n:
            continue
        m = np.median(w)
        s = 1.4826 * np.median(np.abs(w - m))
        if not s > 0:
            s = np.std(w)
        if not s > 0:
            s = 1.0
        med[d - d0], sc[d - d0] = m, s
    return med[day - d0], sc[day - d0]


def standardise(t: np.ndarray, v: np.ndarray, **kw) -> np.ndarray:
    m, s = daily_reference(t, v, **kw)
    return (v - m) / s


def embedding_scores(t: np.ndarray, E: np.ndarray, lag_days: int = 1, window_days: int = 7,
                     min_n: int = 12, n_pc: int = 5) -> np.ndarray:
    """PCA monitoring distance of each embedding to a lagged daily reference bank.

    The bank for day d is every embedding in [d - lag - window, d - lag), standardised per
    dimension. With far fewer bank points (~30-60) than dimensions (194-386), a full
    covariance is not estimable, so the classic statistical-process-control pair is used:
    Hotelling's T^2 on the first `n_pc` principal components plus the squared prediction
    error (SPE) off that subspace, each normalised by its bank mean. The sum is returned as
    a robust z-score against the bank's own scores, so it is comparable across channels;
    NaN when the bank is too small.
    """
    out = np.full(len(t), np.nan)
    ok = np.isfinite(E).all(1)
    day = np.floor(t / DAY).astype(np.int64)
    for d in np.unique(day):
        cur = (day == d) & ok
        bank = ok & (day >= d - lag_days - window_days) & (day < d - lag_days)
        if not cur.any() or bank.sum() < min_n:
            continue
        B = E[bank].astype(np.float64)
        mu = B.mean(0)
        sd = B.std(0)
        sd[sd == 0] = 1.0
        Bz = (B - mu) / sd
        _, sv, Vt = np.linalg.svd(Bz, full_matrices=False)
        k = min(n_pc, len(sv) - 1)
        V = Vt[:k]
        lam = np.maximum(sv[:k] ** 2 / (len(Bz) - 1), 1e-12)

        def parts(X):
            P = X @ V.T
            t2 = (P * P / lam).sum(1)
            spe = (X * X).sum(1) - (P * P).sum(1)
            return t2, spe

        t2b, speb = parts(Bz)
        t2x, spex = parts((E[cur].astype(np.float64) - mu) / sd)
        db = t2b / max(t2b.mean(), 1e-12) + speb / max(speb.mean(), 1e-12)
        dx = t2x / max(t2b.mean(), 1e-12) + spex / max(speb.mean(), 1e-12)
        m = np.median(db)
        s = 1.4826 * np.median(np.abs(db - m)) or (np.std(db) or 1.0)
        out[cur] = (dx - m) / s
    return out


def pit_z(y: np.ndarray, Q: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Normal score of the probability integral transform of y under quantiles Q (n, q)."""
    from scipy.stats import norm

    lv = np.asarray(levels, np.float64)
    n = len(y)
    u = np.full(n, np.nan)
    ok = np.isfinite(y) & np.isfinite(Q).all(1)
    for i in np.flatnonzero(ok):
        q = Q[i]
        if y[i] <= q[0]:
            u[i] = lv[0] / 2
        elif y[i] >= q[-1]:
            u[i] = 1 - (1 - lv[-1]) / 2
        else:
            u[i] = np.interp(y[i], q, lv)
    return norm.ppf(u)


def residual_z(y: np.ndarray, q25: np.ndarray, q50: np.ndarray, q75: np.ndarray) -> np.ndarray:
    """(y - median) / (IQR / 1.349): ~N(0, 1) for a calibrated Gaussian-like forecast."""
    with np.errstate(invalid="ignore", divide="ignore"):
        s = (q75 - q25) / 1.349
        s = np.where(s > 0, s, np.nan)
        return (y - q50) / s


# ---------------------------------------------------------------- CUSUM

def increments(z: np.ndarray, kinds=("up", "down", "spread")) -> np.ndarray:
    """(n, K) CUSUM increments for one standardised stream; NaN -> 0 (no evidence)."""
    cols = []
    zz = np.where(np.isfinite(z), z, np.nan)
    for k in kinds:
        if k == "up":
            c = zz - K_ALLOW
        elif k == "down":
            c = -zz - K_ALLOW
        elif k == "spread":
            c = (np.clip(zz, -10.0, 10.0) ** 2 - 1) / np.sqrt(2) - K_ALLOW
        elif k == "pos":  # one-sided on an already positive-is-bad score
            c = zz - K_ALLOW
        else:
            raise ValueError(k)
        cols.append(np.nan_to_num(c, nan=0.0))
    return np.stack(cols, -1).astype(np.float32)


def cusum_batch(inc: np.ndarray, thresholds: np.ndarray, start: np.ndarray, onset: np.ndarray | None = None,
                count_from: np.ndarray | None = None):
    """CUSUM with restart for S streams x H thresholds at once.

    inc:   (S, T, K) increments (pad with 0 past each stream's end)
    start: (S,) first step monitored (statistics are 0 before it)
    onset: (S,) step of the change, or None for null streams
    count_from: (S,) first step whose alarms are counted (default: start)

    Returns n_alarms (S, H) counted over [count_from, T), and first_after (S, H): first alarm
    step >= onset (-1 if none), for injected streams.
    """
    S, T, K = inc.shape
    H = len(thresholds)
    th = np.asarray(thresholds, np.float32)[None, :]
    state = np.zeros((S, H, K), np.float32)
    n_alarm = np.zeros((S, H), np.int32)
    first = np.full((S, H), -1, np.int64)
    cf = start if count_from is None else count_from
    for t in range(T):
        live = (start <= t)[:, None, None]
        state = np.where(live, np.maximum(0.0, state + inc[:, t, None, :]), 0.0)
        alarm = state.max(-1) > th
        if alarm.any():
            n_alarm += alarm & (t >= cf)[:, None]
            if onset is not None:
                new = alarm & (first < 0) & (t >= onset)[:, None]
                first[new] = t
            state[alarm] = 0.0
    return n_alarm, first


# ---------------------------------------------------------------- prognostics

def crossing_time(t: np.ndarray, y: np.ndarray, limit: float, direction: float, t_from: float,
                  persist: int = 3) -> float:
    """First time >= t_from at which y stays beyond `limit` for `persist` consecutive points."""
    beyond = (direction * (y - limit) > 0) & (t >= t_from) & np.isfinite(y)
    if persist > 1:
        run = np.convolve(beyond.astype(int), np.ones(persist, int), "full")[: len(beyond)]
        hit = np.flatnonzero(run >= persist)
        return float(t[hit[0] - persist + 1]) if hit.size else np.nan
    hit = np.flatnonzero(beyond)
    return float(t[hit[0]]) if hit.size else np.nan


def theil_sen_crossing(t: np.ndarray, y: np.ndarray, limit: float, direction: float) -> float:
    """Linear (Theil-Sen) extrapolation of (t, y) to the limit; NaN if moving away."""
    from scipy.stats import theilslopes

    ok = np.isfinite(y)
    if ok.sum() < 6:
        return np.nan
    slope, icpt, *_ = theilslopes(y[ok], t[ok])
    if direction * slope <= 0:
        return np.nan
    tc = (limit - icpt) / slope
    return float(tc) if tc >= t[ok][-1] else float(t[ok][-1])


def alpha_lambda(pred_rul: np.ndarray, true_rul: np.ndarray, alpha: float = 0.2) -> np.ndarray:
    """Saxena alpha-lambda criterion per prediction: |pred - true| <= alpha * true."""
    with np.errstate(invalid="ignore"):
        return np.abs(pred_rul - true_rul) <= alpha * true_rul
