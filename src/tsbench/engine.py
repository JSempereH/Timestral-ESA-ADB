"""Rolling-origin forecasting of one channel at its native sampling.

Native sampling, no resampling
------------------------------
Timestral consumes a sequence of equally spaced steps and has no notion of timestamps.
Every native sample keeps its own value; we only decide how sample ORDER maps to model
steps:

- ``gap_policy="concat"``: step k = k-th native sample. Communication gaps vanish (the
  model sees the sample before and after the gap as consecutive).
- ``gap_policy="nan"`` (default): step k = k-th native sample, but a gap longer than
  ``gap_factor`` x median period inserts round(gap / period) - 1 missing (NaN) steps,
  capped at ``max_fill``. No value is interpolated or moved; the model is just told
  that data are missing there.

Forecasts are made from origins spaced ``stride`` steps apart (default: horizon), each
predicting the next ``horizon`` steps from the previous ``context`` steps. All origins of
a run are independent, so they are batched together.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def virtual_positions(times_s: np.ndarray, gap_policy: str, gap_factor: float = 5.0, max_fill: int = 2048):
    """Model-step index of every native sample, and the median sampling period."""
    dt = np.diff(times_s)
    period = float(np.median(dt)) if dt.size else 1.0
    if gap_policy == "concat" or dt.size == 0:
        return np.arange(times_s.size), period
    steps = np.ones_like(dt)
    gap = dt > gap_factor * period
    steps[gap] = np.minimum(np.round(dt[gap] / period), max_fill + 1)
    return np.concatenate([[0], np.cumsum(steps)]).astype(np.int64), period


def aggregate(times_s: np.ndarray, values: np.ndarray, bin_s: float):
    """Causal fixed-width bins on the absolute time grid.

    Bin b covers [b * bin_s, (b + 1) * bin_s) and only exists once it has closed, so a
    forecast origin at bin b uses bins < b. Returns (bin index, mean, std, count) for every
    bin between the first and the last sample; empty bins are NaN.
    """
    b = np.floor(np.asarray(times_s, np.float64) / bin_s).astype(np.int64)
    b0 = int(b[0])
    k = b - b0
    n = int(k[-1]) + 1
    v = np.asarray(values, np.float64)
    cnt = np.bincount(k, minlength=n)
    s1 = np.bincount(k, v, minlength=n)
    # Spread from deviations to the first sample of each bin: exactly 0 on constant bins. The textbook
    # E[v^2] - E[v]^2 leaves rounding noise (~1e-8 |v|) that differs between raw and injected series.
    d = v - v[np.searchsorted(k, k, "left")]
    d1 = np.bincount(k, d, minlength=n)
    d2 = np.bincount(k, d * d, minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s1 / cnt
        std = np.sqrt(np.maximum(d2 / cnt - (d1 / cnt) ** 2, 0.0))
    return np.arange(b0, b0 + n), mean, std, cnt


def forecast_at(model, series: np.ndarray, origins: np.ndarray, context: int, horizon: int, batch: int = 16,
                min_context_obs: int = 32):
    """Forecasts from explicit origins of a regular series (NaN = missing).

    Origin o uses series[o - context : o] and predicts series[o : o + horizon]. Returns
    (F (n, horizon, Q) float32 with NaN rows where the context was too empty, embeddings
    (n, d) or None).
    """
    series = np.asarray(series, np.float32)
    origins = np.asarray(origins, np.int64)
    F = None
    E = None
    for i in range(0, len(origins), batch):
        ob = origins[i : i + batch]
        ctx = np.full((len(ob), 1, context), np.nan, np.float32)
        for j, o in enumerate(ob):
            lo = max(0, o - context)
            ctx[j, 0, context - (o - lo):] = series[lo:o]
        ok = np.isfinite(ctx[:, 0]).sum(-1) >= min_context_obs
        if not ok.any():
            continue
        qf = model.forecast(ctx[ok], horizon)[:, 0]
        if F is None:
            F = np.full((len(origins), horizon, qf.shape[-1]), np.nan, np.float32)
        F[i + np.flatnonzero(ok)] = qf
        emb = getattr(model, "last_embeddings", None)
        if getattr(model, "capture_embeddings", False) and emb is not None:
            if E is None:
                E = np.full((len(origins), emb.shape[-1]), np.nan, np.float32)
            E[i + np.flatnonzero(ok)] = emb[:, 0]
    if F is None:
        F = np.full((len(origins), horizon, 21), np.nan, np.float32)
    return F, E


@dataclass
class RollingResult:
    qf: np.ndarray          # (n, Q) quantile forecast for every evaluated native sample
    valid: np.ndarray       # (n,) bool: a forecast exists for this sample
    n_origins: int
    n_model_steps: int      # forecast steps actually computed (cost proxy)
    origin_index: np.ndarray | None = None  # (n_origins,) native sample index of each origin
    emb: np.ndarray | None = None           # (n_origins, d) context embedding per origin


def rolling_forecast(
    model, values: np.ndarray, times_s: np.ndarray, eval_start: int, eval_end: int, context: int,
    horizon: int, stride: int | None = None, gap_policy: str = "nan", min_context_obs: int = 32,
    batch: int = 16, covariates: np.ndarray | None = None,
) -> RollingResult:
    """Forecast samples [eval_start, eval_end) of `values` (native order).

    `values` must include enough history before `eval_start` to fill `context` steps.
    `values` may be (V, n): the V series are forecast jointly as one multivariate series and
    the result is for row 0 (the target). `covariates` (C, n) aligned to `values` are passed
    as Timestral past covariates.
    """
    values = np.asarray(values)
    vals2 = values[None] if values.ndim == 1 else values
    stride = stride or horizon
    # Cap the NaN fill at a quarter of the context so pre-gap history stays visible.
    pos, _ = virtual_positions(times_s, gap_policy, max_fill=max(1, context // 4))
    n_virtual = int(pos[-1]) + 1
    series = np.full((vals2.shape[0], n_virtual), np.nan, np.float32)
    series[:, pos] = vals2
    cov_series = None
    if covariates is not None:
        cov_series = np.full((covariates.shape[0], n_virtual), np.nan, np.float32)
        cov_series[:, pos] = covariates

    # Origins are anchored on native samples: each origin sits on the first sample not
    # covered by the previous one, so a gap re-anchors on the first post-gap sample.
    origins_l, origin_i = [], {}
    i = eval_start
    while i < eval_end:
        o = int(pos[i])
        origins_l.append(o)
        origin_i[o] = i
        i = int(np.searchsorted(pos, o + stride, "left"))
    origins = np.asarray(origins_l, dtype=np.int64)

    q_count = None
    out_q: dict[int, np.ndarray] = {}
    out_e: dict[int, np.ndarray] = {}
    for i in range(0, len(origins), batch):
        ob = origins[i : i + batch]
        ctx = np.full((len(ob), series.shape[0], context), np.nan, np.float32)
        cov = None if cov_series is None else np.full((len(ob), cov_series.shape[0], context), np.nan, np.float32)
        for j, o in enumerate(ob):
            lo = max(0, o - context)
            ctx[j, :, context - (o - lo):] = series[:, lo:o]
            if cov is not None:
                cov[j, :, context - (o - lo):] = cov_series[:, lo:o]
        ok = np.isfinite(ctx[:, 0]).sum(-1) >= min_context_obs
        if not ok.any():
            continue
        kw = {"past_covariates": cov[ok]} if cov is not None else {}
        qf = model.forecast(ctx[ok], horizon, **kw)[:, 0]  # (b, H, Q)
        q_count = qf.shape[-1]
        for o, f in zip(ob[ok], qf):
            out_q[int(o)] = f
        emb = getattr(model, "last_embeddings", None)
        if getattr(model, "capture_embeddings", False) and emb is not None:
            for o, e in zip(ob[ok], emb[:, 0]):
                out_e[int(o)] = e

    n = eval_end - eval_start
    q_count = q_count or 21
    res = np.full((n, q_count), np.nan, np.float32)
    valid = np.zeros(n, bool)
    if out_q:
        okeys = np.array(sorted(out_q))
        sp = pos[eval_start:eval_end]
        k = np.searchsorted(okeys, sp, "right") - 1
        inside = (k >= 0)
        lead = np.where(inside, sp - okeys[np.maximum(k, 0)], horizon)
        lead = np.minimum(lead, horizon)
        inside &= lead < horizon
        F = np.stack([out_q[int(o)] for o in okeys])  # (n_orig, H, Q)
        res[inside] = F[k[inside], lead[inside]]
        valid = inside
    okeys_all = sorted(out_q)
    emb_arr = np.stack([out_e[o] for o in okeys_all]) if out_e else None
    return RollingResult(qf=res, valid=valid, n_origins=len(out_q), n_model_steps=len(out_q) * horizon,
                         origin_index=np.array([origin_i[o] for o in okeys_all], np.int64), emb=emb_arr)
