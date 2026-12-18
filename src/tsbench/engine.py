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


@dataclass
class RollingResult:
    qf: np.ndarray          # (n, Q) quantile forecast for every evaluated native sample
    valid: np.ndarray       # (n,) bool: a forecast exists for this sample
    n_origins: int
    n_model_steps: int      # forecast steps actually computed (cost proxy)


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
    origins_l = []
    i = eval_start
    while i < eval_end:
        o = int(pos[i])
        origins_l.append(o)
        i = int(np.searchsorted(pos, o + stride, "left"))
    origins = np.asarray(origins_l, dtype=np.int64)

    q_count = None
    out_q: dict[int, np.ndarray] = {}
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
    return RollingResult(qf=res, valid=valid, n_origins=len(out_q), n_model_steps=len(out_q) * horizon)
