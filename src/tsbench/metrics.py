"""Forecast and anomaly-detection metrics for irregularly sampled telemetry.

Forecast metrics
----------------
MASE / WQL as used in GIFT-Eval are undefined or explode on telemetry: many channels
are constant for hours (MASE scale = 0) or sit near zero (WQL divides by sum |y|).
We therefore normalise errors by a fixed per-channel scale (robust std of the channel
over the fit period) and, more importantly, report every model RELATIVE to the naive
baseline on exactly the same windows (skill = 1 - err_model / err_naive).

    nMAE   = mean |y - median| / scale
    nCRPS  = mean_q 2 * pinball_q(y, Q_q) / scale    (21-quantile CRPS approximation)
    cov80  = P(Q_0.1 <= y <= Q_0.9),  cov98 = P(Q_0.01 <= y <= Q_0.99)

Anomaly-detection metrics
-------------------------
Everything is computed on TIME INTERVALS, not row counts, because the native sampling
is irregular. Alarms are contiguous runs of flagged samples; each run becomes the
interval [t_first, t_last + dt] (dt = channel median sampling period).

- Corrected event-wise F0.5, after the ESA-ADB paper (Kotowski et al. 2024, eqs. 1-2):
  Pr = hits/(hits+FP) * TNR_t, Rec = detected events / events, TNR_t measured in
  seconds of nominal time left unflagged. `hits` are ALARMS that touch an event; the paper
  counts detected EVENTS, so ours is higher when one event raises several alarms. For
  figures comparable with the paper use the official code (tsbench.esa_adb).
- Recall at a false-alarm budget: fraction of events detected when the threshold is
  set so that at most k false-alarm segments per day are raised. This is the
  operationally meaningful number (an operator tolerates ~1 false alarm per day).
- Sample-level AUC-PR (threshold-free, but dominated by long events).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score

from tsbench.models import QUANTILE_LEVELS

Q = np.asarray(QUANTILE_LEVELS)
I01, I10, I50, I90, I99 = (QUANTILE_LEVELS.index(q) for q in (0.01, 0.1, 0.5, 0.9, 0.99))


# ============================================================ forecasting


def pinball(y: np.ndarray, qf: np.ndarray) -> np.ndarray:
    """y (...,), qf (..., Q) -> (..., Q) pinball loss."""
    d = y[..., None] - qf
    return np.maximum(Q * d, (Q - 1) * d)


def forecast_errors(y: np.ndarray, qf: np.ndarray, scale: float) -> dict:
    """Per-window forecast scores. y (H,), qf (H, Q). NaN targets ignored."""
    ok = np.isfinite(y)
    if not ok.any():
        return {}
    y, qf = y[ok], qf[ok]
    s = max(scale, 1e-12)
    return {
        "nmae": float(np.mean(np.abs(y - qf[:, I50])) / s),
        "ncrps": float(np.mean(2 * pinball(y, qf)) / s),
        "cov80": float(np.mean((y >= qf[:, I10]) & (y <= qf[:, I90]))),
        "cov98": float(np.mean((y >= qf[:, I01]) & (y <= qf[:, I99]))),
        "n": int(ok.sum()),
    }


# ============================================================ anomaly scores


def anomaly_scores(y: np.ndarray, qf: np.ndarray, kind: str, scale: float) -> np.ndarray:
    """Per-sample nonconformity score from a quantile forecast. y (N,), qf (N, Q).

    kind:
      'exceed98' : distance outside the 98% interval, in units of interval width
      'exceed80' : same with the 80% interval
      'zmed'     : |y - median| / (Q90 - Q10)       (ignores the tails)
      'crps'     : sample CRPS / channel scale     (uses the whole distribution)
    A floor of 1e-3 * channel scale on the width avoids infinite scores when the model
    predicts a degenerate (flat) distribution on constant channels.
    """
    floor = 1e-3 * max(scale, 1e-12)
    if kind in ("exceed98", "exceed80"):
        lo, hi = (I01, I99) if kind == "exceed98" else (I10, I90)
        w = np.maximum(qf[:, hi] - qf[:, lo], floor)
        return np.maximum.reduce([y - qf[:, hi], qf[:, lo] - y, np.zeros_like(y)]) / w
    if kind == "zmed":
        return np.abs(y - qf[:, I50]) / np.maximum(qf[:, I90] - qf[:, I10], floor)
    if kind == "crps":
        return np.mean(2 * pinball(y, qf), axis=-1) / max(scale, 1e-12)
    raise ValueError(kind)


# ============================================================ intervals


def _to_s(t) -> np.ndarray:
    return np.asarray(t).astype("datetime64[us]").astype(np.int64) / 1e6


def merge_intervals(iv: np.ndarray) -> np.ndarray:
    """(n, 2) seconds -> merged, sorted (m, 2)."""
    if len(iv) == 0:
        return np.zeros((0, 2))
    iv = iv[np.argsort(iv[:, 0])]
    out = [iv[0].copy()]
    for s, e in iv[1:]:
        if s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append(np.array([s, e]))
    return np.asarray(out)


def total_length(iv: np.ndarray) -> float:
    return float(np.sum(iv[:, 1] - iv[:, 0])) if len(iv) else 0.0


def intersect_length(a: np.ndarray, b: np.ndarray) -> float:
    """Total overlap of two merged interval sets."""
    i = j = 0
    tot = 0.0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i, 0], b[j, 0]), min(a[i, 1], b[j, 1])
        if hi > lo:
            tot += hi - lo
        if a[i, 1] < b[j, 1]:
            i += 1
        else:
            j += 1
    return tot


def alarm_intervals(flags: np.ndarray, times_s: np.ndarray, dt: float, merge_gap_s: float = 0.0) -> np.ndarray:
    """Contiguous runs of flagged samples -> (n, 2) [t_first, t_last + dt]."""
    if not flags.any():
        return np.zeros((0, 2))
    p = np.concatenate([[0], flags.astype(np.int8), [0]])
    d = np.diff(p)
    st, en = np.where(d == 1)[0], np.where(d == -1)[0] - 1
    iv = np.stack([times_s[st], times_s[en] + dt], axis=1)
    if merge_gap_s > 0 and len(iv) > 1:
        iv = merge_intervals(np.stack([iv[:, 0], iv[:, 1] + merge_gap_s], 1))
        iv[:, 1] -= merge_gap_s
    return iv


# ============================================================ event-wise


def _overlap_with(a: np.ndarray, b_merged: np.ndarray) -> float:
    """Total overlap between intervals `a` (disjoint) and merged intervals `b` (few)."""
    tot = 0.0
    for s, e in b_merged:
        tot += float(np.clip(np.minimum(a[:, 1], e) - np.maximum(a[:, 0], s), 0, None).sum())
    return tot


def event_wise_corrected(
    alarms: np.ndarray, events: np.ndarray, event_ids: np.ndarray, span: tuple[float, float], beta: float = 0.5,
) -> dict:
    """Corrected event-wise F-beta on time intervals (vectorised).

    alarms : (n, 2) alarm intervals (s)
    events : (m, 2) annotated segments (s); event_ids (m,) groups segments into events
             (a multi-segment / multi-channel annotation counts once)
    span   : (t0, t1) evaluated time range
    """
    t0, t1 = span
    if len(alarms):
        alarms = np.asarray(alarms, float)
        # Alarms outside the span must go before clipping: clipped, they would stay as empty intervals on its edges and count as alarms.
        alarms = np.clip(alarms[(alarms[:, 1] > t0) & (alarms[:, 0] < t1)], t0, t1)
        if len(alarms) > 1 and not np.all(alarms[1:, 0] > alarms[:-1, 1]):
            alarms = merge_intervals(alarms)
    else:
        alarms = np.zeros((0, 2))
    events = np.asarray(events, float).reshape(-1, 2)
    # Clip annotations to the evaluated span: an event longer than the window must not
    # make the nominal time negative (it would corrupt TNR_t, and the pooled score).
    events = np.clip(events, t0, t1)
    ev_m = merge_intervals(events[events[:, 1] > events[:, 0]]) if len(events) else np.zeros((0, 2))

    if len(alarms) and len(ev_m):
        # alarm hits if some merged event starts before its end and ends after its start
        k = np.searchsorted(ev_m[:, 0], alarms[:, 1], "right") - 1
        hit = (k >= 0) & (ev_m[np.maximum(k, 0), 1] >= alarms[:, 0])
        j = np.searchsorted(alarms[:, 0], events[:, 1], "right") - 1
        seg_det = (j >= 0) & (alarms[np.maximum(j, 0), 1] >= events[:, 0])
        det_ids = set(np.asarray(event_ids)[seg_det].tolist())
    else:
        hit = np.zeros(len(alarms), bool)
        det_ids = set()
    n_ev = len(np.unique(event_ids)) if len(event_ids) else 0
    rec = len(det_ids) / n_ev if n_ev else 0.0
    raw_pr = float(hit.mean()) if len(alarms) else 0.0
    alarm_s = total_length(alarms)
    nominal = (t1 - t0) - total_length(ev_m)
    fp_time = alarm_s - (_overlap_with(alarms, ev_m) if len(alarms) else 0.0)
    tnr = 1 - fp_time / nominal if nominal > 0 else 0.0
    pr = raw_pr * tnr
    b2 = beta**2
    f = (1 + b2) * pr * rec / (b2 * pr + rec) if pr + rec > 0 else 0.0
    days = (t1 - t0) / 86400
    n_fa = int((~hit).sum())
    return {
        "f05": f, "precision": pr, "raw_precision": raw_pr, "recall": rec, "tnr_t": tnr,
        "n_events": n_ev, "n_detected": len(det_ids), "n_alarms": len(alarms),
        "n_false_alarms": n_fa, "false_alarms_per_day": n_fa / days if days else 0.0,
        "alarm_time_frac": alarm_s / (t1 - t0) if t1 > t0 else 0.0,
        "nominal_s": nominal, "fp_s": fp_time, "span_s": t1 - t0, "n_hits": int(hit.sum()), "alarm_s": alarm_s,
    }


def pool_event_wise(per_episode: list[dict], beta: float = 0.5) -> dict:
    """Pool raw counts of several independent episodes into one corrected event-wise score."""
    s = {k: sum(r[k] for r in per_episode) for k in
         ("n_events", "n_detected", "n_alarms", "n_hits", "n_false_alarms", "nominal_s", "fp_s", "span_s",
                   "alarm_s")}
    rec = s["n_detected"] / s["n_events"] if s["n_events"] else 0.0
    raw_pr = s["n_hits"] / s["n_alarms"] if s["n_alarms"] else 0.0
    tnr = 1 - s["fp_s"] / s["nominal_s"] if s["nominal_s"] > 0 else 0.0
    pr = raw_pr * tnr
    b2 = beta**2
    f = (1 + b2) * pr * rec / (b2 * pr + rec) if pr + rec > 0 else 0.0
    return {**s, "f05": f, "precision": pr, "raw_precision": raw_pr, "recall": rec, "tnr_t": tnr,
            "false_alarms_per_day": s["n_false_alarms"] / (s["span_s"] / 86400) if s["span_s"] else 0.0,
            "alarm_time_frac": s["alarm_s"] / s["span_s"] if s["span_s"] else 0.0}


def threshold_sweep(score_fn_alarms, thresholds: np.ndarray, events, event_ids, span, ignore=None) -> list[dict]:
    """score_fn_alarms(thr) -> alarm intervals. Returns metrics for each threshold."""
    out = []
    for thr in thresholds:
        r = event_wise_corrected(score_fn_alarms(thr), events, event_ids, span, ignore)
        r["threshold"] = float(thr)
        out.append(r)
    return out


def summarize_sweep(sweep: list[dict], fa_budgets=(0.1, 1.0, 5.0)) -> dict:
    """Best (oracle) F0.5 + recall at false-alarm budgets from a threshold sweep."""
    if not sweep:
        return {}
    best = max(sweep, key=lambda r: (r["f05"], r["threshold"]))
    out = {"oracle_f05": best["f05"], "oracle_thr": best["threshold"], "oracle_recall": best["recall"],
           "oracle_precision": best["precision"], "oracle_fa_day": best["false_alarms_per_day"]}
    for b in fa_budgets:
        ok = [r for r in sweep if r["false_alarms_per_day"] <= b]
        out[f"recall_at_{b:g}fa_day"] = max((r["recall"] for r in ok), default=0.0)
    return out


def sample_auc_pr(scores: np.ndarray, labels: np.ndarray) -> float:
    ok = np.isfinite(scores)
    if labels[ok].sum() == 0 or labels[ok].all():
        return float("nan")
    return float(average_precision_score(labels[ok], scores[ok]))


def online_quantile_threshold(
    scores: np.ndarray, times_s: np.ndarray, k: float = 1.0, window_s: float = 12 * 3600, q: float = 0.999,
    warmup_s: float = 6 * 3600, floor: float = 0.1, step: int = 128,
) -> np.ndarray:
    """Causal, label-free adaptive threshold for every sample (alarm if score > thr).

    thr[t] = k * max(Q_q(past non-alarmed scores in [t - window_s, t)), floor), recomputed
    every `step` samples from scores already observed; +inf during the first `warmup_s`
    (no alarms until the channel has history). Samples that raised an alarm are kept out
    of the history, otherwise a sustained anomaly lifts its own threshold within a few
    samples and masks itself (and whatever follows) for a whole window. k is fixed a
    priori; `floor` (in forecast-interval widths for exceed* scores) stops a perfectly
    calibrated quiet channel from alarming on tiny exceedances.
    """
    n = len(scores)
    thr = np.full(n, np.inf)
    flagged = np.zeros(n, bool)
    t0 = times_s[0]
    for j in range(0, n, step):
        tj = times_s[j]
        if tj - t0 >= warmup_s:
            lo = np.searchsorted(times_s, tj - window_s, "left")
            past = scores[lo:j][~flagged[lo:j]]
            if past.size:
                r = int(np.ceil(q * (past.size - 1)))  # order statistic: cheaper than np.quantile
                thr[j : j + step] = k * max(float(np.partition(past, r)[r]), floor)
        flagged[j : j + step] = scores[j : j + step] > thr[j : j + step]
    return thr
