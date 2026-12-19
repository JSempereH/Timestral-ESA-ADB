"""Forecasters with one common interface.

    forecast(context: (B, V, T) float array, NaN = missing, horizon: int) -> (B, V, H, Q)

All forecasters return the same 21 quantile levels Timestral uses, so forecast metrics
and anomaly scores are computed identically for Timestral and for the baselines. The
baselines are not decoration: telemetry is dominated by flat, step-like and slowly
drifting channels on which "repeat the last value" is very hard to beat, so a
foundation model only earns its cost if it beats them.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

# Hugging Face revisions the benchmark was run with (scripts/download_models.py fetches these).
MODEL_REVISIONS: dict[str, str] = {
    "5M": "bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f",
    "28M": "49b26409ac87b5935539a5d8ffe7f397b720db47",
    "123M": "5a147287addda85f6acd8da3fb8858fe9af7e8f7",
    "209M": "9874d252ab0aae16f7f7c999f98f98d6ad7d8365",
}

QUANTILE_LEVELS: tuple[float, ...] = (
    0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
    0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99,
)
TIMESTRAL_SIZES = ("5M", "28M", "123M", "209M")


def _last_observed(x: np.ndarray) -> np.ndarray:
    """(B, V, T) -> (B, V) last finite value (0 if none)."""
    finite = np.isfinite(x)
    idx = np.where(finite, np.arange(x.shape[-1]), -1).max(axis=-1)
    out = np.take_along_axis(np.nan_to_num(x), np.maximum(idx, 0)[..., None], axis=-1)[..., 0]
    return np.where(idx >= 0, out, 0.0)


@dataclass
class NaiveEmpirical:
    """Last observed value + empirical quantiles of h-step changes within the context.

    Q_p(y[t+h]) = y[t] + Q_p({x[s+h] - x[s]} over the last `lookback` context steps).
    Costs microseconds per series; a strong baseline for piecewise-constant telemetry.
    """

    lookback: int = 4096
    name: str = "naive-empirical"

    def forecast(self, context: np.ndarray, horizon: int) -> np.ndarray:
        x = np.asarray(context, dtype=np.float64)[..., -self.lookback :]
        b, v, t = x.shape
        last = _last_observed(x)
        q = np.asarray(QUANTILE_LEVELS)
        # Quantiles of h-step changes on ~12 log-spaced horizons, linearly interpolated
        # in between (the spread grows smoothly with h); exact for horizon <= 4.
        hs = np.unique(np.round(np.geomspace(1, horizon, num=min(horizon, 12))).astype(int))
        has_nan = not np.isfinite(x).all()
        qgrid = np.zeros((len(hs), b, v, len(q)))
        for k, h in enumerate(hs):
            if h < t:
                d = x[..., h:] - x[..., :-h]
                with np.errstate(all="ignore"):
                    qs = np.nanquantile(d, q, axis=-1) if has_nan else np.quantile(d, q, axis=-1)
                qgrid[k] = np.nan_to_num(np.moveaxis(qs, 0, -1))
        steps = np.arange(1, horizon + 1)
        idx = np.clip(np.searchsorted(hs, steps), 1, len(hs) - 1) if len(hs) > 1 else np.zeros(horizon, int)
        if len(hs) > 1:
            lo, hi = hs[idx - 1], hs[idx]
            w = ((steps - lo) / np.maximum(hi - lo, 1)).clip(0, 1)[:, None, None, None]
            qh = (1 - w) * qgrid[idx - 1] + w * qgrid[idx]  # (H, B, V, Q)
        else:
            qh = np.repeat(qgrid[:1], horizon, axis=0)
        return last[:, :, None, None] + np.moveaxis(qh, 0, 2)


@dataclass
class ContextClimatology:
    """Constant forecast: empirical quantiles of the context values themselves.

    Equivalent to an adaptive limit check (the classic out-of-limits monitoring that
    operations teams already run), learnt from the recent context.
    """

    lookback: int = 4096
    name: str = "climatology"

    def forecast(self, context: np.ndarray, horizon: int) -> np.ndarray:
        x = np.asarray(context, dtype=np.float64)[..., -self.lookback :]
        with np.errstate(all="ignore"):
            qs = np.nan_to_num(np.moveaxis(np.nanquantile(x, QUANTILE_LEVELS, axis=-1), 0, -1))
        return np.repeat(qs[:, :, None, :], horizon, axis=2)


class TimestralModel:
    """Thin wrapper around `timestral.TimestralForecaster` exposing the knobs we sweep."""

    def __init__(
        self,
        size: str = "28M",
        max_context: int | None = None,
        symmetric_averaging: bool = True,
        clip_nonnegative: bool = True,
        threads: int | None = None,
        batch_size: int = 16,
        normalize: bool = True,
    ) -> None:
        import torch
        from timestral import TimestralForecaster

        if threads:
            torch.set_num_threads(threads)
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        self.size = size
        self.f = TimestralForecaster.from_pretrained(
            f"mistralai/Timestral-{size}", max_context=max_context, revision=MODEL_REVISIONS[size])
        assert tuple(self.f.quantile_levels) == QUANTILE_LEVELS, self.f.quantile_levels
        self.symmetric_averaging = symmetric_averaging
        self.clip_nonnegative = clip_nonnegative
        self.batch_size = batch_size
        self.normalize = normalize
        self.capture_embeddings = False
        self.last_embeddings: np.ndarray | None = None
        self._emb_want = False
        self._emb_buf = None
        self._emb_hooked = False
        self.name = f"timestral-{size}" + ("" if symmetric_averaging else "-nosym") + ("" if normalize else "-raw")

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.f.model.parameters())

    @staticmethod
    def _affine(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per-row location (median) and scale (std) over the time axis, NaN-aware.

        Timestral's internal scaler clamps the std at `minimum_scale` = 1e-6, so a
        channel with values ~1e-11 (several in ESA-ADB Mission 2) looks constant to the
        model and its quantiles blow up when mapped back. Standardising first makes the
        forecast independent of physical units.
        """
        with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore", RuntimeWarning)
            loc = np.nanmedian(x, axis=-1, keepdims=True)
            sc = np.nanstd(x, axis=-1, keepdims=True)
        loc = np.nan_to_num(loc)
        fallback = np.where(np.abs(loc) > 0, np.abs(loc), 1.0)
        sc = np.where(np.isfinite(sc) & (sc > 0), sc, fallback)
        return loc, sc

    def enable_embeddings(self, n_patches: int = 4) -> None:
        """Make every `forecast` call also set `last_embeddings` (B, V, d_model + 2).

        The vector is the mean of the transformer's last-layer output over the last
        `n_patches` context patches (first pass only, i.e. not the mirrored pass of the
        symmetric averaging), followed by the input location and log-scale used for
        standardisation. Timestral normalises every patch internally, so the location and
        scale carry the level/spread information the tokens may lose. The hook only reads
        tensors: forecasts are unchanged.
        """
        self.capture_embeddings = True
        self._emb_n = n_patches
        if self._emb_hooked:
            return

        def hook(module, args, out):
            if not self._emb_want:
                return
            enc = getattr(args[1], "enc_len", None) if len(args) > 1 else None
            h = out[:, :enc] if enc is not None else out
            self._emb_buf = h[:, -self._emb_n :].mean(1).float().cpu().numpy()
            self._emb_want = False

        self.f.model.transformer.register_forward_hook(hook)
        self._emb_hooked = True

    def forecast(self, context: np.ndarray, horizon: int, past_covariates: np.ndarray | None = None) -> np.ndarray:
        x = np.asarray(context, dtype=np.float64)
        if x.ndim == 2:
            x = x[:, None]
        outs, embs = [], []
        for i in range(0, x.shape[0], self.batch_size):
            xb = x[i : i + self.batch_size]
            kw = {}
            if past_covariates is not None:
                cb = np.asarray(past_covariates[i : i + self.batch_size], dtype=np.float64)
                if self.normalize:
                    cl, cs = self._affine(cb)
                    cb = (cb - cl) / cs
                kw["past_covariates"] = cb.astype(np.float32)
            if self.normalize:
                loc, sc = self._affine(xb)
                xin = ((xb - loc) / sc).astype(np.float32)
            else:
                xin = xb.astype(np.float32)
            self._emb_want = self.capture_embeddings
            fc = self.f.forecast(
                xin, prediction_length=horizon, symmetric_averaging=self.symmetric_averaging,
                clip_nonnegative=self.clip_nonnegative and not self.normalize, **kw,
            )
            if self.capture_embeddings:
                b, v = xb.shape[:2]
                e = self._emb_buf.reshape(b, v, -1)
                if self.normalize:
                    extra = np.concatenate([loc, np.log(sc)], axis=-1)  # (b, v, 2)
                else:
                    extra = np.zeros((b, v, 2))
                embs.append(np.concatenate([e, extra], axis=-1).astype(np.float32))
            q = fc.quantiles.double().cpu().numpy()
            if self.normalize:
                q = q * sc[..., None] + loc[..., None]
                if self.clip_nonnegative:  # same rule as Timestral, applied in physical units
                    obs = np.isfinite(xb)
                    nonneg = obs.any(-1) & np.where(obs, xb >= 0, True).all(-1)
                    q = np.where(nonneg[..., None, None], np.maximum(q, 0.0), q)
            outs.append(q)
        self.last_embeddings = np.concatenate(embs, axis=0) if embs else None
        return np.concatenate(outs, axis=0)


def build_model(spec: str, **kw):
    """`spec`: 'naive-empirical', 'climatology', or 'timestral-<size>[-nosym][-raw]'."""
    if spec == "naive-empirical":
        return NaiveEmpirical()
    if spec == "climatology":
        return ContextClimatology()
    if spec.startswith("timestral-"):
        parts = spec.split("-")
        size = parts[1]
        return TimestralModel(size=size, symmetric_averaging="nosym" not in parts, normalize="raw" not in parts, **kw)
    raise ValueError(spec)
