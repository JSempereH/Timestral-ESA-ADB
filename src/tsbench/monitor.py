"""Unattended monitor of slow degradation: no labels, no manual tuning, no operator in the loop.

One `Channel` per telemetry channel receives one day at a time (24 hourly means and one noise value) and returns its alarms. Four detectors:

    level   Mann-Kendall trend of the last 28 daily medians
    noise   Mann-Kendall trend of the last 28 daily noise values
    fixed   PCA of 24-h windows fitted once on the first 26 days, never updated: a degradation can never become normal
    refit   the same PCA refitted every week on 26 days that are at least 60 days old and had no alarm

A channel where the PCA has no usable threshold uses a profile by hour of the day instead. Every detector accumulates its score in a CUSUM. Its
threshold is the smallest one that stayed silent during 60 days, plus a margin common to all channels. The margins were set
before this module existed, on the calibration channels of bench_change_athmos.py, for 1 false alarm / 100 days per channel and detector.

`incidents` turns the alarms of all the channels into few incidents. `self_check` tells whether a channel would see a known drift today.
Nothing is ever silenced and nothing acts on the spacecraft.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from tsbench.changepoint import cusum_batch, increments

THRESHOLDS = np.geomspace(2.0, 1e5, 56)          # the grid of the E4 experiments
BRANCHES = {"trend": ("up", "down"), "pca": ("pos",), "profile": ("up", "down", "spread")}


@dataclass(frozen=True)
class Config:
    trend_days: int = 28
    bank_days: int = 26
    calib_days: int = 60
    gap_days: int = 60
    refit_days: int = 7
    look_back: int = 240                          # oldest day a refit may use
    margin: dict = field(default_factory=lambda: {"level": 2, "noise": 3, "pca": 14, "profile": 9})

    @property
    def live(self) -> int:
        """First monitored day."""
        return self.trend_days + self.calib_days


class PCA:
    """T^2 + SPE of 24-h windows, each over its mean on the bank, as a robust z (same as bench_change_baselines.pca_scores)."""
    kind = "pca"

    def __init__(self, W: np.ndarray, hours: np.ndarray, n_pc: int = 5):
        self.mu, sd = W.mean(0), W.std(0)
        self.sd = np.where(sd > 0, sd, 1.0)
        B = (W - self.mu) / self.sd
        ev, U = np.linalg.eigh(B.T @ B)
        self.V, lam = U[:, ::-1][:, :n_pc], np.maximum(ev[::-1][:n_pc], 0)
        self.lam = np.maximum(lam / (len(B) - 1), 1e-12)
        self.unit = (1.0, 1.0)
        t2, spe = self._parts(W)
        self.unit = max(t2.mean(), 1e-12), max(spe.mean(), 1e-12)
        d = t2 / self.unit[0] + spe / self.unit[1]
        self.med = np.median(d)
        self.scale = 1.4826 * np.median(np.abs(d - self.med)) or d.std() or 1.0

    def _parts(self, W):
        X = (W - self.mu) / self.sd
        P = X @ self.V
        return (P * P / self.lam).sum(1), (X * X).sum(1) - (P * P).sum(1)

    def score(self, W: np.ndarray, hours: np.ndarray) -> np.ndarray:
        t2, spe = self._parts(W)
        return (t2 / self.unit[0] + spe / self.unit[1] - self.med) / self.scale


class Profile:
    """z against the median of the bank at the same hour of the day."""
    kind = "profile"

    def __init__(self, W: np.ndarray, hours: np.ndarray):
        y = W[:, -1]
        self.med = np.array([np.median(y[hours == k]) for k in range(24)])
        r = y - self.med[hours]
        self.scale = 1.4826 * np.median(np.abs(r)) or r.std() or 1.0

    def score(self, W: np.ndarray, hours: np.ndarray) -> np.ndarray:
        return (W[:, -1] - self.med[hours]) / self.scale


class Cusum:
    """CUSUM with restart. `calibrate` sets the threshold from the increments of the silent period; None if no threshold is silent."""

    def __init__(self, kinds: tuple, margin: int):
        self.kinds, self.margin, self.limit = kinds, margin, None
        self.reset(0)

    def reset(self, step: int) -> None:
        self.s, self.zero = [0.0] * len(self.kinds), [step] * len(self.kinds)

    def calibrate(self, z: np.ndarray) -> bool:
        n = cusum_batch(increments(z, self.kinds)[None], THRESHOLDS, np.zeros(1, int))[0][0]
        j = np.flatnonzero(n == 0)
        ok = len(j) > 0 and j[0] + self.margin < len(THRESHOLDS)
        self.limit = float(THRESHOLDS[j[0] + self.margin]) if ok else None
        return ok

    def step(self, inc: list, step: int) -> tuple[str, int] | None:
        """(branch, last step at which it was zero) if it alarms."""
        for k, v in enumerate(inc):
            self.s[k] = max(0.0, self.s[k] + v)
            if self.s[k] == 0.0:
                self.zero[k] = step
        k = int(np.argmax(self.s))
        if self.limit is None or self.s[k] <= self.limit:
            return None
        out = self.kinds[k], self.zero[k]
        self.reset(step)
        return out


def kendall(v: np.ndarray) -> float:
    n = len(v)
    i, j = np.triu_indices(n, 1)
    return float(np.sign(v[j] - v[i]).sum() / np.sqrt(n * (n - 1) * (2 * n + 5) / 18))


class Channel:
    """State of one channel. Days are counted from the first one; hour i of day d ends at 24 d + i + 1 hours."""

    def __init__(self, cfg: Config = Config()):
        self.cfg, self.day = cfg, 0
        self.y, self.median, self.noise = [], [], []   # hourly means, daily medians, daily noise
        self.trend = {n: Cusum(BRANCHES["trend"], cfg.margin[n]) for n in ("level", "noise")}
        self.kind, self.model, self.fast, self.flagged = None, {}, {}, set()

    # -------------------------------------------------- data

    def _windows(self, days) -> tuple[np.ndarray, np.ndarray]:
        y = np.asarray(self.y)
        i = (np.asarray(days)[:, None] * 24 + np.arange(24)).ravel()
        i = i[i >= 23]
        return y[i[:, None] + np.arange(-23, 1)], i % 24

    def _trend_z(self, v: list, day: int) -> float:
        n = self.cfg.trend_days
        return kendall(np.asarray(v[day + 1 - n: day + 1])) if day + 1 >= n else np.nan

    # -------------------------------------------------- learning

    def _calibrate(self) -> None:
        c = self.cfg
        days = np.arange(c.trend_days, c.live)
        for n, v in (("level", self.median), ("noise", self.noise)):
            self.trend[n].calibrate(np.array([self._trend_z(v, d) for d in days]))
        bank, W = self._windows(np.arange(c.bank_days)), self._windows(days)
        for M in (PCA, Profile):
            m = M(*bank)
            cs = Cusum(BRANCHES[M.kind], c.margin[M.kind])
            if cs.calibrate(m.score(*W)):
                self.kind = M.kind
                self.model = {"fixed": m, "refit": m}
                self.fast = {n: Cusum(cs.kinds, cs.margin) for n in self.model}
                for f in self.fast.values():
                    f.limit = cs.limit
                break

    def _refit(self) -> None:
        c = self.cfg
        ok = [d for d in range(self.day - c.gap_days - 1, max(self.day - c.look_back, 0) - 1, -1) if d not in self.flagged]
        if len(ok) >= c.bank_days:                  # otherwise the previous model stays
            self.model["refit"] = type(self.model["fixed"])(*self._windows(sorted(ok[: c.bank_days])))

    # -------------------------------------------------- one more day

    def step(self, y24: np.ndarray, noise: float) -> list[dict]:
        """Alarms of the day: detector, branch, hour (its end, counted from the first day) and `since`, the estimated onset (h)."""
        c, d = self.cfg, self.day
        self.y += [float(v) for v in y24]
        self.median.append(float(np.median(y24)))
        self.noise.append(float(noise))
        out = []
        if d >= c.live:
            if d == c.live:
                self._calibrate()
                for s in (*self.trend.values(), *self.fast.values()):
                    s.reset(d * 24)
            elif self.model and (d - c.live) % c.refit_days == 0:
                self._refit()
            if self.model:
                W = self._windows([d])
                for n, m in self.model.items():
                    inc = increments(m.score(*W), self.fast[n].kinds).tolist()
                    for h in range(24):
                        a = self.fast[n].step(inc[h], d * 24 + h + 1)
                        if a:
                            out.append({"detector": n, "branch": a[0], "hour": d * 24 + h + 1, "since": a[1]})
            for n, v in (("level", self.median), ("noise", self.noise)):
                a = self.trend[n].step(increments(np.array([self._trend_z(v, d)]), self.trend[n].kinds)[0].tolist(), (d + 1) * 24)
                if a:
                    out.append({"detector": n, "branch": a[0], "hour": (d + 1) * 24, "since": a[1]})
            for a in out:                            # days of a suspected change never enter a later refit
                self.flagged.update(range(max(a["since"] // 24, d - c.gap_days), d + 1))
        self.day += 1
        return out

    def self_check(self, slope: float = 0.1, days: int = 60) -> str:
        """Would the level trend see a drift of `slope` sigma/day over the last `days` days? The drift is added to a copy."""
        if self.trend["level"].limit is None:
            return "muted"
        v, y = np.array(self.median[-days:]), np.array(self.y[-days * 24:])
        # The unit of the injected drifts (tsbench.inject.host_stats): spread around a moving 24-h median, here from hourly means.
        r = y[23:] - np.median(np.lib.stride_tricks.sliding_window_view(y, 24), 1)
        sigma = 1.4826 * np.median(np.abs(r - np.median(r))) or r.std()

        def seen(x):
            c = Cusum(BRANCHES["trend"], 0)
            c.limit = self.trend["level"].limit
            z = np.array([kendall(x[i - self.cfg.trend_days: i]) for i in range(self.cfg.trend_days, days + 1)])
            return any(c.step(r, 0) for r in increments(z, c.kinds).tolist())
        if seen(v):
            return "already drifting"
        ramp = slope * sigma * np.arange(days)
        return "sees it" if seen(v + ramp) and seen(v - ramp) else "blind"


FAMILY = {"level": "level", "noise": "noise", "fixed": "fast", "refit": "fast"}


def incidents(alarms: list[dict], together_h: int = 24, persist_d: int = 7) -> list[dict]:
    """Groups alarms ({channel, detector, hour, ...}) into incidents, using only the past at each step.

    An alarm alone is only recorded. An incident opens when, within a day, another channel alarms too, or when within a week the
    same channel alarms again on another day or with another kind of detector. An open incident takes the later alarms of its
    channels, and those of any channel during its first day. It closes after a week without alarms."""
    done, live, wait = [], [], []
    for a in sorted(alarms, key=lambda r: (r["hour"], r["channel"], r["detector"])):
        t, ch = a["hour"], a["channel"]
        done += [i for i in live if t - i["last"] > persist_d * 24]
        live = [i for i in live if t - i["last"] <= persist_d * 24]
        wait = [w for w in wait if t - w["hour"] <= persist_d * 24]
        home = next((i for i in live if ch in i["channels"]), None) or next((i for i in live if t - i["opened"] <= together_h), None)
        if home is None:
            near = [w for w in wait if (w["channel"] != ch and t - w["hour"] <= together_h) or (w["channel"] == ch and (
                t - w["hour"] >= 24 or FAMILY[w["detector"]] != FAMILY[a["detector"]]))]
            if not near:
                wait.append(a)
                continue
            home = {"opened": t, "last": t, "channels": set(), "alarms": []}
            live.append(home)
            names = {w["channel"] for w in near} | {ch}
            home["alarms"] = [w for w in wait if w["channel"] in names]
            home["channels"] = names
            wait = [w for w in wait if w["channel"] not in names]
        home["alarms"].append(a)
        home["channels"].add(ch)
        home["last"] = t
    return sorted(done + live, key=lambda i: i["opened"])
