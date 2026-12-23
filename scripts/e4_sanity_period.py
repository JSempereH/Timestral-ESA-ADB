"""E4 sanity check: does the injected `period` change replace the host's own cycle or add a second one?

RMS of the Fourier component at the nominal period and at the shifted one (+-3 % search), days 3-7 after t0, on 5-min
means in host sigmas, for the null twin and the 10 % period change. Read-only, prints a table.

Usage: python scripts/e4_sanity_period.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_change as bc  # noqa: E402
from tsbench.changepoint import DAY  # noqa: E402

H, S = pd.read_parquet(bc.OUT / "hosts.parquet"), pd.read_parquet(bc.OUT / "scenarios.parquet")
rows = []
for h in H[H.periodic & (H.kind == "synthetic")].itertuples():
    host, s = bc.load_host(h), S[S.host == h.host]
    inj = s[(s.kind == "period") & (s.mag == 0.1)].iloc[0]
    row = {"host": h.host, "period_h": h.period_s / 3600}
    for lab, q in (("null", next(s[s.kind == "null"].itertuples())), ("inj", next(s[s.sid == inj.sid].itertuples()))):
        tb, y, _ = bc._agg_series(h, q, *host, "5min")
        m = (tb > h.t0 + 3 * DAY) & (tb < h.t0 + 7 * DAY) & np.isfinite(y)
        t, v = tb[m], (y[m] - y[m].mean()) / h.sigma
        for at, P0 in (("nominal", h.period_s), ("shifted", h.period_s * (1 + 0.1 * inj.sign))):
            row[f"{lab}_{at}"] = max(abs(np.mean(v * np.exp(-2j * np.pi * t / P))) * np.sqrt(2)
                                     for P in P0 * np.linspace(0.97, 1.03, 25))
    rows.append(row)
T = pd.DataFrame(rows)
T["nominal_kept"] = T.inj_nominal / T.null_nominal
print(T.round(3).to_string(index=False))
print(f"\nhosts that keep >= 70 % of the nominal cycle after a 10 % period change: {(T.nominal_kept >= 0.7).sum()} of {len(T)}; "
      f"median ratio {T.nominal_kept.median():.2f}")
