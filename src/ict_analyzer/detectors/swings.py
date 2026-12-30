"""Swing highs and lows (fractals).

A swing high at bar i: its high is above the `left` bars before it and not exceeded by
the `right` bars after it. It is only *known* once those `right` bars have closed, so every
swing carries `confirmed_idx` = i + right. Anything used in a backtest or live signal must
only use swings whose confirmed_idx is before the current bar, otherwise it peeks ahead.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def find_swings(df: pd.DataFrame, left: int = 2, right: int = 2) -> pd.DataFrame:
    """Return one row per swing: idx, time, kind ('high'/'low'), price, confirmed_idx, confirmed_time."""
    h, l = df["high"], df["low"]
    left_max = h.shift(1).rolling(left).max()
    right_max = h[::-1].shift(1).rolling(right).max()[::-1]
    left_min = l.shift(1).rolling(left).min()
    right_min = l[::-1].shift(1).rolling(right).min()[::-1]

    is_high = ((h > left_max) & (h >= right_max)).to_numpy()
    is_low = ((l < left_min) & (l <= right_min)).to_numpy()

    rows = []
    for kind, mask, prices in (("high", is_high, h.to_numpy()), ("low", is_low, l.to_numpy())):
        idx = np.flatnonzero(mask)
        rows.append(pd.DataFrame({"idx": idx, "kind": kind, "price": prices[idx]}))
    out = pd.concat(rows).sort_values(["idx", "kind"]).reset_index(drop=True)
    out["confirmed_idx"] = out["idx"] + right
    out["time"] = df.index[out["idx"]]
    out["confirmed_time"] = df.index[out["confirmed_idx"]]
    return out[["idx", "time", "kind", "price", "confirmed_idx", "confirmed_time"]]
