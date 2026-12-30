"""Fair value gaps (3-candle imbalances) and what price did with them afterwards.

Bullish FVG: low of candle 3 > high of candle 1. Zone = [high1, low3].
Bearish FVG: high of candle 3 < low of candle 1. Zone = [high3, low1].
The FVG is known at the close of candle 3 (`formed_idx`).

After forming, we record the first bar that:
  touched_idx      - traded back into the gap
  ce_idx           - reached the 50% level (consequent encroachment)
  invalidated_idx  - closed beyond the far side (the FVG has failed; it may now act as an inverse FVG)
-1 means it never happened within `max_lookahead` bars.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import atr, first_true


def find_fvgs(
    df: pd.DataFrame,
    min_size_atr: float = 0.0,
    min_body_atr: float = 0.0,
    atr_period: int = 14,
    max_lookahead: int = 5000,
) -> pd.DataFrame:
    """Detect FVGs.

    min_size_atr: ignore gaps smaller than this fraction of ATR.
    min_body_atr: require the middle (displacement) candle's body to be at least this many ATRs.
    """
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    a = atr(df, atr_period).to_numpy()
    n = len(df)
    rows = []
    for k in range(2, n):
        if l[k] > h[k - 2]:
            direction, top, bottom = "bull", l[k], h[k - 2]
        elif h[k] < l[k - 2]:
            direction, top, bottom = "bear", l[k - 2], h[k]
        else:
            continue
        ref_atr = a[k - 1] if a[k - 1] > 0 else np.nan
        size_atr = (top - bottom) / ref_atr
        body_atr = abs(c[k - 1] - o[k - 1]) / ref_atr
        if size_atr < min_size_atr or body_atr < min_body_atr:
            continue

        end = min(n, k + 1 + max_lookahead)
        ce = (top + bottom) / 2
        if direction == "bull":
            touched = first_true(l[k + 1:end] <= top)
            ce_hit = first_true(l[k + 1:end] <= ce)
            invalid = first_true(c[k + 1:end] < bottom)
        else:
            touched = first_true(h[k + 1:end] >= bottom)
            ce_hit = first_true(h[k + 1:end] >= ce)
            invalid = first_true(c[k + 1:end] > top)
        shift = lambda j: j + k + 1 if j >= 0 else -1  # noqa: E731
        rows.append((k - 2, k, direction, top, bottom, ce, size_atr, body_atr,
                     shift(touched), shift(ce_hit), shift(invalid)))

    cols = ["start_idx", "formed_idx", "direction", "top", "bottom", "ce", "size_atr", "body_atr",
            "touched_idx", "ce_idx", "invalidated_idx"]
    out = pd.DataFrame(rows, columns=cols)
    for col in ("start", "formed", "touched", "ce", "invalidated"):
        src = f"{col}_idx"
        out[f"{col}_time"] = [df.index[i] if i >= 0 else pd.NaT for i in out[src]]
    return out
