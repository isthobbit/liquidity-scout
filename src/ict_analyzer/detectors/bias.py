"""Higher-timeframe (HTF) bias, mapped onto the entry timeframe without looking ahead.

Bias = direction of the latest structure break (BOS or MSS, on candle closes) on the HTF.
The HTF candles are built from the entry candles with `resample`, so both use the same clock.
An HTF break only becomes known when its HTF candle has closed, i.e. at the close of the last
entry-timeframe bar inside that candle. Until then the previous bias applies.

Returns an int array aligned with the entry bars: 1 bullish, -1 bearish, 0 unknown.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.sessions import resample
from .structure import market_structure
from .swings import find_swings


def htf_bias(df: pd.DataFrame, rule: str, swing_n: int = 2) -> np.ndarray:
    """Bias from structure on timeframe `rule` ('4h', '1D', ...), one value per bar of `df`.

    bias[i] only uses HTF candles that had closed by the close of bar i.
    """
    htf = resample(df, rule)
    out = np.zeros(len(df), dtype=int)
    if len(htf) < 2 * swing_n + 2:
        return out
    events = market_structure(htf, find_swings(htf, swing_n, swing_n), break_on="close")
    if events.empty:
        return out

    # last entry bar inside each HTF candle = the bar before the next HTF candle starts
    times = df.index
    starts = htf.index
    last_pos = np.searchsorted(times, starts[1:], side="left") - 1  # for HTF candles 0..len-2
    # the newest HTF candle may still be forming, so its events are never used

    for e in events.itertuples():
        j = int(e.idx)
        if j >= len(last_pos):
            continue
        out[last_pos[j]:] = 1 if e.direction == "bull" else -1
    return out


def combine(*biases: np.ndarray) -> np.ndarray:
    """1 / -1 where all biases agree, else 0."""
    stack = np.vstack(biases)
    agree = (stack == stack[0]).all(axis=0)
    return np.where(agree, stack[0], 0)
