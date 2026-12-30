"""Candle patterns used as confirmation by setups.

Kept out of detectors/ on purpose: detect() does not use them, so changing them does not invalidate the
cached detections.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def engulfing(df: pd.DataFrame) -> np.ndarray:
    """+1 bullish engulfing, -1 bearish engulfing, 0 neither, per candle (known at its close).

    Bearish engulfing: the previous candle closed up, this one closes down, and this body covers the
    previous body (open >= previous close and close <= previous open), and is larger than it.
    Bullish is the mirror image. Bodies only; wicks are ignored.
    """
    o, c = df["open"].to_numpy(dtype=float), df["close"].to_numpy(dtype=float)
    po, pc = np.r_[np.nan, o[:-1]], np.r_[np.nan, c[:-1]]
    bigger = np.abs(c - o) > np.abs(pc - po)
    bull = (pc < po) & (c > o) & (o <= pc) & (c >= po) & bigger
    bear = (pc > po) & (c < o) & (o >= pc) & (c <= po) & bigger
    return np.where(bull, 1, np.where(bear, -1, 0))
