"""Market structure: break of structure (BOS) and market structure shift (MSS / CHoCH).

Walks bar by bar, using only swings that were already confirmed before the current bar.
  - Close above the latest unbroken swing high -> bullish break.
  - Close below the latest unbroken swing low  -> bearish break.
A break in the direction of the current trend is a BOS; a break against it is an MSS.
`displacement` marks breaks made by a large-bodied candle (body >= displacement_atr x ATR),
which is what ICT looks for in a genuine shift.
"""
from __future__ import annotations

import pandas as pd

from .common import atr


def market_structure(
    df: pd.DataFrame,
    swings: pd.DataFrame,
    break_on: str = "close",
    displacement_atr: float = 1.0,
    atr_period: int = 14,
) -> pd.DataFrame:
    """Return one row per structure break: idx, time, direction, kind, level, swing_idx, body_atr, displacement."""
    if break_on not in ("close", "wick"):
        raise ValueError("break_on must be 'close' or 'wick'")
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    up_px = c if break_on == "close" else h
    dn_px = c if break_on == "close" else l
    a = atr(df, atr_period).to_numpy()

    sw = swings.sort_values("confirmed_idx").to_dict("records")
    ptr, trend = 0, 0  # trend: 1 bullish, -1 bearish, 0 unknown
    last_high = last_low = None  # dicts: price, idx, broken
    events = []

    for i in range(len(df)):
        while ptr < len(sw) and sw[ptr]["confirmed_idx"] < i:
            s = sw[ptr]
            entry = {"price": s["price"], "idx": s["idx"], "broken": False}
            if s["kind"] == "high":
                last_high = entry
            else:
                last_low = entry
            ptr += 1

        body_atr = abs(c[i] - o[i]) / a[i] if a[i] > 0 else 0.0
        for side, level, px, new_trend in (
            ("bull", last_high, up_px[i], 1),
            ("bear", last_low, dn_px[i], -1),
        ):
            if level is None or level["broken"]:
                continue
            crossed = px > level["price"] if side == "bull" else px < level["price"]
            if not crossed:
                continue
            kind = "MSS" if trend == -new_trend else "BOS"
            events.append({
                "idx": i, "time": df.index[i], "direction": side, "kind": kind,
                "level": level["price"], "swing_idx": level["idx"],
                "swing_time": df.index[level["idx"]],
                "body_atr": body_atr, "displacement": body_atr >= displacement_atr,
            })
            level["broken"] = True
            trend = new_trend

    cols = ["idx", "time", "direction", "kind", "level", "swing_idx", "swing_time", "body_atr", "displacement"]
    return pd.DataFrame(events, columns=cols)
