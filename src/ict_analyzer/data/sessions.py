"""Session tagging (killzones, Silver Bullet windows) and timeframe resampling.

All session times are New York local time, so they follow US daylight saving automatically.
The forex trading day runs 17:00 -> 17:00 New York.
"""
from __future__ import annotations

import pandas as pd

NY = "America/New_York"
DAY_SHIFT = pd.Timedelta(hours=7)  # 17:00 NY + 7h = 00:00 -> start of forex day

KILLZONES = {
    "asia": ("20:00", "00:00"),
    "london": ("02:00", "05:00"),
    "ny_am": ("07:00", "10:00"),
    "london_close": ("10:00", "12:00"),
    "ny_pm": ("13:30", "16:00"),
}
SILVER_BULLET = {
    "sb_london": ("03:00", "04:00"),
    "sb_am": ("10:00", "11:00"),
    "sb_pm": ("14:00", "15:00"),
}
# ICT "macros": short windows where the algorithm is said to seek liquidity or rebalance
MACROS = {
    "m0233": ("02:33", "03:00"), "m0403": ("04:03", "04:30"), "m0850": ("08:50", "09:10"),
    "m0950": ("09:50", "10:10"), "m1050": ("10:50", "11:10"), "m1150": ("11:50", "12:10"),
    "m1310": ("13:10", "13:40"), "m1515": ("15:15", "15:45"),
}


def _minutes(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def _in_window(mins: pd.Index, start: str, end: str):
    s, e = _minutes(start), _minutes(end)
    if e <= s:  # window wraps past midnight
        return (mins >= s) | (mins < e)
    return (mins >= s) & (mins < e)


def add_session_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with ny_time, trading_day, weekday (of the trading day, 0 = Monday),
    killzone, silver_bullet and macro columns."""
    out = df.copy()
    ny = out.index.tz_convert(NY)
    mins = pd.Index(ny.hour * 60 + ny.minute)
    out["ny_time"] = ny
    out["trading_day"] = (ny.tz_localize(None) + DAY_SHIFT).normalize()
    out["weekday"] = out["trading_day"].dt.day_of_week
    out["killzone"] = ""
    for name, (s, e) in KILLZONES.items():
        out.loc[_in_window(mins, s, e), "killzone"] = name
    out["silver_bullet"] = ""
    for name, (s, e) in SILVER_BULLET.items():
        out.loc[_in_window(mins, s, e), "silver_bullet"] = name
    out["macro"] = ""
    for name, (s, e) in MACROS.items():
        out.loc[_in_window(mins, s, e), "macro"] = name
    return out


def resample(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Resample OHLC to a higher timeframe ('15min', '1h', '4h', '1D', ...).

    Bars are aligned to the forex day (17:00 NY), matching how MT5 brokers build H4/D1.
    """
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    for col, how in (("tick_volume", "sum"), ("spread", "max")):
        if col in df.columns:
            agg[col] = how
    shifted = df[list(agg)].copy()
    shifted.index = df.index.tz_convert(NY).tz_localize(None) + DAY_SHIFT
    out = shifted.resample(rule, label="left", closed="left").agg(agg).dropna(subset=["open"])
    out.index = (
        (out.index - DAY_SHIFT)
        .tz_localize(NY, ambiguous=True, nonexistent="shift_forward")
        .tz_convert("UTC")
    )
    out.index.name = "time"
    return out
