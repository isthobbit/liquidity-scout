"""Context: features that describe the situation at each bar, plus time-based reference levels.

Per-bar features (`context_features`), each using only candles that had closed by that bar's close:
  dr_high, dr_low, dr_pos     dealing range on a higher timeframe (latest confirmed swing high / low) and
                              where the close sits in it: < 0.5 discount, > 0.5 premium, < 0 or > 1 outside
  ipda{N}_high/_low/_pos      highest high / lowest low of the last N completed forex days (20, 40, 60)
  daily_bias                  1 / -1 / 0 from the last completed day vs the day before (see daily_candle_bias)
  liq_above, liq_below        nearest untaken higher-timeframe liquidity (PDH/PDL, PWH/PWL, month, quarter,
  liq_above_name, ...         equal highs/lows) above and below price
  draw                        1 if the liquidity above is closer than the liquidity below, else -1
  midnight_open               open of the current trading day's 00:00 NY bar (NaN between 17:00 and 00:00)
  weekday, killzone, silver_bullet, macro   time tags

Levels (`context_levels`), same format as liquidity.key_levels:
  cbdr / flout high & low     CBDR 14:00-20:00 NY, flout 15:00-00:00 NY (they belong to the next trading day)
  <range>_sd+K / _sd-K        range height x K added above the high / below the low (K = 1, 2, 2.5, 3, 4),
                              for cbdr, flout and asia. The levels also carry `size` (range height).
  ny0830_open, ny0930_open    reference prices (side 'open')
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.sessions import _in_window, _minutes, add_session_columns, resample
from .liquidity import LEVEL_COLS, equal_levels, key_levels, liquidity_targets, pool_levels
from .swings import find_swings

PROJECTION_WINDOWS = {"cbdr": ("14:00", "20:00"), "flout": ("15:00", "00:00"), "asia": ("20:00", "00:00")}
SD_MULTIPLES = (1.0, 2.0, 2.5, 3.0, 4.0)
DRAW_LEVELS = ("pdh", "pdl", "pwh", "pwl", "pmh", "pml", "pqh", "pql")


# ---------------------------------------------------------------- higher timeframe helpers

def htf_last_positions(df: pd.DataFrame, rule: str) -> tuple[pd.DataFrame, np.ndarray]:
    """HTF candles built from df, and for each *completed* one the position of its last bar in df.
    The newest HTF candle may still be forming, so it is left out (len(last_pos) == len(htf) - 1)."""
    htf = resample(df, rule)
    last_pos = np.searchsorted(df.index, htf.index[1:], side="left") - 1
    return htf, last_pos


def map_to_bars(n: int, last_pos: np.ndarray, values: np.ndarray, fill=np.nan) -> np.ndarray:
    """values[j] belongs to HTF candle j; bar i gets the value of the latest candle completed by its close."""
    j = np.searchsorted(last_pos, np.arange(n), side="right") - 1
    vals = np.asarray(values)
    out = np.where(j >= 0, vals[np.clip(j, 0, len(vals) - 1)] if len(vals) else fill, fill)
    return out


# ---------------------------------------------------------------- features

def dealing_range(df: pd.DataFrame, rule: str = "1h", swing_n: int = 3) -> pd.DataFrame:
    """Latest confirmed swing high and swing low on timeframe `rule`, and the close's position in that range."""
    htf, last_pos = htf_last_positions(df, rule)
    m = len(last_pos)
    hi, lo = np.full(m, np.nan), np.full(m, np.nan)
    if m > 2 * swing_n:
        sw = find_swings(htf, swing_n, swing_n)
        for kind, arr in (("high", hi), ("low", lo)):
            s = sw[sw["kind"] == kind]
            # at HTF candle j, the latest swing with confirmed_idx <= j
            k = np.searchsorted(s["confirmed_idx"].to_numpy(), np.arange(m), side="right") - 1
            prices = s["price"].to_numpy()
            arr[:] = np.where(k >= 0, prices[np.clip(k, 0, max(len(prices) - 1, 0))] if len(prices) else np.nan, np.nan)
    n = len(df)
    dr_hi, dr_lo = map_to_bars(n, last_pos, hi), map_to_bars(n, last_pos, lo)
    rng = dr_hi - dr_lo
    pos = np.where(rng > 0, (df["close"].to_numpy() - dr_lo) / np.where(rng > 0, rng, 1), np.nan)
    return pd.DataFrame({"dr_high": dr_hi, "dr_low": dr_lo, "dr_pos": pos}, index=df.index)


def ipda_ranges(df: pd.DataFrame, lookbacks=(20, 40, 60)) -> pd.DataFrame:
    """Highest high / lowest low of the last N completed forex days, and the close's position in it."""
    d1, last_pos = htf_last_positions(df, "1D")
    d1 = d1.iloc[:len(last_pos)]
    n, close = len(df), df["close"].to_numpy()
    out = {}
    for lb in lookbacks:
        hi = d1["high"].rolling(lb, min_periods=lb).max().to_numpy()
        lo = d1["low"].rolling(lb, min_periods=lb).min().to_numpy()
        h, l = map_to_bars(n, last_pos, hi), map_to_bars(n, last_pos, lo)
        rng = h - l
        out[f"ipda{lb}_high"], out[f"ipda{lb}_low"] = h, l
        out[f"ipda{lb}_pos"] = np.where(rng > 0, (close - l) / np.where(rng > 0, rng, 1), np.nan)
    return pd.DataFrame(out, index=df.index)


def daily_candle_bias(df: pd.DataFrame) -> np.ndarray:
    """Bias from the last completed forex day (D) and the day before (D-1):
      1  D closed above D-1's high, or D swept D-1's low and closed back above it (without taking its high)
     -1  the mirror image
      0  otherwise (inside day, or both sides taken)
    """
    d1, last_pos = htf_last_positions(df, "1D")
    d1 = d1.iloc[:len(last_pos)]
    h, l, c = (d1[k].to_numpy() for k in ("high", "low", "close"))
    ph, pl = np.r_[np.nan, h[:-1]], np.r_[np.nan, l[:-1]]
    bull = (c > ph) | ((l < pl) & (c > pl) & (h <= ph))
    bear = (c < pl) | ((h > ph) & (c < ph) & (l >= pl))
    bias = np.where(bull & ~bear, 1, np.where(bear & ~bull, -1, 0))
    return map_to_bars(len(df), last_pos, bias, fill=0).astype(int)


def draw_on_liquidity(df: pd.DataFrame, levels: pd.DataFrame | None = None,
                      swings: pd.DataFrame | None = None) -> pd.DataFrame:
    """Nearest untaken higher-timeframe liquidity above and below each bar.

    Default levels: PDH/PDL, PWH/PWL, month and quarter highs/lows, plus equal highs/lows.
    An untaken high-side level is always above price (nothing has traded through it since it formed),
    so 'above' and 'below' are simply the nearest active level of each side.
    """
    if levels is None:
        kl = key_levels(df)
        parts = [kl[kl["name"].isin(DRAW_LEVELS)]]
        sw = swings if swings is not None else find_swings(df, 3, 3)
        pools = equal_levels(df, sw)
        if len(pools):
            parts.append(pool_levels(pools)[LEVEL_COLS])
        levels = pd.concat(parts, ignore_index=True)
    win = liquidity_targets(df, levels)
    n = len(df)
    above, below = np.full(n, np.inf), np.full(n, -np.inf)
    a_id, b_id = np.full(n, -1), np.full(n, -1)
    for k, (side, price, act, dead) in enumerate(win[["side", "price", "active_idx", "dead_idx"]].itertuples(index=False)):
        sl = slice(int(act), int(dead))
        if side == "high":
            better = price < above[sl]
            above[sl] = np.where(better, price, above[sl])
            a_id[sl] = np.where(better, k, a_id[sl])
        else:
            better = price > below[sl]
            below[sl] = np.where(better, price, below[sl])
            b_id[sl] = np.where(better, k, b_id[sl])
    names = win["name"].to_numpy()
    close = df["close"].to_numpy()
    above = np.where(np.isinf(above), np.nan, above)
    below = np.where(np.isinf(below), np.nan, below)
    d_up = np.where(np.isnan(above), np.inf, above - close)
    d_dn = np.where(np.isnan(below), np.inf, close - below)
    draw = np.where(np.isinf(d_up) & np.isinf(d_dn), 0, np.where(d_up < d_dn, 1, -1))
    return pd.DataFrame({
        "liq_above": above, "liq_above_name": np.where(a_id >= 0, names[np.clip(a_id, 0, None)], ""),
        "liq_below": below, "liq_below_name": np.where(b_id >= 0, names[np.clip(b_id, 0, None)], ""),
        "draw": draw.astype(int),
    }, index=df.index)


def level_series(n: int, table: pd.DataFrame) -> np.ndarray:
    """Per-bar value of levels that are each valid from active_idx to expire_idx (NaN elsewhere)."""
    out = np.full(n, np.nan)
    for act, exp, price in table[["active_idx", "expire_idx", "price"]].itertuples(index=False):
        out[int(act):(int(exp) + 1 if exp >= 0 else n)] = price
    return out


def context_features(df: pd.DataFrame, dr_rule: str = "1h") -> pd.DataFrame:
    """All per-bar context features in one table, aligned with df."""
    s = add_session_columns(df)
    midnight = level_series(len(df), session_opens(df, times=("00:00",)))
    return pd.concat([
        dealing_range(df, dr_rule), ipda_ranges(df),
        pd.DataFrame({"daily_bias": daily_candle_bias(df), "midnight_open": midnight}, index=df.index),
        draw_on_liquidity(df),
        s[["weekday", "killzone", "silver_bullet", "macro"]],
    ], axis=1)


# ---------------------------------------------------------------- levels

def _window_groups(ny: pd.DatetimeIndex, start: str, end: str) -> np.ndarray:
    """Label each bar with the NY date its window started on ('' outside the window)."""
    mins = pd.Index(ny.hour * 60 + ny.minute)
    inside = np.asarray(_in_window(mins, start, end))
    day = ny.tz_localize(None).normalize()
    if _minutes(end) <= _minutes(start):  # wraps past midnight: the early part belongs to the day before
        early = np.asarray(mins < _minutes(end))
        day = day - pd.to_timedelta(early.astype(int), unit="D")
    labels = pd.Series(day.strftime("%Y-%m-%d"), dtype=object).to_numpy()
    return np.where(inside, labels, "")


def session_projections(df: pd.DataFrame, windows: dict | None = None,
                        multiples=SD_MULTIPLES, min_coverage: float = 0.7) -> pd.DataFrame:
    """Range high / low of each window per day, plus standard-deviation projections beyond it.
    Active from the bar after the window ends until the end of the trading day the window ended in.
    Skipped: windows touching the first bar of the data, still running at the end, or with fewer than
    min_coverage of their bars (e.g. Friday's CBDR, cut off by the 17:00 weekly close)."""
    windows = windows or PROJECTION_WINDOWS
    s = add_session_columns(df)
    ny = pd.DatetimeIndex(s["ny_time"])
    tday = s["trading_day"].to_numpy()
    day_last = pd.Series(np.arange(len(df))).groupby(tday).max()
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    n = len(df)
    bar_min = pd.Series(df.index).diff().median().total_seconds() / 60 if n > 1 else 1.0
    rows = []
    for name, (start, end) in windows.items():
        length = (_minutes(end) - _minutes(start)) % 1440 or 1440
        expected = length / bar_min
        labels = _window_groups(ny, start, end)
        frame = pd.DataFrame({"label": labels, "pos": np.arange(n), "high": h, "low": l})
        frame = frame[frame["label"] != ""]
        for label, g in frame.groupby("label", sort=True):
            first, last = int(g["pos"].iloc[0]), int(g["pos"].iloc[-1])
            if first == 0 or last + 1 >= n or len(g) < min_coverage * expected:
                continue
            hi_pos, lo_pos = int(g["high"].idxmax()), int(g["low"].idxmin())
            hi, lo = h[hi_pos], l[lo_pos]
            size = hi - lo
            act = last + 1
            exp = int(day_last[tday[last]])
            if exp < act:  # window ended on the last bar of a trading day: use the next one
                nxt = np.flatnonzero(day_last.index > tday[last])
                exp = int(day_last.iloc[nxt[0]]) if len(nxt) else -1
            base = {"active_idx": act, "expire_idx": exp, "period": label, "size": size}
            if name != "asia":  # asia_high / asia_low already come from key_levels
                rows.append({"name": f"{name}_high", "side": "high", "price": hi, "source_idx": hi_pos, **base})
                rows.append({"name": f"{name}_low", "side": "low", "price": lo, "source_idx": lo_pos, **base})
            for m in multiples:
                rows.append({"name": f"{name}_sd+{m:g}", "side": "high", "price": hi + m * size,
                             "source_idx": hi_pos, **base})
                rows.append({"name": f"{name}_sd-{m:g}", "side": "low", "price": lo - m * size,
                             "source_idx": lo_pos, **base})
    out = pd.DataFrame(rows, columns=LEVEL_COLS + ["size"])
    return out.sort_values(["active_idx", "name"]).reset_index(drop=True)


def session_opens(df: pd.DataFrame, times=("08:30", "09:30")) -> pd.DataFrame:
    """Open of the first bar at or after each NY time, per trading day. Reference prices (side 'open')."""
    s = add_session_columns(df)
    ny = pd.DatetimeIndex(s["ny_time"])
    mins = np.asarray(ny.hour * 60 + ny.minute)
    tday = s["trading_day"].to_numpy()
    day_last = pd.Series(np.arange(len(df))).groupby(tday).max()
    o = df["open"].to_numpy()
    rows = []
    for t in times:
        tm = _minutes(t)
        ok = (mins >= tm) & (mins < tm + 60)  # within an hour, so a missing bar doesn't shift it to the evening
        first = pd.Series(np.arange(len(df)))[ok].groupby(tday[ok]).min()
        for day, pos in first.items():
            rows.append({"name": f"ny{t.replace(':', '')}_open", "side": "open", "price": o[pos],
                         "source_idx": int(pos), "active_idx": int(pos), "expire_idx": int(day_last[day]),
                         "period": pd.Timestamp(day).strftime("%Y-%m-%d")})
    out = pd.DataFrame(rows, columns=LEVEL_COLS)
    return out.sort_values(["active_idx", "name"]).reset_index(drop=True)


def context_levels(df: pd.DataFrame) -> pd.DataFrame:
    """CBDR / flout / Asia projections and the 08:30 / 09:30 opens."""
    return pd.concat([session_projections(df), session_opens(df)], ignore_index=True)
