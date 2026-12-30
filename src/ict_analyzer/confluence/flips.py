"""SBR / RBS on a higher-timeframe level, entered on the lower timeframe.

The trader's version (e.g. gold, 30 Dec 2026): H4 equal lows at ~3568 held as support for days, an H4 candle
closed below them, price came back up to them the next day, got rejected, and the sell was taken on M5.

  1. Levels on the HTF candles (built from the entry candles): HTF swing highs / lows and equal highs / lows.
  2. Break: an HTF candle CLOSES through the level (known at the close of the last entry bar in that candle).
  3. On the entry candles, within max_htf_bars HTF candles of the break:
       away   price gets min_away_atr HTF-ATRs beyond the level on the new side,
       touch  price comes back to within tolerance_atr HTF-ATRs of the level,
       signal within confirm_bars entry candles of the touch, a rejection candle: it closes back on the new side
              and closes in the trade's direction (a down candle for SBR, an up candle for RBS).
     A close more than fail_atr HTF-ATRs back through the level cancels it (the break failed).
  Only the first retest of each break counts.
  stop_ref: where the stop goes (before the entry-timeframe buffer): beyond the retest's extreme, and at least
  fail_atr HTF-ATRs beyond the level, i.e. outside the zone in which a flip still counts.

Output has the same columns as detectors.liquidity.level_flips, with indices on the entry candles,
so confluence.engine treats both the same way. Not used by detect(), so it does not affect cached detections.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.sessions import resample
from ..detectors.common import atr
from ..detectors.liquidity import FLIP_COLS, equal_levels, find_sweeps, pool_levels, swing_levels
from ..detectors.swings import find_swings

RULE_LABEL = {"1h": "H1", "4h": "H4", "1D": "D1"}


def htf_level_flips(
    df: pd.DataFrame,
    rule: str = "4h",
    swing_n: int = 2,
    eq_tolerance_atr: float = 0.1,
    max_htf_bars: int = 18,
    min_away_atr: float = 0.5,
    tolerance_atr: float = 0.15,
    fail_atr: float = 0.25,
    confirm_bars: int = 12,
) -> pd.DataFrame:
    htf = resample(df, rule)
    if len(htf) < 4 * swing_n + 20:
        return pd.DataFrame(columns=FLIP_COLS + ["stop_ref"])
    swings = find_swings(htf, swing_n, swing_n)
    levels = [lv for lv in (swing_levels(swings), pool_levels(equal_levels(htf, swings, tolerance_atr=eq_tolerance_atr)))
              if len(lv)]
    if not levels:
        return pd.DataFrame(columns=FLIP_COLS + ["stop_ref"])
    ev = find_sweeps(htf, pd.concat(levels, ignore_index=True), reclaim_bars=1)
    brk = ev[(ev["outcome"] == "break") & (ev["known_idx"] < len(htf) - 1)]  # the newest HTF candle may be forming
    if brk.empty:
        return pd.DataFrame(columns=FLIP_COLS + ["stop_ref"])
    a_h = atr(htf).to_numpy()
    # last entry bar inside each HTF candle
    last_pos = np.searchsorted(df.index, htf.index[1:], side="left") - 1
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    n = len(df)
    label = RULE_LABEL.get(rule, rule)
    rows, seen = [], set()
    for b in brk.sort_values("known_idx").itertuples():
        k = int(b.known_idx)
        L, A = float(b.level), a_h[k]
        if not A > 0:
            continue
        # levels broken by the same HTF candle within tolerance_atr of each other (a swing low and an
        # equal-lows pool at almost the same price) are one level: keep the first
        if any(kk == k and ss == b.side and abs(LL - L) <= tolerance_atr * A for kk, ss, LL in seen):
            continue
        seen.add((k, b.side, L))
        p = int(last_pos[k])
        end_k = min(len(last_pos) - 1, k + max_htf_bars)
        end = int(last_pos[end_k]) if end_k > k else n - 1
        up = b.side == "high"  # broken high -> RBS (bullish)
        s = 1 if up else -1
        away = touch = -1
        for j in range(p + 1, min(n, end + 1)):
            if (c[j] - L) * s < -fail_atr * A:
                break
            if away < 0:
                if ((h[j] - L) if up else (L - l[j])) >= min_away_atr * A:
                    away = j
                continue
            if touch < 0:
                if ((l[j] - L) if up else (L - h[j])) <= tolerance_atr * A:
                    touch = j
                else:
                    continue
            if j - touch >= confirm_bars:
                break
            if (c[j] - L) * s > 0 and (c[j] - o[j]) * s > 0:
                seg = l[touch:j + 1] if up else h[touch:j + 1]
                ext = float(seg.min() if up else seg.max())
                ref = min(ext, L - fail_atr * A) if up else max(ext, L + fail_atr * A)
                rows.append((f"{label}_{b.name}", b.side, L, b.period, p, away, touch, j,
                             "bull" if up else "bear", "RBS" if up else "SBR", ext, ref))
                break
    out = pd.DataFrame(rows, columns=FLIP_COLS + ["stop_ref"])
    return out.sort_values("signal_idx", kind="stable").reset_index(drop=True)
