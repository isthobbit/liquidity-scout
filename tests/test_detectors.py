import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ict_analyzer.data.sessions import add_session_columns, resample  # noqa: E402
from ict_analyzer.detectors.fvg import find_fvgs  # noqa: E402
from ict_analyzer.detectors.structure import market_structure  # noqa: E402
from ict_analyzer.detectors.swings import find_swings  # noqa: E402


def candles(rows, start="2026-11-02 12:00", freq="5min"):
    """rows: list of (open, high, low, close)."""
    idx = pd.date_range(start, periods=len(rows), freq=freq, tz="UTC", name="time")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx)


def test_swing_high_and_low():
    df = candles([
        (10, 11, 9, 10), (10, 12, 9, 11), (11, 15, 10, 14),  # bar 2 = swing high 15
        (14, 14, 11, 12), (12, 13, 8, 9), (9, 10, 5, 6),      # bar 5 = swing low 5
        (6, 9, 6, 8), (8, 10, 7, 9),
    ])
    s = find_swings(df, 2, 2)
    highs = s[s.kind == "high"]
    lows = s[s.kind == "low"]
    assert list(highs.idx) == [2] and highs.price.iloc[0] == 15
    assert list(lows.idx) == [5] and lows.price.iloc[0] == 5
    assert highs.confirmed_idx.iloc[0] == 4  # known only 2 bars later


def test_bullish_fvg_and_fill():
    df = candles([
        (10, 11, 9, 10),
        (10, 16, 10, 16),   # displacement candle
        (16, 18, 13, 17),   # low 13 > high of bar 0 (11): bullish FVG [11, 13]
        (17, 17, 14, 15),
        (15, 15, 12, 13),   # touches gap and passes CE (12)
        (13, 13, 10, 10.5),  # closes below 11 -> invalidated
    ])
    f = find_fvgs(df)
    bull = f[f.direction == "bull"].iloc[0]
    assert (bull.bottom, bull.top, bull.ce) == (11, 13, 12)
    assert bull.formed_idx == 2
    assert bull.touched_idx == 4 and bull.ce_idx == 4
    assert bull.invalidated_idx == 5


def test_bos_then_mss():
    # up-swing, swing high at 3 (=20), pullback, break above (BOS), then crash below swing low (MSS)
    df = candles([
        (10, 12, 9, 11), (11, 14, 10, 13), (13, 17, 12, 16), (16, 20, 15, 18),
        (18, 19, 14, 15), (15, 16, 13, 14), (14, 15, 12.5, 14.5),  # swing low 12.5 at bar 6
        (14.5, 17, 14, 16.5), (16.5, 19, 16, 18.5),
        (18.5, 24, 18, 23.5),   # bar 9 closes above 20 -> bullish break
        (23.5, 24, 22, 22.5), (22.5, 23, 21, 21.5),
        (21.5, 22, 10, 10.5),   # bar 12 closes below 12.5 -> bearish MSS
    ])
    s = find_swings(df, 2, 2)
    ev = market_structure(df, s, displacement_atr=1.0)
    bull = ev[ev.direction == "bull"].iloc[0]
    assert bull.idx == 9 and bull.level == 20
    bear = ev[ev.direction == "bear"].iloc[0]
    assert bear.idx == 12 and bear.kind == "MSS" and bool(bear.displacement)


def test_sessions_and_resample():
    # 2026-11-23 is a Monday (US standard time, NY = UTC-5)
    idx = pd.date_range("2026-11-23 06:00", periods=24 * 12, freq="5min", tz="UTC", name="time")
    df = pd.DataFrame({"open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5}, index=idx)
    tagged = add_session_columns(df)
    assert tagged.loc["2026-11-23 07:00"].killzone == "london"     # 02:00 NY
    assert tagged.loc["2026-11-23 15:30"].silver_bullet == "sb_am"  # 10:30 NY
    assert tagged.loc["2026-11-24 01:00"].killzone == "asia"       # 20:00 NY
    d1 = resample(df, "1D")
    # forex day boundary at 17:00 NY = 22:00 UTC
    assert d1.index[1] == pd.Timestamp("2026-11-23 22:00", tz="UTC")
    h4 = resample(df, "4h")
    assert (h4.index.tz_convert("America/New_York").hour % 4 == 1).all()  # 17,21,01,05,09,13


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
