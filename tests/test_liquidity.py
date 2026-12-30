import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ict_analyzer.detectors.liquidity import (  # noqa: E402
    LEVEL_COLS, equal_levels, find_sweeps, key_levels, pool_levels, swing_levels,
)
from ict_analyzer.detectors.swings import find_swings  # noqa: E402


def candles(rows, start="2026-11-02 12:00", freq="5min"):
    idx = pd.date_range(start, periods=len(rows), freq=freq, tz="UTC", name="time")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx)


EQH = candles([
    (10, 11, 9, 10), (10, 12, 9, 11), (11, 15, 10, 14),      # bar 2: swing high 15
    (14, 14, 11, 12), (12, 13, 10, 11), (11, 12, 9, 10),
    (10, 13, 10, 12.5), (12.5, 15.1, 12, 14),                 # bar 7: swing high 15.1 (equal)
    (14, 14.5, 12, 13), (13, 13.5, 11, 12), (12, 14, 11.5, 13.5),
    (13.5, 15.6, 13, 14.5),                                   # bar 11: wick above 15.1, closes back
    (14.5, 15, 13, 13.5), (13.5, 14, 12, 12.5),
])


def test_equal_highs_pool():
    pools = equal_levels(EQH, find_swings(EQH, 2, 2), tolerance_atr=0.1)
    eqh = pools[pools.name == "eqh"]
    assert len(eqh) == 1
    p = eqh.iloc[0]
    assert p.price == 15.1 and p.touches == 2 and p.member_idx == [2, 7]
    assert p.formed_idx == 9  # known once the second swing is confirmed


def test_equal_highs_need_tolerance():
    pools = equal_levels(EQH, find_swings(EQH, 2, 2), tolerance_atr=0.01)
    assert (pools.name == "eqh").sum() == 0


def test_sweep_of_equal_highs():
    pools = equal_levels(EQH, find_swings(EQH, 2, 2), tolerance_atr=0.1)
    sw = find_sweeps(EQH, pool_levels(pools))
    s = sw[sw.name == "eqh"].iloc[0]
    assert s.taken_idx == 11 and s.outcome == "sweep" and s.reclaim_idx == 11
    assert s.direction == "bear" and s.extreme == 15.6 and s.touches == 2


def test_swing_levels_respect_confirmation():
    lv = swing_levels(find_swings(EQH, 2, 2))
    first = lv[lv.source_idx == 2].iloc[0]
    assert first.active_idx == 5  # swing at 2 confirmed at 4, so tradeable from bar 5
    sw = find_sweeps(EQH, lv)
    s = sw[sw.source_idx == 2].iloc[0]
    assert s.taken_idx == 7 and s.outcome == "sweep"  # 15.1 wick, close 14 < 15


def _level(side, price, active=0, expire=-1):
    return pd.DataFrame([("test", side, price, 0, active, expire, "")], columns=LEVEL_COLS)


def test_break_vs_sweep_with_reclaim_window():
    df = candles([
        (10, 11, 9, 10), (10, 10.5, 8, 8.5),   # bar 1 trades below 9 and closes below
        (8.5, 9.5, 8, 9.2),                     # bar 2 closes back above 9
        (9.2, 10, 9, 9.8),
    ])
    lv = _level("low", 9, active=1)
    one = find_sweeps(df, lv, reclaim_bars=1).iloc[0]
    assert one.outcome == "break" and one.known_idx == 1 and one.extreme == 8
    two = find_sweeps(df, lv, reclaim_bars=2).iloc[0]
    assert two.outcome == "sweep" and two.reclaim_idx == 2 and two.direction == "bull"


def test_expired_level_not_swept():
    df = candles([(10, 11, 9, 10)] * 5 + [(10, 13, 9, 10)])
    assert find_sweeps(df, _level("high", 12, active=0, expire=3)).empty
    assert len(find_sweeps(df, _level("high", 12, active=0))) == 1


@pytest.fixture
def three_days():
    # Mon 2026-11-23 15:00 NY (partial day, skipped) through Thu 18:00 NY; NY = UTC-5
    idx = pd.date_range("2026-11-23 20:00", "2026-11-26 23:00", freq="5min", tz="UTC", name="time")
    df = pd.DataFrame({"open": 1.0, "high": 1.01, "low": 0.99, "close": 1.0}, index=idx)
    df.loc["2026-11-24 02:00", "high"] = 1.2   # 21:00 NY Mon -> Asian session of trading day Tue
    df.loc["2026-11-24 08:00", "low"] = 0.5    # 03:00 NY Tue, London
    df.loc["2026-11-24 15:00", "high"] = 1.5   # 10:00 NY Tue
    df.loc["2026-11-25 15:00", "high"] = 1.6   # Wed: runs Tue's high, closes back at 1.0
    return df


def test_key_levels(three_days):
    lv = key_levels(three_days).set_index(["name", "period"])
    tue = "2026-11-24"
    pos = three_days.index.get_loc
    assert lv.loc[("pdh", tue)].price == 1.5
    assert lv.loc[("pdl", tue)].price == 0.5
    assert lv.loc[("pdh", tue)].active_idx == pos(pd.Timestamp("2026-11-24 22:00", tz="UTC"))  # 17:00 NY
    assert lv.loc[("asia_high", tue)].price == 1.2
    assert lv.loc[("asia_high", tue)].active_idx == pos(pd.Timestamp("2026-11-24 05:00", tz="UTC"))
    assert lv.loc[("london_low", tue)].price == 0.5
    assert lv.loc[("midnight_open", tue)].source_idx == pos(pd.Timestamp("2026-11-24 05:00", tz="UTC"))
    assert "2026-11-23" not in lv.index.get_level_values("period")  # partial first day skipped
    assert "2026-11-27" not in lv.index.get_level_values("period")  # Thu still forming


def test_pdh_sweep(three_days):
    sw = find_sweeps(three_days, key_levels(three_days))
    s = sw[(sw.name == "pdh") & (sw.period == "2026-11-24")].iloc[0]
    assert s.taken_time == pd.Timestamp("2026-11-25 15:00", tz="UTC")
    assert s.outcome == "sweep" and s.extreme == 1.6


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))


# ---------------------------------------------------------------- SBR / RBS

def _flip_df(tail):
    """20 quiet candles (ATR about 1.0) around 100, then the given (open, high, low, close) rows."""
    base = [(100.0, 100.5, 99.5, 100.0)] * 20
    rows = base + tail
    idx = pd.date_range("2026-11-02 08:00", periods=len(rows), freq="5min", tz="UTC", name="time")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx, dtype=float)


def _break(side, level, idx):
    return pd.DataFrame([{"name": "pdh" if side == "high" else "pdl", "side": side, "level": level,
                          "period": "", "outcome": "break", "known_idx": idx}])


def test_rbs_break_move_away_retest_reject():
    from ict_analyzer.detectors.liquidity import level_flips
    df = _flip_df([(100.0, 101.2, 99.9, 101.1),   # 20: closes above 101 (the break)
                   (101.1, 102.0, 101.0, 101.8),  # 21: moves away (> 0.5 ATR above)
                   (101.8, 101.9, 101.0, 101.3),  # 22: low back at the level (touch), closes above -> RBS
                   (101.3, 102.5, 101.2, 102.4)])
    f = level_flips(df, _break("high", 101.0, 20))
    assert len(f) == 1
    r = f.iloc[0]
    assert (r.kind, r.direction, r.away_idx, r.touch_idx, r.signal_idx) == ("RBS", "bull", 21, 22, 22)
    assert r.extreme == 101.0


def test_sbr_is_the_mirror():
    from ict_analyzer.detectors.liquidity import level_flips
    df = _flip_df([(100.0, 100.1, 98.8, 98.9),    # break below 99
                   (98.9, 99.0, 98.0, 98.2),      # away
                   (98.2, 99.05, 98.1, 98.7)])    # back up to the level, closes below -> SBR
    f = level_flips(df, _break("low", 99.0, 20))
    assert list(f.kind) == ["SBR"] and f.iloc[0].extreme == 99.05


def test_failed_break_and_no_move_away_give_nothing():
    from ict_analyzer.detectors.liquidity import level_flips
    # closes back well below the broken high before any retest: the break failed
    failed = _flip_df([(100.0, 101.2, 99.9, 101.1), (101.1, 102.0, 101.0, 101.8),
                       (101.8, 101.9, 100.0, 100.2), (100.2, 101.5, 100.1, 101.4)])
    assert level_flips(failed, _break("high", 101.0, 20)).empty
    # never gets 0.5 ATR away from the level, so hovering around it is not a retest
    hover = _flip_df([(100.0, 101.2, 100.9, 101.1), (101.1, 101.3, 100.95, 101.2), (101.2, 101.3, 101.0, 101.1)])
    assert level_flips(hover, _break("high", 101.0, 20)).empty
