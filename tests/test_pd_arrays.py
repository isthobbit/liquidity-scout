import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ict_analyzer.detectors.fvg import find_fvgs  # noqa: E402
from ict_analyzer.detectors.pd_arrays import (  # noqa: E402
    all_pd_arrays, balanced_price_ranges, breakers, inverse_fvgs, opening_gaps, order_blocks,
    ote_zones, rejection_blocks, volume_imbalances,
)
from ict_analyzer.detectors.structure import market_structure  # noqa: E402
from ict_analyzer.detectors.swings import find_swings  # noqa: E402


def candles(rows, start="2026-11-02 12:00", freq="5min"):
    idx = pd.date_range(start, periods=len(rows), freq=freq, tz="UTC", name="time")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx, dtype=float)


# up-leg, swing high 20 (bar 3), swing low 12.5 (bar 6), bullish break at 9, bearish MSS at 12
TREND = candles([
    (10, 12, 9, 11), (11, 14, 10, 13), (13, 17, 12, 16), (16, 20, 15, 18),
    (18, 19, 14, 15), (15, 16, 13, 14), (14, 15, 12.5, 14.5),
    (14.5, 17, 14, 16.5), (16.5, 19, 16, 18.5), (18.5, 24, 18, 23.5),
    (23.5, 24, 22, 22.5), (22.5, 23, 21, 21.5), (21.5, 22, 10, 10.5),
])


@pytest.fixture
def structure():
    return market_structure(TREND, find_swings(TREND, 2, 2))


def test_order_blocks(structure):
    obs = order_blocks(TREND, structure, require_displacement=False)
    bull = obs[obs.direction == "bull"].iloc[0]
    # lowest low of the leg is bar 6 (an up candle); the last down candle before it is bar 5
    assert (bull.start_idx, bull.formed_idx, bull.bottom, bull.top, bull.mid) == (5, 9, 13, 16, 14.5)
    assert bull.leg_far == 24 and bull.touched_idx == 12 and bull.invalidated_idx == 12
    bear = obs[obs.direction == "bear"].iloc[0]
    assert (bear.start_idx, bear.formed_idx, bear.bottom, bear.top) == (9, 12, 18, 24)
    body = order_blocks(TREND, structure, require_displacement=False, use_body=True)
    assert tuple(body.iloc[0][["bottom", "top"]]) == (14, 15)


def test_breaker_vs_mitigation(structure):
    obs = order_blocks(TREND, structure, require_displacement=False)
    b = breakers(TREND, obs).iloc[0]
    # no higher high than 24 before the bullish OB failed -> mitigation block, now bearish
    assert (b.kind, b.direction, b.formed_idx, b.swept) == ("mitigation", "bear", 12, False)
    rows = TREND.values.tolist()
    rows[10] = [23.5, 25, 22, 22.5]  # a higher high first: liquidity above 24 taken
    df = candles(rows)
    obs2 = order_blocks(df, market_structure(df, find_swings(df, 2, 2)), require_displacement=False)
    assert breakers(df, obs2).iloc[0].kind == "breaker"


def test_ote(structure):
    z = ote_zones(TREND, structure, require_displacement=False)
    bull = z[z.direction == "bull"].iloc[0]
    rng = 24 - 12.5
    assert bull.top == pytest.approx(24 - 0.62 * rng) and bull.bottom == pytest.approx(24 - 0.79 * rng)
    assert bull.mid == pytest.approx(24 - 0.705 * rng)
    assert bull.touched_idx == 12 and bull.invalidated_idx == 12  # closed below the leg origin 12.5


def test_inverse_fvg():
    df = candles([(10, 11, 9, 10), (10, 16, 10, 16), (16, 18, 13, 17), (17, 17, 14, 15),
                  (15, 15, 12, 13), (13, 13, 10, 10.5), (10.5, 12.5, 10, 12)])
    z = inverse_fvgs(df, find_fvgs(df)).iloc[0]
    assert (z.direction, z.bottom, z.top, z.formed_idx, z.fvg_formed_idx) == ("bear", 11, 13, 5, 2)
    assert z.touched_idx == 6  # rallied back into the gap from below


def test_balanced_price_range():
    df = candles([(10, 11, 9, 10.5), (10.5, 15, 10.5, 14.5), (14.5, 16, 13, 15.5),  # bull FVG [11, 13]
                  (15.5, 15.5, 12, 12.2), (12.2, 12.2, 9, 9.5), (9.5, 11.5, 8, 8.5)])
    f = find_fvgs(df)  # bear FVGs [12.2, 13] at bar 4 and [11.5, 12] at bar 5
    assert list(f.direction) == ["bull", "bear", "bear"]
    z = balanced_price_ranges(df, f)
    assert [tuple(r) for r in z[["direction", "bottom", "top", "formed_idx"]].values] == [
        ("bear", 12.2, 13, 4), ("bear", 11.5, 12, 5)]
    assert balanced_price_ranges(df, f, max_gap_bars=2).formed_idx.tolist() == [4]


def test_volume_imbalance():
    df = candles([(10, 12, 9, 11), (11.5, 13, 10.8, 12.5), (12.5, 13, 11.2, 11.3)])
    z = volume_imbalances(df).iloc[0]
    assert (z.direction, z.bottom, z.top, z.formed_idx, z.touched_idx) == ("bull", 11, 11.5, 1, 2)
    # wicks don't overlap -> a real gap, not a volume imbalance
    assert volume_imbalances(candles([(10, 11, 9, 11), (11.5, 13, 11.2, 12.5)])).empty


def test_rejection_block():
    df = candles([(10, 11, 9, 10.5), (10.5, 11.5, 10, 11), (11, 16, 10.8, 11.5),  # long upper wick
                  (11.5, 12, 10, 10.5), (10.5, 11, 9.5, 10), (10, 13, 9.5, 12)])
    z = rejection_blocks(df, find_swings(df, 2, 2))
    r = z[z.direction == "bear"].iloc[0]
    assert (r.start_idx, r.formed_idx, r.bottom, r.top) == (2, 4, 11.5, 16)
    assert r.touched_idx == 5


def test_opening_gaps():
    # Thu 2026-11-26 15:00 -> Mon 2026-11-30 01:00 NY (UTC-5); 17:00 NY = 22:00 UTC
    idx = pd.date_range("2026-11-26 20:00", "2026-11-30 06:00", freq="1h", tz="UTC", name="time")
    idx = idx[(idx < "2026-11-27 22:00") | (idx >= "2026-11-29 23:00")]  # weekend gap
    df = pd.DataFrame({"open": 1.0, "high": 1.1, "low": 0.9, "close": 1.0}, index=idx)
    df.loc["2026-11-26 22:00", ["open", "high"]] = [1.05, 1.1]   # first bar of Friday's forex day: gap up
    df.loc["2026-11-29 23:00", ["open", "low"]] = [0.95, 0.9]    # weekend gap down 0.05
    z = opening_gaps(df)
    assert list(z.kind) == ["ndog", "nwog"] and list(z.direction) == ["bull", "bear"]
    assert z.iloc[0].bottom == 1.0 and z.iloc[0].top == 1.05


def test_all_pd_arrays_no_lookahead():
    rng = np.random.default_rng(4)
    p = 100 + np.cumsum(rng.normal(0, 0.05, 4000 * 20)).reshape(4000, 20)
    o = np.r_[100.0, p[:-1, -1]]
    idx = pd.date_range("2026-03-02", periods=4000, freq="5min", tz="UTC", name="time")
    df = pd.DataFrame({"open": o, "high": np.maximum(o, p.max(1)), "low": np.minimum(o, p.min(1)),
                       "close": p[:, -1]}, index=idx)

    def build(d):
        sw = find_swings(d, 3, 3)
        z = all_pd_arrays(d, sw, market_structure(d, sw), find_fvgs(d))
        return z[["kind", "direction", "top", "bottom", "start_idx", "formed_idx"]]

    full = build(df)
    # (random-walk candles open at the previous close, so they have no gaps or volume imbalances)
    assert set(full.kind) >= {"ob", "breaker", "mitigation", "ifvg", "bpr", "rejection", "ote"}
    for cut in (1500, 2900):
        part = build(df.iloc[:cut])
        exp = full[full.formed_idx < cut]
        key = ["kind", "formed_idx", "start_idx", "direction", "top", "bottom"]
        pd.testing.assert_frame_equal(part.sort_values(key).reset_index(drop=True),
                                      exp.sort_values(key).reset_index(drop=True), check_dtype=False)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
