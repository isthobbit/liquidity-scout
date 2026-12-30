import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ict_analyzer.data.sessions import add_session_columns  # noqa: E402
from ict_analyzer.detectors.context import (  # noqa: E402
    context_features, daily_candle_bias, draw_on_liquidity, ipda_ranges, session_opens,
    session_projections,
)
from ict_analyzer.detectors.liquidity import LEVEL_COLS  # noqa: E402

UTC = "UTC"


def flat_days(start="2026-11-23 22:00", end="2026-11-27 21:55"):
    """M5 bars from Mon 17:00 NY (trading day Tue 11-24) to Fri 16:55 NY; NY = UTC-5."""
    idx = pd.date_range(start, end, freq="5min", tz=UTC, name="time")
    return pd.DataFrame({"open": 1.0, "high": 1.01, "low": 0.99, "close": 1.0}, index=idx)


def ts(s):
    return pd.Timestamp(s, tz=UTC)


@pytest.fixture
def biased():
    df = flat_days()
    df.loc[ts("2026-11-25 15:00"), "low"] = 0.98             # Wed sweeps Tue's low 0.99 ...
    df.loc[ts("2026-11-25 21:55"), "close"] = 1.005          # ... and closes back above: bullish
    df.loc[ts("2026-11-26 21:55"), ["low", "close"]] = 0.97  # Thu closes below Wed's low: bearish
    return df


def test_daily_candle_bias(biased):
    b = pd.Series(daily_candle_bias(biased), index=biased.index)
    assert b[ts("2026-11-25 21:50")] == 0       # Tue vs (nothing): unknown; Wed not finished
    assert b[ts("2026-11-25 21:55")] == 1       # known at the close of Wed's last bar
    assert b[ts("2026-11-26 12:00")] == 1
    assert b[ts("2026-11-26 21:55")] == -1
    assert b[ts("2026-11-27 12:00")] == -1


def test_ipda_ranges(biased):
    r = ipda_ranges(biased, lookbacks=(2,))
    assert np.isnan(r.loc[ts("2026-11-25 12:00"), "ipda2_low"])        # only 1 completed day
    assert r.loc[ts("2026-11-26 12:00"), "ipda2_low"] == 0.98           # Tue + Wed
    assert r.loc[ts("2026-11-27 12:00"), "ipda2_low"] == 0.97           # Wed + Thu
    assert r.loc[ts("2026-11-27 12:00"), "ipda2_high"] == 1.01


def test_cbdr_projections():
    df = flat_days()
    df.loc[ts("2026-11-25 20:00"), "high"] = 1.02  # 15:00 NY Wed, inside CBDR (14:00-20:00)
    lv = session_projections(df).set_index(["name", "period"])
    hi = lv.loc[("cbdr_high", "2026-11-25")]
    assert hi.price == 1.02 and hi["size"] == pytest.approx(0.03)
    assert lv.loc[("cbdr_sd+2", "2026-11-25")].price == pytest.approx(1.08)
    assert lv.loc[("cbdr_sd-2.5", "2026-11-25")].price == pytest.approx(0.99 - 0.075)
    pos = df.index.get_loc
    assert hi.active_idx == pos(ts("2026-11-26 01:00"))   # from 20:00 NY Wed
    assert hi.expire_idx == pos(ts("2026-11-26 21:55"))   # to the end of trading day Thu
    assert ("cbdr_high", "2026-11-27") not in lv.index    # Fri's CBDR is cut off by the 17:00 close
    assert ("asia_sd+1", "2026-11-25") in lv.index and ("asia_high", "2026-11-25") not in lv.index


def test_session_opens():
    df = flat_days()
    df.loc[ts("2026-11-25 14:30"), "open"] = 1.003  # 09:30 NY Wed
    op = session_opens(df).set_index(["name", "period"])
    assert op.loc[("ny0930_open", "2026-11-25")].price == 1.003
    assert op.loc[("ny0830_open", "2026-11-25")].source_idx == df.index.get_loc(ts("2026-11-25 13:30"))


def test_draw_on_liquidity():
    df = flat_days().iloc[:200]
    lv = pd.DataFrame([("pdh", "high", 1.05, 0, 10, -1, ""), ("pdl", "low", 0.9, 0, 0, -1, ""),
                       ("pwh", "high", 1.2, 0, 0, -1, "")], columns=LEVEL_COLS)
    df.iloc[60, df.columns.get_loc("high")] = 1.06  # takes the 1.05 high at bar 60
    d = draw_on_liquidity(df, lv)
    assert (d.liq_above.iloc[5], d.liq_above_name.iloc[5], d.draw.iloc[5]) == (1.2, "pwh", -1)
    assert (d.liq_above.iloc[20], d.liq_above_name.iloc[20], d.draw.iloc[20]) == (1.05, "pdh", 1)
    assert d.liq_above.iloc[60] == 1.2 and d.liq_below.iloc[60] == 0.9


def test_macros_and_weekday():
    s = add_session_columns(flat_days())
    assert s.loc[ts("2026-11-25 14:55"), "macro"] == "m0950"          # 09:55 NY
    assert s.loc[ts("2026-11-25 15:30"), "killzone"] == "london_close"  # 10:30 NY
    assert s.loc[ts("2026-11-25 15:30"), "weekday"] == 2               # Wednesday
    assert s.loc[ts("2026-11-25 23:00"), "weekday"] == 3               # 18:00 NY Wed = Thursday's session


def test_context_no_lookahead():
    rng = np.random.default_rng(6)
    n = 12 * 24 * 90
    p = 1.1 + np.cumsum(rng.normal(0, 0.0002, n * 10)).reshape(n, 10)
    o = np.r_[1.1, p[:-1, -1]]
    idx = pd.date_range("2026-01-04 22:00", periods=n, freq="5min", tz=UTC, name="time")
    df = pd.DataFrame({"open": o, "high": np.maximum(o, p.max(1)), "low": np.minimum(o, p.min(1)),
                       "close": p[:, -1]}, index=idx)
    full = context_features(df)
    assert full["ipda20_high"].notna().mean() > 0.6 and full["dr_pos"].notna().mean() > 0.9
    assert set(full["draw"].unique()) <= {-1, 0, 1} and (full["draw"] != 0).mean() > 0.5
    for cut in (9000, 17000):
        part = context_features(df.iloc[:cut])
        pd.testing.assert_frame_equal(part, full.iloc[:cut], check_dtype=False)
    lv_full = session_projections(df)
    lv_part = session_projections(df.iloc[:17000])
    known = lv_full[lv_full.active_idx < 17000 - 1].drop(columns="expire_idx").reset_index(drop=True)
    pd.testing.assert_frame_equal(lv_part[lv_part.active_idx < 17000 - 1].drop(columns="expire_idx")
                                  .reset_index(drop=True), known, check_dtype=False)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
