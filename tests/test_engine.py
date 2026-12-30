import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ict_analyzer.backtest.simulator import simulate  # noqa: E402
from ict_analyzer.confluence.engine import find_setups  # noqa: E402
from ict_analyzer.confluence.models import MODELS, run_model, variants  # noqa: E402
from ict_analyzer.confluence.setups import detect, sweep_mss_fvg  # noqa: E402
from ict_analyzer.detectors.pd_arrays import unicorns  # noqa: E402


def random_walk(n_bars, seed, ticks=20):
    rng = np.random.default_rng(seed)
    p = 2000 + np.cumsum(rng.normal(0, 0.25, n_bars * ticks)).reshape(n_bars, ticks)
    o = np.r_[2000.0, p[:-1, -1]]
    idx = pd.date_range("2026-01-04 23:00", periods=n_bars * 2, freq="5min", tz="UTC", name="time")
    idx = idx[idx.day_of_week < 5][:n_bars]
    return pd.DataFrame({"open": o, "high": np.maximum(o, p.max(1)), "low": np.minimum(o, p.min(1)),
                         "close": p[:, -1]}, index=idx)


@pytest.fixture(scope="module")
def walk():
    df = random_walk(9000, seed=11)
    return df, detect(df, full=True)


def test_engine_matches_original(walk):
    _, det = walk
    for kw in ({}, {"bias": "h4"}, {"target": "liquidity"}, {"killzones": None}):
        old = sweep_mss_fvg(det, **kw)
        eng = {k: v for k, v in kw.items() if k != "killzones"}
        if "killzones" in kw:
            eng["windows"] = {}
        new = find_setups(det, **eng)
        assert len(old) > 0 and len(old) == len(new)
        for col in ("signal_idx", "entry", "stop", "target"):
            np.testing.assert_allclose(old[col].to_numpy(float), new[col].to_numpy(float))


@pytest.mark.parametrize("model", list(MODELS))
def test_models_no_lookahead(walk, model):
    df, det = walk
    cfg = list(variants(model).values())[-1]  # the most filtered variant
    full = find_setups(det, model=model, **cfg)
    for cut in (4000, 7000):
        part = find_setups(detect(df.iloc[:cut], full=True), model=model, **cfg)
        exp = full[full.signal_idx < cut - 1].reset_index(drop=True)
        got = part[part.signal_idx < cut - 1].reset_index(drop=True)
        cols = ["signal_idx", "direction", "entry", "stop", "target", "zone_kind", "swept"]
        pd.testing.assert_frame_equal(got[cols], exp[cols], check_dtype=False)


def test_every_model_produces_setups(walk):
    _, det = walk
    counts = {m: len(run_model(det, m, windows={})) for m in MODELS if m not in ("asia_sweep", "london_close")}
    assert all(c > 0 for c in counts.values()), counts


def candles(rows):
    idx = pd.date_range("2026-11-02 12:00", periods=len(rows), freq="5min", tz="UTC", name="time")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx, dtype=float)


def test_market_order_fills_next_open():
    df = candles([(100, 101, 99, 100.5), (101, 102, 100.5, 101.5), (101.5, 106, 101, 105)])
    s = pd.DataFrame([{"signal_idx": 0, "direction": "bull", "order": "market", "entry": 100.5,
                       "stop": 99.0, "target": 105.0, "risk": 1.5}])
    t = simulate(df, s, spread=0.0).iloc[0]
    # filled at bar 1's open (101), risk 2.0, target 105 hit on bar 2 -> +2R
    assert (t.fill_idx, t.status, t.r) == (1, "win", 2.0)
    s.loc[0, "stop"] = 101.5  # next open is already below the stop
    assert simulate(df, s, spread=0.0).iloc[0].status == "skipped"


def test_unicorn_overlap():
    df = candles([(100, 101, 99, 100)] * 10)
    brk = pd.DataFrame([{"kind": "breaker", "direction": "bull", "top": 105.0, "bottom": 102.0,
                         "start_idx": 1, "formed_idx": 5}])
    fv = pd.DataFrame([{"direction": "bull", "top": 104.0, "bottom": 101.0, "formed_idx": 6},
                       {"direction": "bull", "top": 104.0, "bottom": 101.0, "formed_idx": 9}])
    u = unicorns(df, brk, fv)
    assert len(u) == 1 and (u.iloc[0].bottom, u.iloc[0].top, u.iloc[0].formed_idx) == (102, 104, 6)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))


def test_engulfing_pattern():
    from ict_analyzer.confluence.patterns import engulfing
    df = candles([(100, 101, 99.5, 100.8),   # up candle
                  (101, 101.2, 99.0, 99.5),  # down, body 101 -> 99.5 covers 100 -> 100.8: bearish engulfing
                  (99.5, 100.0, 99.2, 99.8),  # small up candle inside: nothing
                  (99.9, 100.0, 99.0, 99.6)])  # down but body does not cover: nothing
    assert list(engulfing(df)) == [0, -1, 0, 0]
    up = candles([(101, 101.2, 99.9, 100.2), (100.0, 101.6, 99.8, 101.5)])
    assert list(engulfing(up)) == [0, 1]


def test_sbr_with_engulfing_waits_for_the_engulfing_candle():
    """SBR retest: first close back below the level is a plain candle; the engulfing comes 2 bars later."""
    from ict_analyzer.confluence.engine import _flip_setups
    from types import SimpleNamespace
    quiet = [(100.0, 100.5, 99.5, 100.0)] * 20
    tail = [(100.0, 100.1, 98.8, 98.9),    # 20: closes below support 99 (break)
            (98.9, 99.0, 98.0, 98.2),      # 21: away
            (98.2, 99.05, 98.1, 98.7),     # 22: touch from below, closes below: plain SBR signal
            (98.7, 98.95, 98.5, 98.9),     # 23: small up candle
            (98.9, 99.0, 97.9, 98.0)]      # 24: bearish engulfing below the level -> signal here
    df = candles(quiet + tail)
    n = len(df)
    brk = pd.DataFrame([{"name": "pdl", "side": "low", "level": 99.0, "period": "", "outcome": "break",
                         "known_idx": 20}])
    det = SimpleNamespace(df=df, sweeps=brk, swing_sweeps=None, zones=None, atr=np.ones(n),
                          bias={"h4": np.zeros(n, int), "d1": np.zeros(n, int)}, killzone=np.array([""] * n))
    args = (det, "t", None, np.ones(n, bool), None, "rr", 2.0, 1.5, 10.0, None, 0.1, (), 0.5, 48)
    plain = _flip_setups(*args)
    eng = _flip_setups(*args, None, True)
    assert list(plain.signal_idx) == [22] and list(eng.signal_idx) == [24]
    assert eng.iloc[0].anchor_kind == "SBR+ENG"
    assert eng.iloc[0].stop == pytest.approx(99.05 + 0.1)  # beyond the retest high
