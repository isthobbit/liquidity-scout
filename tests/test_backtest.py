import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ict_analyzer.backtest.metrics import summarize  # noqa: E402
from ict_analyzer.backtest.simulator import simulate  # noqa: E402
from ict_analyzer.confluence.setups import Detections, detect, sweep_mss_fvg  # noqa: E402
from ict_analyzer.detectors.bias import combine, htf_bias  # noqa: E402


def candles(rows, start="2026-11-02 12:00"):
    idx = pd.date_range(start, periods=len(rows), freq="5min", tz="UTC", name="time")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx, dtype=float)


def random_walk(n_bars, seed, ticks=30):
    """Driftless M5 candles built from ticks, so highs/lows are consistent with the path."""
    rng = np.random.default_rng(seed)
    path = 2000 + np.cumsum(rng.normal(0, 0.2, n_bars * ticks))
    p = path.reshape(n_bars, ticks)
    o = np.r_[2000.0, p[:-1, -1]]
    idx = pd.date_range("2026-01-05", periods=n_bars * 2, freq="5min", tz="UTC", name="time")
    idx = idx[idx.day_of_week < 5][:n_bars]
    return pd.DataFrame({"open": o, "high": np.maximum(o, p.max(axis=1)),
                         "low": np.minimum(o, p.min(axis=1)), "close": p[:, -1]}, index=idx)


# ---------------------------------------------------------------- simulator, hand-checked

def setup(direction="bull", entry=100.0, stop=98.0, target=104.0, signal=0):
    return pd.DataFrame([{"signal_idx": signal, "direction": direction, "entry": entry, "stop": stop,
                          "target": target, "risk": abs(entry - stop)}])


def one(rows, s=None, **kw):
    return simulate(candles(rows), setup() if s is None else s, **{"spread": 0.0, **kw}).iloc[0]


SIGNAL = (101, 102, 101, 101.5)
FILL = (101, 101, 99.5, 100.5)


def test_long_win():
    t = one([SIGNAL, FILL, (100.5, 104.5, 100, 104)])
    assert (t.status, t.exit_reason, t.r, t.fill_idx, t.exit_idx) == ("win", "target", 2.0, 1, 2)


def test_long_loss_with_slippage():
    t = one([SIGNAL, FILL, (100, 100, 97.5, 98)], slippage=0.2)
    assert t.status == "loss" and t.r == pytest.approx(-1.1)


def test_stop_wins_when_bar_hits_both():
    assert one([SIGNAL, FILL, (100, 105, 97, 104)]).r == -1


def test_target_on_fill_bar_is_ignored():
    t = one([SIGNAL, (101, 103.9, 99.5, 100.5), (100, 100, 97, 97)])
    assert t.r == -1
    # fill bar spans entry and target: not a win, the trade runs on and is stopped
    t = one([SIGNAL, (101, 105, 99.5, 100.5), (100, 100, 97, 97)])
    assert t.r == -1


def test_gap_through_stop_exits_at_open():
    assert one([SIGNAL, FILL, (96, 97, 95, 96)]).r == -2


def test_spread_blocks_long_fill_and_short_exit():
    # ask low = 99.8 + 0.3 = 100.1: a long limit at 100 is not filled
    assert one([SIGNAL, (101, 101, 99.8, 100.5)], spread=0.3, entry_window=1).status == "expired"
    # short at 100, target 96: bid low 95.9 means ask 96.2, so the target is not filled
    s = setup("bear", 100.0, 102.0, 96.0)
    rows = [(99, 99, 98, 99), (99, 100.2, 98.5, 99.5), (99, 99, 95.9, 97), (97, 97, 95.5, 96)]
    t = one(rows, s, spread=0.3)
    assert t.status == "win" and t.exit_idx == 3
    # bid high 101.8 means ask 102.1: the short is stopped
    assert one(rows[:2] + [(99, 101.8, 99, 101)], s, spread=0.3).r == -1


def test_missed_time_exit_and_open():
    assert one([SIGNAL, (102, 104.5, 101, 104), FILL]).status == "missed"
    t = one([SIGNAL, FILL, (100.5, 101.5, 100, 101)], max_hold=1)
    assert t.exit_reason == "time" and t.r == 0.5
    assert one([SIGNAL, FILL, (100.5, 101.5, 100, 101)]).status == "open"


def test_one_at_a_time():
    s = pd.concat([setup(signal=0), setup(signal=1)], ignore_index=True)
    df = candles([SIGNAL, FILL, FILL, (100.5, 104.5, 100, 104)])
    assert list(simulate(df, s, spread=0).status) == ["win", "skipped"]


def test_summary():
    s = summarize(pd.DataFrame({"r": [2, -1, -1, 2, np.nan]}))
    assert (s["setups"], s["trades"], s["win_rate"], s["avg_r"], s["total_r"]) == (5, 4, 0.5, 0.5, 2)
    assert s["max_dd_r"] == 2 and s["profit_factor"] == 2


# ---------------------------------------------------------------- setup logic, hand-checked

def make_det(kz="london", touched=-1, extra_low=None):
    """Sweep of pdl at bar 2 (low 95), MSS at bar 5, FVG [101, 103] formed at bar 6."""
    df = candles([(100, 101, 99, 100)] * 10)
    df.iloc[2, df.columns.get_loc("low")] = 95
    if extra_low is not None:
        df.iloc[4, df.columns.get_loc("low")] = extra_low
    return Detections(
        df=df,
        sweeps=pd.DataFrame([{"name": "pdl", "direction": "bull", "outcome": "sweep",
                              "taken_idx": 2, "known_idx": 2, "extreme": 95.0}]),
        structure=pd.DataFrame([{"idx": 5, "direction": "bull", "kind": "MSS", "displacement": True}]),
        fvgs=pd.DataFrame([{"direction": "bull", "start_idx": 4, "formed_idx": 6, "touched_idx": touched,
                            "top": 103.0, "bottom": 101.0, "ce": 102.0}]),
        killzone=np.array([kz] * 10), atr=np.full(10, 10.0))


def test_setup_prices():
    s = sweep_mss_fvg(make_det())
    assert len(s) == 1
    s = s.iloc[0]
    assert (s.signal_idx, s.entry, s.stop, s.target, s.swept) == (6, 103, 94, 121, "pdl")
    assert sweep_mss_fvg(make_det(), entry_at="ce").iloc[0].entry == 102


def test_bias_filter():
    det = make_det()
    det.bias = {"h4": np.ones(10, dtype=int), "d1": np.full(10, -1)}
    assert len(sweep_mss_fvg(det, bias="h4")) == 1
    assert sweep_mss_fvg(det, bias="d1").empty
    assert sweep_mss_fvg(det, bias="h4+d1").empty     # they disagree
    assert list(combine(np.array([1, 1, -1, 0]), np.array([1, -1, -1, 0]))) == [1, 0, -1, 0]


def test_liquidity_target():
    # entry 103, stop 94 -> risk 9. Candidates above: 110 (0.8R, too close), 120 (1.9R), 125, and
    # 116 which was already taken at bar 5 (before the signal at 6).
    det = make_det()
    det.targets = pd.DataFrame([
        ("pdh", "high", 110.0, 0, 99), ("eqh", "high", 120.0, 0, 99), ("pwh", "high", 125.0, 0, 99),
        ("swing_high", "high", 116.0, 0, 5), ("pdl", "low", 90.0, 0, 99),
    ], columns=["name", "side", "price", "active_idx", "dead_idx"])
    s = sweep_mss_fvg(det, target="liquidity", min_rr=1.5).iloc[0]
    assert (s.target, s.target_name) == (120, "eqh") and s.planned_rr == pytest.approx(17 / 9)
    assert sweep_mss_fvg(det, target="liquidity", min_rr=1.5, max_rr=1.8).empty


def test_htf_bias_waits_for_candle_close():
    df = random_walk(4000, seed=5)
    b = htf_bias(df, "4h")
    assert set(np.unique(b)) <= {-1, 0, 1} and (b != 0).mean() > 0.9
    changes = np.flatnonzero(np.diff(b) != 0) + 1
    ny = df.index.tz_convert("America/New_York")
    # a new bias appears on the last M5 bar of an H4 candle (H4 opens 17, 21, 1, 5, 9, 13 NY):
    # signals are judged at the close of their bar, which is when the H4 candle closes
    assert ((ny[changes].hour % 4 == 0) & (ny[changes].minute == 55)).all()


def test_setup_rejections():
    assert sweep_mss_fvg(make_det(kz="")).empty                      # outside killzones
    assert len(sweep_mss_fvg(make_det(kz=""), killzones=None)) == 1
    assert sweep_mss_fvg(make_det(touched=6)).empty                  # gap already used at the signal
    assert len(sweep_mss_fvg(make_det(touched=7))) == 1              # touched later: unknown at the signal
    assert sweep_mss_fvg(make_det(extra_low=94)).empty               # sweep low was broken
    assert sweep_mss_fvg(make_det(), max_bars_to_mss=2).empty        # MSS came too late


# ---------------------------------------------------------------- whole pipeline

@pytest.mark.parametrize("require_sweep, at_least", [(True, 10), (False, 40)])
def test_no_lookahead(require_sweep, at_least):
    """Cutting off the future must not change any setup that was already signalled."""
    def build(d):
        return sweep_mss_fvg(detect(d, include_swing_sweeps=True), killzones=None, require_sweep=require_sweep,
                             allow_bos=True, bias="h4", target="liquidity", min_rr=1.0)

    df = random_walk(6000, seed=3)
    full = build(df)
    assert len(full) >= at_least
    step = max(1, len(full) // 8)
    cuts = [int(i) + 1 for i in full.signal_idx.iloc[2::step]] + [2500, 4000]  # some right at a signal
    for cut in cuts:
        expected = full[full.signal_idx < cut].reset_index(drop=True)
        pd.testing.assert_frame_equal(build(df.iloc[:cut]), expected, check_dtype=False)


@pytest.mark.parametrize("require_sweep", [True, False])
def test_random_prices_show_no_edge(require_sweep):
    """On driftless random prices with no costs, a clear profit would mean the backtester cheats."""
    r = []
    for seed in range(4):
        df = random_walk(15000, seed=seed)
        det = detect(df, include_swing_sweeps=True)
        r.append(simulate(df, sweep_mss_fvg(det, killzones=None, require_sweep=require_sweep), spread=0.0))
    s = summarize(pd.concat(r))
    assert s["trades"] > 100
    assert s["ci_low"] < 0 and s["avg_r"] > -0.25  # slightly negative is expected: ties count as losses


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
