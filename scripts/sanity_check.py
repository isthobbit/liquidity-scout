"""Does the backtester find an edge when there is one, and charge costs when there isn't?

    python scripts/sanity_check.py

Three tests on D1 candles (built from M15, training period only, 16 symbols), all filled and managed
on the M15 candles by the same simulator the ICT models use (except the trailing-exit trend system):

  cheat    direction = sign of the NEXT 5 days' move (looks ahead on purpose). Must be strongly positive,
           or the simulator is failing to credit real edges.
  random   random direction every day. Must be about 0R before costs and -cost after,
           or there is a hidden bias (lookahead, wrong spread side, stop/target bug).
  trend    classic trend following, the real known effect:
             breakout 2R   close above the 55-day high (below the 55-day low) -> enter next open,
                           stop 2 ATR, target 2R (same fixed-target simulator as the ICT models)
             donchian      same entry and stop, but exit on a close beyond the 20-day opposite channel
                           (lets winners run; own simple daily loop, exits at next day's open)
           Trend following has a modest long-run edge and weak years, so a flat result here is a warning
           sign, not proof of a bug. Swaps (overnight financing) are ignored.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtest import TRAIN_SHARE, estimate_spread  # noqa: E402
from htf_study import ALL16  # noqa: E402
from research import show  # noqa: E402

from ict_analyzer.backtest.metrics import summarize, verdict  # noqa: E402
from ict_analyzer.backtest.simulator import simulate  # noqa: E402
from ict_analyzer.data import mt5_loader  # noqa: E402
from ict_analyzer.data.sessions import resample  # noqa: E402
from ict_analyzer.detectors.common import atr  # noqa: E402

START = "2020-04-01"
COLS = ["trades", "win_rate", "avg_r", "ci_low", "ci_high", "total_r", "max_dd_r"]


def setups_from(d1: pd.DataFrame, m15: pd.DataFrame, direction: np.ndarray, a: np.ndarray,
                stop_atr: float = 2.0, rr: float = 2.0) -> pd.DataFrame:
    """Market-order setups: decided at the close of day i, filled at the next M15 open."""
    idx = np.flatnonzero(direction != 0)
    idx = idx[~np.isnan(a[idx])]
    close = d1["close"].to_numpy()[idx]
    d = direction[idx]
    risk = stop_atr * a[idx]
    day_end = d1.index[idx] + pd.Timedelta("1D")
    m15_sig = np.searchsorted(m15.index, day_end, side="left") - 1
    return pd.DataFrame({
        "signal_idx": m15_sig, "signal_time": d1.index[idx], "direction": np.where(d > 0, "bull", "bear"),
        "order": "market", "entry": close, "stop": close - d * risk, "target": close + d * rr * risk, "risk": risk,
    })


def donchian(d1: pd.DataFrame, a: np.ndarray, spread: float, n_in=55, n_out=20, stop_atr=2.0) -> pd.DataFrame:
    """Breakout in, opposite 20-day channel out (at the next open), 2 ATR initial stop. R per trade."""
    o, h, l, c = (d1[k].to_numpy() for k in ("open", "high", "low", "close"))
    hi_in = d1["high"].rolling(n_in).max().shift(1).to_numpy()
    lo_in = d1["low"].rolling(n_in).min().shift(1).to_numpy()
    hi_out = d1["high"].rolling(n_out).max().shift(1).to_numpy()
    lo_out = d1["low"].rolling(n_out).min().shift(1).to_numpy()
    rows, i, n = [], n_in, len(d1)
    while i < n - 1:
        sig = 1 if c[i] > hi_in[i] else -1 if c[i] < lo_in[i] else 0
        if sig == 0 or np.isnan(a[i]):
            i += 1
            continue
        f = i + 1
        entry = o[f] + (spread if sig > 0 else 0)
        risk = stop_atr * a[i]
        stop = entry - sig * risk
        exit_px, j = None, f
        while j < n:
            if (sig > 0 and l[j] <= stop) or (sig < 0 and h[j] + spread >= stop):
                exit_px = stop
                if j > f:  # gapped through: filled at the open (shorts buy back at the ask)
                    exit_px = min(stop, o[j]) if sig > 0 else max(stop, o[j] + spread)
                break
            if j + 1 < n and ((sig > 0 and c[j] < lo_out[j]) or (sig < 0 and c[j] > hi_out[j])):
                exit_px = o[j + 1] + (0 if sig > 0 else spread)
                j += 1
                break
            j += 1
        if exit_px is None:
            break  # still open when the data ends
        rows.append({"signal_time": d1.index[i], "direction": "bull" if sig > 0 else "bear",
                     "r": sig * (exit_px - entry) / risk, "days": j - f})
        i = j
    return pd.DataFrame(rows)


def main():
    rng = np.random.default_rng(7)
    res = {k: [] for k in ("cheat", "random", "random (no cost)", "breakout 2R", "breakout 2R (no cost)",
                           "donchian", "donchian (no cost)")}
    for sym in ALL16:
        m15 = mt5_loader.load(sym, "M15")
        m15 = m15[m15.index >= pd.Timestamp(START, tz="UTC")]
        m15 = m15.iloc[:int(len(m15) * TRAIN_SHARE)]
        d1 = resample(m15, "1D")
        d1 = d1[d1["close"].notna()]
        a = atr(d1, 20).to_numpy()
        sp = estimate_spread(sym)
        c = d1["close"]
        hold = 288 * 3 * 20  # M15 bars: about 60 trading days

        def sim(direction, spread):
            s = setups_from(d1, m15, direction, a)
            return simulate(m15, s, spread=spread, slippage=spread / 4, max_hold=hold).assign(symbol=sym)

        future = np.sign(c.shift(-5) - c).fillna(0).to_numpy().astype(int)
        res["cheat"].append(sim(future, sp))
        rand = rng.choice([-1, 1], size=len(d1))
        res["random"].append(sim(rand, sp))
        res["random (no cost)"].append(sim(rand, 0.0))
        hi = d1["high"].rolling(55).max().shift(1)
        lo = d1["low"].rolling(55).min().shift(1)
        brk = np.where(c > hi, 1, np.where(c < lo, -1, 0))
        res["breakout 2R"].append(sim(brk, sp))
        res["breakout 2R (no cost)"].append(sim(brk, 0.0))
        res["donchian"].append(donchian(d1, a, sp).assign(symbol=sym))
        res["donchian (no cost)"].append(donchian(d1, a, 0.0).assign(symbol=sym))

    rows = {}
    for k, frames in res.items():
        t = pd.concat(frames, ignore_index=True)
        rows[k] = {**summarize(t), "pairs_up": int((t.groupby("symbol")["r"].mean() > 0).sum())}
        if k == "donchian":
            rows[k]["note"] = f"avg hold {t['days'].mean():.0f} days"
    table = pd.DataFrame(rows).T
    print(f"D1 sanity checks, 16 symbols, {START} to the end of the training period:\n")
    print(show(table, COLS + ["pairs_up", "note"]))
    print()
    for k in ("cheat", "random", "breakout 2R", "donchian"):
        print(f"{k:12s} {verdict(rows[k])}")


if __name__ == "__main__":
    main()
