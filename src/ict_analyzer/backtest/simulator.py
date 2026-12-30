"""Replay setups bar by bar and report results in R (multiples of the planned risk).

MT5 candles are BID prices, so the spread is applied where it really hurts:
  long   buys at ask (bid + spread), exits at bid
  short  sells at bid, exits at ask

When a candle is ambiguous the worse outcome is assumed:
  - stop and target inside the same candle -> stop
  - target touched on the candle that filled the order -> ignored (it may have come before the fill)
  - price gaps through the stop -> exit at the open, not at the stop

Orders: a setup with order == 'market' (column optional; default 'limit') is filled at the open of
the bar after the signal. R is then measured against the risk at that fill price, and the setup is
skipped if the open is already beyond the stop or the target.

Not modelled: spread widening at rollover/news, swap, commission (add it to `spread`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..detectors.common import first_true


def simulate(
    df: pd.DataFrame,
    setups: pd.DataFrame,
    spread: float,
    slippage: float = 0.0,
    entry_window: int = 24,
    max_hold: int = 288,
    one_at_a_time: bool = True,
) -> pd.DataFrame:
    """Add the trade result to each setup.

    spread, slippage: in price units (slippage applies to stop and time exits).
    entry_window: bars the limit order stays open after the signal.
    max_hold: bars after the fill before the trade is closed at market.
    one_at_a_time: ignore signals while an order or trade is still open.

    status: 'win' / 'loss' (by sign of r, for stop, target and time exits),
            'expired' (never filled), 'missed' (target reached before the fill),
            'skipped' (another trade was open), 'open' (data ended first).
    r is NaN unless the trade was closed.
    """
    o, h, l, c = (df[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    n = len(df)
    busy_until = -1
    results = []

    for s in setups.sort_values("signal_idx").itertuples():
        res = {"status": "", "fill_idx": -1, "exit_idx": -1, "exit_price": np.nan, "exit_reason": "", "r": np.nan}
        results.append((s.Index, res))
        sig = int(s.signal_idx)
        if one_at_a_time and sig < busy_until:
            res["status"] = "skipped"
            continue
        long = s.direction == "bull"
        # Prices this trade can deal at: enter on one side of the spread, exit on the other.
        add_in, add_out = (spread, 0.0) if long else (0.0, spread)
        entry, risk = s.entry, s.risk

        if getattr(s, "order", "limit") == "market":
            f = sig + 1
            if f >= n:
                res["status"], busy_until = "open", n
                continue
            entry = o[f] + add_in
            risk = (entry - s.stop) if long else (s.stop - entry)
            beyond_target = entry >= s.target if long else entry <= s.target
            if risk <= 0 or beyond_target:
                res["status"] = "skipped"
                continue
            res["fill_idx"] = f
            busy_until = f
        else:
            # --- waiting for the limit order to fill
            f = -1
        a, b = sig + 1, min(n, sig + 1 + entry_window)
        if f < 0:
            if long:
                fill = first_true(l[a:b] + add_in <= entry)
                gone = first_true(h[a:b] + add_out >= s.target)
            else:
                fill = first_true(h[a:b] + add_in >= entry)
                gone = first_true(l[a:b] + add_out <= s.target)
            if gone >= 0 and (fill < 0 or gone < fill):
                res["status"], busy_until = "missed", a + gone
                continue
            if fill < 0:
                res["status"], busy_until = ("expired" if b == sig + 1 + entry_window else "open"), b
                continue
            f = a + fill
            res["fill_idx"] = f

        # --- in the trade
        end = min(n, f + max_hold + 1)
        if long:
            hit_stop = first_true(l[f:end] + add_out <= s.stop)
            hit_tp = first_true(h[f + 1:end] + add_out >= s.target)
        else:
            hit_stop = first_true(h[f:end] + add_out >= s.stop)
            hit_tp = first_true(l[f + 1:end] + add_out <= s.target)
        i_stop = f + hit_stop if hit_stop >= 0 else n + 1
        i_tp = f + 1 + hit_tp if hit_tp >= 0 else n + 1

        sign = 1.0 if long else -1.0
        if i_stop <= i_tp and i_stop <= n:
            x, price, reason = i_stop, s.stop, "stop"
            if x > f:  # gapped through the stop: filled at the open
                price = min(price, o[x] + add_out) if long else max(price, o[x] + add_out)
            price -= sign * slippage
        elif i_tp <= n:
            x, price, reason = i_tp, s.target, "target"
        elif f + max_hold < n:
            x = f + max_hold
            price, reason = c[x] + add_out - sign * slippage, "time"
        else:
            res["status"], busy_until = "open", n
            continue

        r = sign * (price - entry) / risk
        res.update(status="win" if r > 0 else "loss", exit_idx=x, exit_price=price, exit_reason=reason, r=r)
        busy_until = x

    cols = ["status", "fill_idx", "exit_idx", "exit_price", "exit_reason", "r"]
    res_df = pd.DataFrame([r for _, r in results], index=[i for i, _ in results], columns=cols)
    return setups.join(res_df)
