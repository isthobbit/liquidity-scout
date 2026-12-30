"""Summary statistics for simulated trades, in R."""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_TRADES = 100  # below this, treat results as anecdotal


def summarize(trades: pd.DataFrame) -> dict:
    """Stats over closed trades.

    avg_r is the expectancy per trade. ci_low / ci_high is its approximate 95% range:
    if it includes 0, the result cannot be told apart from luck.
    """
    r = trades["r"].dropna().to_numpy(dtype=float)
    n = len(r)
    out = {"setups": len(trades), "trades": n, "win_rate": np.nan, "avg_r": np.nan, "ci_low": np.nan,
           "ci_high": np.nan, "total_r": 0.0, "profit_factor": np.nan, "max_dd_r": 0.0}
    if n == 0:
        return out
    gains, losses = r[r > 0].sum(), -r[r <= 0].sum()
    equity = np.concatenate([[0.0], np.cumsum(r)])
    half = 1.96 * r.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    out.update(win_rate=(r > 0).mean(), avg_r=r.mean(), ci_low=r.mean() - half, ci_high=r.mean() + half,
               total_r=r.sum(), profit_factor=gains / losses if losses > 0 else np.inf,
               max_dd_r=(np.maximum.accumulate(equity) - equity).max())
    return out


def summarize_by(trades: pd.DataFrame, column: str) -> pd.DataFrame:
    return pd.DataFrame({key: summarize(g) for key, g in trades.groupby(column)}).T


def verdict(stats: dict) -> str:
    """One plain-English line on how far the numbers can be trusted."""
    if stats["trades"] == 0:
        return "No closed trades."
    if stats["trades"] < MIN_TRADES:
        return f"Only {stats['trades']} trades (want {MIN_TRADES}+): too few to conclude anything."
    if stats["ci_low"] > 0:
        return "Positive beyond normal luck on this data. Confirm on the holdout before trusting it."
    if stats["ci_high"] < 0:
        return "Losing beyond normal luck on this data."
    return "Cannot be told apart from break-even."
