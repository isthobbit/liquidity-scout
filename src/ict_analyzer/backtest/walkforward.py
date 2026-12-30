"""Pool several symbols and test settings with walk-forward selection.

Walk-forward here means: for each test year, choose the setting that did best on all earlier
years (pooled over symbols), then record how that choice did in the test year. Joining the test
years gives an estimate of "tune, then trade" that was never tuned on its own data.

Detectors run once per symbol over the whole period. That is safe because every detector and
setup only uses information available at the signal bar (checked by tests/test_backtest.py).
"""
from __future__ import annotations

import itertools

import pandas as pd

from ..confluence.setups import Detections, sweep_mss_fvg
from .metrics import summarize
from .simulator import simulate


def config_name(cfg: dict) -> str:
    parts = [f"bias {cfg.get('bias') or 'none'}",
             "liq target" if cfg.get("target") == "liquidity" else f"{cfg.get('rr', 2.0):g}R",
             "MSS/BOS" if cfg.get("allow_bos") else "MSS"]
    return ", ".join(parts)


def grid(**options: list) -> list[dict]:
    """All combinations, e.g. grid(bias=[None, 'h4'], target=['rr', 'liquidity'])."""
    keys = list(options)
    return [dict(zip(keys, combo)) for combo in itertools.product(*options.values())]


def run_config(dets: dict[str, Detections], spreads: dict[str, float], cfg: dict,
               slippage_share: float = 0.25) -> pd.DataFrame:
    """Trades of one setting on every symbol, with a `symbol` column."""
    frames = []
    for sym, det in dets.items():
        setups = sweep_mss_fvg(det, **cfg)
        t = simulate(det.df, setups, spread=spreads[sym], slippage=spreads[sym] * slippage_share)
        t.insert(0, "symbol", sym)
        frames.append(t)
    return pd.concat(frames, ignore_index=True)


def pooled_table(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per setting: pooled stats, plus avg R per symbol and how many symbols are positive."""
    rows = {}
    for name, trades in results.items():
        row = summarize(trades)
        per = trades.groupby("symbol")["r"].mean()
        for sym, v in per.items():
            row[f"{sym}_r"] = v
        row["pairs_up"] = int((per > 0).sum())
        rows[name] = row
    return pd.DataFrame(rows).T


def walk_forward(results: dict[str, pd.DataFrame], test_years: list[int], min_trades: int = 50,
                 baseline: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pick the best setting on years before each test year, apply it to the test year.

    results: setting name -> trades (with signal_time). Selection uses pooled avg R among settings
    with at least min_trades closed trades before the test year.
    Returns (one row per test year, the joined out-of-sample trades).
    """
    years = {name: pd.DatetimeIndex(t["signal_time"]).tz_convert("America/New_York").year
             for name, t in results.items()}
    fold_rows, oos = [], []
    for y in test_years:
        scores = {}
        for name, t in results.items():
            past = t[years[name] < y]
            s = summarize(past)
            if s["trades"] >= min_trades:
                scores[name] = s["avg_r"]
        if not scores:
            continue
        pick = max(scores, key=scores.get)
        test = results[pick][years[pick] == y].copy()
        test["config"], test["test_year"] = pick, y
        oos.append(test)
        s_test = summarize(test)
        row = {"test_year": y, "picked": pick, "in_sample_r": scores[pick],
               "oos_trades": s_test["trades"], "oos_r": s_test["avg_r"]}
        if baseline is not None:
            base = results[baseline][years[baseline] == y]
            row["baseline_oos_r"] = summarize(base)["avg_r"]
        fold_rows.append(row)
    joined = pd.concat(oos, ignore_index=True) if oos else pd.DataFrame()
    return pd.DataFrame(fold_rows), joined


def add_context(trades: pd.DataFrame, features: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Join per-bar context (detectors.context.context_features) at each trade's signal bar and add
    columns that say whether the context agrees with the trade direction."""
    parts = []
    for sym, t in trades.groupby("symbol"):
        f = features[sym].iloc[t["signal_idx"].to_numpy()].reset_index(drop=True)
        parts.append(pd.concat([t.reset_index(drop=True), f.drop(columns=["killzone"], errors="ignore")], axis=1))
    out = pd.concat(parts, ignore_index=True)
    sign = out["direction"].map({"bull": 1, "bear": -1})

    def side(pos):  # long in discount / short in premium = 'aligned'
        aligned = ((sign == 1) & (pos < 0.5)) | ((sign == -1) & (pos > 0.5))
        return aligned.map({True: "aligned", False: "against"}).where(pos.notna(), "unknown")

    out["pd_dealing_range"] = side(out["dr_pos"])
    out["pd_ipda20"] = side(out["ipda20_pos"])
    out["pd_ipda60"] = side(out["ipda60_pos"])
    rel = out["daily_bias"] * sign
    out["daily_bias_rel"] = rel.map({1: "agrees", -1: "against", 0: "neutral"})
    out["draw_rel"] = (out["draw"] * sign).map({1: "agrees", -1: "against", 0: "none"})
    out["in_macro"] = out["macro"].ne("").map({True: "in macro", False: "outside"})
    out["weekday_name"] = out["weekday"].map(dict(enumerate(["Mon", "Tue", "Wed", "Thu", "Fri"])))
    return out
