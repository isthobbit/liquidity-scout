"""Backtest the sweep -> MSS -> FVG setup on downloaded data.

    python scripts/backtest.py --symbol XAUUSD --tf M5
    python scripts/backtest.py --symbol XAUUSD --compare     # what does each ingredient add?
    python scripts/backtest.py --symbol XAUUSD --holdout     # final check only, see below

By default only the first 70% of the history is used. Make every decision there. The last 30%
is the holdout: run it once, at the end. If you keep adjusting settings after looking at it,
it stops being a fair test.

Spreads are in price units and the defaults are guesses: pass your broker's with --spread.
Trades are saved to output/trades_<symbol>_<tf>_<period>.csv.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from ict_analyzer.backtest.metrics import summarize, summarize_by, verdict  # noqa: E402
from ict_analyzer.backtest.simulator import simulate  # noqa: E402
from ict_analyzer.confluence.setups import detect, sweep_mss_fvg  # noqa: E402
from ict_analyzer.data import mt5_loader  # noqa: E402

DEFAULT_SPREAD = {"XAUUSD": 0.30, "EURUSD": 0.00010, "GBPUSD": 0.00012}  # measured at JustMarkets, Dec 2026
TRAIN_SHARE = 0.7


def estimate_spread(symbol: str, df: pd.DataFrame | None = None, years: float = 3.0, quantile: float = 0.75) -> float:
    """Spread in price units: the measured default for the original pairs, otherwise the given quantile
    of the broker's recorded spread during killzones over the last `years` of M5 data."""
    if symbol.upper() in DEFAULT_SPREAD:
        return DEFAULT_SPREAD[symbol.upper()]
    from ict_analyzer.data.sessions import add_session_columns
    point = mt5_loader.symbol_info(symbol)["point"]
    d = mt5_loader.load(symbol, "M5") if df is None else df
    d = add_session_columns(d[d.index >= d.index[-1] - pd.Timedelta(days=int(365 * years))])
    kz = d[d["killzone"].isin(["london", "ny_am", "ny_pm"])]
    return float(kz["spread"].quantile(quantile) * point)

FORMATS = {"setups": "{:.0f}", "trades": "{:.0f}", "win_rate": "{:.0%}", "avg_r": "{:+.2f}",
           "ci_low": "{:+.2f}", "ci_high": "{:+.2f}", "total_r": "{:+.1f}",
           "profit_factor": "{:.2f}", "max_dd_r": "{:.1f}"}


def show(table: pd.DataFrame) -> str:
    return table.to_string(formatters={k: f.format for k, f in FORMATS.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--symbol", default="XAUUSD")
    p.add_argument("--tf", default="M5")
    p.add_argument("--rr", type=float, default=2.0, help="target as a multiple of risk")
    p.add_argument("--entry", choices=["edge", "ce"], default="edge", help="where in the FVG to enter")
    p.add_argument("--spread", type=float, help="in price units, e.g. 0.30 for gold, 0.0001 for EURUSD")
    p.add_argument("--slippage", type=float, help="in price units, on stops (default: 1/4 of the spread)")
    p.add_argument("--reclaim", type=int, default=1, help="bars allowed to close back after a sweep")
    p.add_argument("--swing-sweeps", action="store_true",
                   help="also count sweeps of ordinary swing points (many more setups)")
    p.add_argument("--bias", choices=["none", "h4", "d1", "h4+d1"], default="none",
                   help="only trade in the direction of higher-timeframe structure")
    p.add_argument("--target", choices=["rr", "liquidity"], default="rr",
                   help="fixed R multiple, or the nearest opposing liquidity at least --min-rr away")
    p.add_argument("--min-rr", type=float, default=1.5, help="with --target liquidity: closest allowed target")
    p.add_argument("--allow-bos", action="store_true", help="accept a BOS after the sweep, not only an MSS")
    p.add_argument("--compare", action="store_true", help="also run variants with one ingredient changed")
    p.add_argument("--start", default="2020-04-01",
                   help="ignore data before this date (broker history has holes before April 2020)")
    p.add_argument("--holdout", action="store_true", help="use the last 30%% instead of the first 70%%")
    args = p.parse_args()
    if args.compare and args.holdout:
        p.error("--compare is for choosing settings, so it is not allowed on the holdout")

    symbol, tf = args.symbol.upper(), args.tf.upper()
    spread = args.spread if args.spread is not None else DEFAULT_SPREAD.get(symbol)
    if spread is None:
        p.error(f"no default spread for {symbol}, pass --spread")
    slippage = args.slippage if args.slippage is not None else spread / 4

    df = mt5_loader.load(symbol, tf)
    df = df[df.index >= pd.Timestamp(args.start, tz="UTC")]
    split = int(len(df) * TRAIN_SHARE)
    if not args.holdout:
        df = df.iloc[:split]
    first_signal = split if args.holdout else 0
    period = "holdout" if args.holdout else "train"
    det = detect(df, reclaim_bars=args.reclaim, include_swing_sweeps=args.swing_sweeps)

    def run(detections=det, **changes):
        settings = {"rr": args.rr, "entry_at": args.entry, "bias": None if args.bias == "none" else args.bias,
                    "target": args.target, "min_rr": args.min_rr, "allow_bos": args.allow_bos}
        setups = sweep_mss_fvg(detections, **{**settings, **changes})
        setups = setups[setups.signal_idx >= first_signal].reset_index(drop=True)
        return simulate(df, setups, spread=spread, slippage=slippage)

    trades = run()
    stats = summarize(trades)
    print(f"{symbol} {tf}, {period}: {df.index[first_signal]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d}, "
          f"spread {spread:g}, slippage {slippage:g}")
    target = f"{args.rr:g}R" if args.target == "rr" else f"nearest liquidity >= {args.min_rr:g}R"
    print(f"sweep + {'MSS/BOS' if args.allow_bos else 'MSS'} + FVG in a killzone, bias {args.bias}, "
          f"entry at {args.entry}, target {target}\n")
    print(show(pd.DataFrame({"all": stats}).T))
    print(f"\n{verdict(stats)}")
    print("\nWhat happened to each setup:", trades.status.value_counts().to_dict())
    if stats["trades"]:
        for col in ("killzone", "direction") + (("target_name",) if args.target == "liquidity" else ()):
            print(f"\nBy {col}:\n{show(summarize_by(trades, col))}")

    if args.compare:
        other = "ce" if args.entry == "edge" else "edge"
        toggled = detect(df, reclaim_bars=args.reclaim, include_swing_sweeps=not args.swing_sweeps)
        variants = {
            "baseline": {},
            "key-level sweeps only" if args.swing_sweeps else "+ swing-point sweeps": {"detections": toggled},
            "no killzone filter": {"killzones": None},
            "no sweep required": {"require_sweep": False},
            "no displacement": {"require_displacement": False},
            f"entry at {other}": {"entry_at": other},
            "target 1R": {"rr": 1.0, "target": "rr"},
            "target 3R": {"rr": 3.0, "target": "rr"},
            "MSS or BOS after sweep": {"allow_bos": True},
            "bias none": {"bias": None},
            "bias h4": {"bias": "h4"},
            "bias d1": {"bias": "d1"},
            "bias h4+d1": {"bias": "h4+d1"},
            "liquidity target": {"target": "liquidity"},
            "bias h4+d1, liquidity target": {"bias": "h4+d1", "target": "liquidity"},
        }
        table = pd.DataFrame({name: summarize(run(**ch)) for name, ch in variants.items()}).T
        print(f"\nVariants (one change each):\n{show(table)}")
        print("The best of several variants looks better than it is. Prefer clear, large differences.")

    out = ROOT / "output" / f"trades_{symbol}_{tf}_{period}.csv"
    out.parent.mkdir(exist_ok=True)
    for col in ("fill", "exit"):
        trades[f"{col}_time"] = [df.index[int(i)] if i >= 0 else pd.NaT for i in trades[f"{col}_idx"]]
    trades.to_csv(out, index=False)
    print(f"\nTrades saved to {out}")


if __name__ == "__main__":
    main()
