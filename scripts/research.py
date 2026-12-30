"""Pooled comparison of settings across pairs, plus walk-forward selection. Training period only.

    python scripts/research.py
    python scripts/research.py --symbols XAUUSD EURUSD GBPUSD --test-years 2022 2023 2024

Uses the same 70% training share as backtest.py, so the holdout stays untouched.
Writes output/research_pooled.csv and output/research_walkforward_trades.csv.
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from ict_analyzer.backtest.metrics import summarize, verdict  # noqa: E402
from ict_analyzer.backtest.walkforward import (  # noqa: E402
    add_context, config_name, grid, pooled_table, run_config, walk_forward,
)
from ict_analyzer.confluence.setups import detect  # noqa: E402
from ict_analyzer.data import mt5_loader  # noqa: E402
from ict_analyzer.detectors.context import context_features  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from backtest import DEFAULT_SPREAD, FORMATS, TRAIN_SHARE  # noqa: E402

FORMATS = {**FORMATS, "in_sample_r": "{:+.2f}", "oos_r": "{:+.2f}", "baseline_oos_r": "{:+.2f}",
           "oos_trades": "{:.0f}", "pairs_up": "{:.0f}"}


def show(table: pd.DataFrame, cols=None) -> str:
    t = table if cols is None else table[[c for c in cols if c in table.columns]]
    fmt = {k: f.format for k, f in FORMATS.items()}
    fmt.update({c: "{:+.2f}".format for c in t.columns if c.endswith("_r") and c not in fmt})
    return t.to_string(formatters=fmt)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--symbols", nargs="+", default=["XAUUSD", "EURUSD", "GBPUSD"])
    p.add_argument("--tf", default="M5")
    p.add_argument("--start", default="2020-04-01")
    p.add_argument("--test-years", nargs="+", type=int, default=[2022, 2023, 2024])
    p.add_argument("--min-trades", type=int, default=50, help="in-sample trades a setting needs to be picked")
    p.add_argument("--context", action="store_true", help="also split trades by context features")
    args = p.parse_args()

    dets, spreads = {}, {}
    for sym in args.symbols:
        t0 = time.time()
        df = mt5_loader.load(sym, args.tf)
        df = df[df.index >= pd.Timestamp(args.start, tz="UTC")]
        df = df.iloc[:int(len(df) * TRAIN_SHARE)]
        dets[sym], spreads[sym] = detect(df), DEFAULT_SPREAD[sym]
        print(f"{sym}: {df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d}, detectors {time.time() - t0:.0f}s")

    configs = grid(bias=[None, "h4", "d1", "h4+d1"], target=["rr", "liquidity"], allow_bos=[False, True])
    results = {config_name(c): run_config(dets, spreads, c) for c in configs}
    baseline = config_name(configs[0])

    table = pooled_table(results).sort_values("avg_r", ascending=False)
    cols = ["trades", "win_rate", "avg_r", "ci_low", "ci_high", "max_dd_r", "pairs_up"] + \
           [f"{s}_r" for s in args.symbols]
    print(f"\nPooled over {', '.join(args.symbols)}, whole training period (best first):")
    print(show(table, cols))
    print(f"\nSettings tried: {len(table)}. With this many, the top one is flattered by luck.")

    folds, oos = walk_forward(results, args.test_years, min_trades=args.min_trades, baseline=baseline)
    print(f"\nWalk-forward (pick the best setting on earlier years, trade it in the test year):")
    print(show(folds.set_index("test_year")))
    if len(oos):
        s = summarize(oos)
        base_oos = results[baseline]
        yrs = pd.DatetimeIndex(base_oos["signal_time"]).tz_convert("America/New_York").year
        b = summarize(base_oos[yrs.isin(args.test_years)])
        print(f"\nOut-of-sample, test years joined: {s['trades']} trades, avg {s['avg_r']:+.2f}R "
              f"(range {s['ci_low']:+.2f} to {s['ci_high']:+.2f}), total {s['total_r']:+.1f}R, "
              f"max drawdown {s['max_dd_r']:.1f}R")
        print(f"Baseline in the same years:      {b['trades']} trades, avg {b['avg_r']:+.2f}R "
              f"(range {b['ci_low']:+.2f} to {b['ci_high']:+.2f})")
        print(verdict(s))

    if args.context:
        feats = {sym: context_features(det.df) for sym, det in dets.items()}
        name = config_name({"bias": None, "target": "rr", "allow_bos": True})
        ctx = add_context(results[name], feats)
        print(f"\nContext splits for '{name}' (pooled, whole training period):")
        for col in ("pd_dealing_range", "pd_ipda20", "pd_ipda60", "daily_bias_rel", "draw_rel",
                    "in_macro", "weekday_name"):
            g = pd.DataFrame({k: summarize(v) for k, v in ctx.groupby(col)}).T
            print(f"\n{col}:\n{show(g, ['trades', 'win_rate', 'avg_r', 'ci_low', 'ci_high'])}")
        print("\nMany splits were looked at: treat a single good-looking group with suspicion.")

    out = ROOT / "output"
    out.mkdir(exist_ok=True)
    table.to_csv(out / "research_pooled.csv")
    if len(oos):
        oos.to_csv(out / "research_walkforward_trades.csv", index=False)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
