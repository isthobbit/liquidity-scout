"""Slower base: setups found on H1 / H4 candles, traded in the direction of the daily bias.

    python scripts/htf_study.py --tf H1
    python scripts/htf_study.py --tf H4 --symbols XAUUSD EURUSD GBPUSD

H1/H4 candles are built from the stored M15 data (aligned to the 17:00 NY forex day, like MT5).
Setups are found on the H1/H4 candles, but orders are filled and managed on the M15 candles inside
them, so a stop and an entry in the same big candle are resolved in the right order.

The grid: entry zone (FVG / order block / OTE) x sweep required or not x target (2R / liquidity)
x bias (daily / none). The "none" rows are the control that shows whether the daily bias helps.
Then: pooled table, walk-forward, and context splits (premium/discount, killzone, sweep) on the
daily-bias trades. Training period only (same cutoff date as the M15 70% split).
Writes output/htf_<tf>.csv and output/htf_<tf>_trades.csv.
"""
import argparse
import hashlib
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtest import TRAIN_SHARE, estimate_spread  # noqa: E402
from research import show  # noqa: E402

from ict_analyzer.backtest.metrics import summarize, summarize_by, verdict  # noqa: E402
from ict_analyzer.backtest.simulator import simulate  # noqa: E402
from ict_analyzer.backtest.walkforward import add_context, pooled_table, walk_forward  # noqa: E402
from ict_analyzer.confluence.engine import find_setups  # noqa: E402
from ict_analyzer.confluence.setups import detect  # noqa: E402
from ict_analyzer.data import mt5_loader  # noqa: E402
from ict_analyzer.data.sessions import resample  # noqa: E402

ALL16 = ["XAUUSD", "EURUSD", "GBPUSD", "EURGBP", "USDJPY", "AUDUSD", "NZDUSD", "USDCAD", "USDCHF",
         "EURJPY", "GBPJPY", "EURAUD", "AUDJPY", "EURCHF", "GBPAUD", "XAGUSD"]
RULES = {"H1": "1h", "H4": "4h"}
# per timeframe, in HTF bars: how long a limit order waits, how long a trade may run
TIMING = {"H1": dict(entry_window=24, max_hold_hours=120), "H4": dict(entry_window=12, max_hold_hours=480)}

ENTRIES = {"fvg": ("fvg",), "ob": ("ob",), "ote": ("ote",)}
BIASES = {"d1": "d1", "none": None}


def code_hash() -> str:
    h = hashlib.sha1()
    for p in sorted((ROOT / "src" / "ict_analyzer").rglob("*.py")):
        if "backtest" not in p.parts:
            h.update(p.read_bytes())
    return h.hexdigest()[:12]


def load(sym: str, tf: str, start: str, use_cache: bool):
    """M15 candles of the training period, and detections on the HTF candles built from them."""
    m15 = mt5_loader.load(sym, "M15")
    m15 = m15[m15.index >= pd.Timestamp(start, tz="UTC")]
    m15 = m15.iloc[:int(len(m15) * TRAIN_SHARE)]
    htf = resample(m15, RULES[tf])
    key = f"htf_{sym}_{tf}_{m15.index[0]:%Y%m%d}_{m15.index[-1]:%Y%m%d%H%M}_{code_hash()}.pkl"
    path = ROOT / "data" / "processed" / key
    if use_cache and path.exists():
        with open(path, "rb") as f:
            return m15, pickle.load(f), "cache"
    det = detect(htf, full=True)
    for old in path.parent.glob(f"htf_{sym}_{tf}_*.pkl"):
        old.unlink()
    with open(path, "wb") as f:
        pickle.dump(det, f)
    return m15, det, "built"


def run(m15: pd.DataFrame, det, setups: pd.DataFrame, tf: str, spread: float) -> pd.DataFrame:
    """Simulate HTF setups on M15: each signal acts from the last M15 bar of its HTF candle."""
    if setups.empty:
        return simulate(m15, setups, spread=spread)
    bar_end = det.df.index[setups["signal_idx"].to_numpy()] + pd.Timedelta(RULES[tf])
    m15_sig = np.searchsorted(m15.index, bar_end, side="left") - 1
    per = int(pd.Timedelta(RULES[tf]) / pd.Timedelta("15min"))
    t = simulate(m15, setups.assign(signal_idx=m15_sig), spread=spread, slippage=spread / 4,
                 entry_window=TIMING[tf]["entry_window"] * per,
                 max_hold=TIMING[tf]["max_hold_hours"] * 4)
    return t.assign(signal_idx=setups["signal_idx"].to_numpy())  # back to HTF bars, for context


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--symbols", nargs="+", default=ALL16)
    p.add_argument("--tf", default="H1", choices=list(RULES))
    p.add_argument("--start", default="2020-04-01")
    p.add_argument("--test-years", nargs="+", type=int, default=[2022, 2023, 2024])
    p.add_argument("--min-trades", type=int, default=60)
    p.add_argument("--no-cache", action="store_true")
    args = p.parse_args()

    data, spreads = {}, {}
    for sym in args.symbols:
        t0 = time.time()
        m15, det, how = load(sym, args.tf, args.start, not args.no_cache)
        data[sym] = (m15, det)
        spreads[sym] = estimate_spread(sym)
        atr_med = float(pd.Series(det.atr).median())
        print(f"{sym}: {m15.index[0]:%Y-%m-%d} to {m15.index[-1]:%Y-%m-%d}, spread {spreads[sym]:.5g} "
              f"({spreads[sym] / atr_med:.0%} of a typical {args.tf} candle), detections {how} "
              f"in {time.time() - t0:.0f}s")

    results = {}
    for ename, kinds in ENTRIES.items():
        for sweep in (False, True):
            for target in ("2R", "liq"):
                for bname, bias in BIASES.items():
                    cfg = dict(shift="mss_bos", require_sweep=sweep, entry_kinds=kinds, windows={}, bias=bias,
                               zone_window=0 if ename == "ote" else 3)
                    cfg.update(dict(target="rr", rr=2.0) if target == "2R" else dict(target="liquidity", min_rr=1.5))
                    if ename == "ote":
                        cfg["max_bars_to_shift"] = 48
                    frames = []
                    for sym, (m15, det) in data.items():
                        setups = find_setups(det, model=ename, **cfg)
                        frames.append(run(m15, det, setups, args.tf, spreads[sym]).assign(symbol=sym))
                    name = f"{ename} | {'sweep' if sweep else 'no sweep'} | {target} | bias {bname}"
                    results[name] = pd.concat(frames, ignore_index=True)

    table = pooled_table(results)
    cols = ["trades", "win_rate", "avg_r", "ci_low", "ci_high", "max_dd_r", "pairs_up"]
    print(f"\nPooled over {len(args.symbols)} symbols, {args.tf} setups (training period):")
    print(show(table.sort_values("avg_r", ascending=False), cols))

    all_t = pd.concat([t.assign(config=k) for k, t in results.items()], ignore_index=True)
    all_t["bias"] = all_t["config"].str.extract(r"bias (\w+)$")[0]
    print("\nDaily bias vs none (all configs joined; overlapping trades counted in each config):")
    print(show(summarize_by(all_t, "bias"), cols))

    folds, oos = walk_forward(results, args.test_years, min_trades=args.min_trades)
    print(f"\nWalk-forward (pick the best config on earlier years, trade the test year; {args.min_trades}+ trades):")
    print(show(folds.set_index("test_year"), ["picked", "in_sample_r", "oos_trades", "oos_r"]))
    if len(oos):
        s = summarize(oos)
        print(f"Joined test years: {s['trades']} trades, avg {s['avg_r']:+.2f}R "
              f"(range {s['ci_low']:+.2f} to {s['ci_high']:+.2f}), total {s['total_r']:+.1f}R. {verdict(s)}")

    # context splits on the daily-bias trades, no sweep required, 2R target (the plainest base)
    base = {k: t for k, t in results.items() if k.endswith("| 2R | bias d1") and "no sweep" in k}
    trades = pd.concat(list(base.values()), ignore_index=True)
    feats = {sym: det.ctx for sym, (_, det) in data.items()}
    ctx = add_context(trades, feats)
    ctx["killzone"] = ctx["killzone"].replace("", "none")
    print(f"\nContext splits, base = {', '.join(base)}:")
    splits = ["pd_ipda20", "pd_ipda60", "daily_bias_rel", "draw_rel"]
    if args.tf == "H1":
        splits += ["killzone"]
    for col in splits:
        print(f"\n  {col}:")
        print("  " + show(summarize_by(ctx, col), cols[:5]).replace("\n", "\n  "))

    out = ROOT / "output"
    table.to_csv(out / f"htf_{args.tf}.csv")
    all_t.to_csv(out / f"htf_{args.tf}_trades.csv", index=False)
    print(f"\n{len(results)} configs tried; the best in-sample ones are flattered by luck. Saved to {out}")


if __name__ == "__main__":
    main()
