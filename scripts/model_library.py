"""Run every ICT model in the library on several pairs and judge them the same way. Training period only.

    python scripts/model_library.py
    python scripts/model_library.py --models silver_bullet turtle_soup --test-years 2022 2023 2024

For each model x variant: pooled results over the pairs. Then two walk-forward tests:
  per model    each test year, pick that model's best variant on earlier years, trade it that year
  library      each test year, pick the best model + variant on earlier years, trade it that year
Uses the same 70% training share as backtest.py, so the holdout stays untouched.
Detections are cached in data/processed/ (rebuilt automatically when the detector code changes).
Writes output/model_library.csv and output/model_library_trades.csv.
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

import pandas as pd  # noqa: E402

from backtest import TRAIN_SHARE, estimate_spread  # noqa: E402
from research import show  # noqa: E402

from ict_analyzer.backtest.metrics import summarize, verdict  # noqa: E402
from ict_analyzer.backtest.simulator import simulate  # noqa: E402
from ict_analyzer.backtest.walkforward import pooled_table, walk_forward  # noqa: E402
from ict_analyzer.confluence.engine import find_setups  # noqa: E402
from ict_analyzer.confluence.models import MODELS, variants  # noqa: E402
from ict_analyzer.confluence.setups import detect  # noqa: E402
from ict_analyzer.data import mt5_loader  # noqa: E402


def code_hash() -> str:
    """Fingerprint of the code that builds detections (detectors, data, confluence/setups.py)."""
    src = ROOT / "src" / "ict_analyzer"
    files = sorted([*(src / "detectors").rglob("*.py"), *(src / "data").rglob("*.py"), src / "confluence" / "setups.py"])
    h = hashlib.sha1()
    for p in files:
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def load_detections(sym: str, tf: str, start: str, use_cache: bool):
    df = mt5_loader.load(sym, tf)
    df = df[df.index >= pd.Timestamp(start, tz="UTC")]
    df = df.iloc[:int(len(df) * TRAIN_SHARE)]
    key = f"det_{sym}_{tf}_{df.index[0]:%Y%m%d}_{df.index[-1]:%Y%m%d%H%M}_{code_hash()}.pkl"
    path = ROOT / "data" / "processed" / key
    if use_cache and path.exists():
        with open(path, "rb") as f:
            return pickle.load(f), "cache"
    det = detect(df, full=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    for old in path.parent.glob(f"det_{sym}_{tf}_*.pkl"):
        old.unlink()
    with open(path, "wb") as f:
        pickle.dump(det, f)
    return det, "built"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--symbols", nargs="+", default=["XAUUSD", "EURUSD", "GBPUSD"])
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--tf", default="M5")
    p.add_argument("--start", default="2020-04-01")
    p.add_argument("--test-years", nargs="+", type=int, default=[2022, 2023, 2024])
    p.add_argument("--min-trades", type=int, default=40, help="in-sample trades a variant needs to be picked")
    p.add_argument("--no-cache", action="store_true")
    args = p.parse_args()

    dets, spreads = {}, {}
    for sym in args.symbols:
        t0 = time.time()
        dets[sym], how = load_detections(sym, args.tf, args.start, not args.no_cache)
        d = dets[sym].df
        spreads[sym] = estimate_spread(sym)
        atr_med = float(pd.Series(dets[sym].atr).median())
        print(f"{sym}: {d.index[0]:%Y-%m-%d} to {d.index[-1]:%Y-%m-%d}, spread {spreads[sym]:.5g} "
              f"({spreads[sym] / atr_med:.0%} of a typical {args.tf} candle), detections {how} in {time.time() - t0:.0f}s")

    results, by_model = {}, {}
    for model in args.models:
        by_model[model] = {}
        for vname, cfg in variants(model).items():
            frames = []
            for sym, det in dets.items():
                setups = find_setups(det, model=model, **cfg)
                sp = spreads[sym]
                t = simulate(det.df, setups, spread=sp, slippage=sp / 4)
                t.insert(0, "symbol", sym)
                frames.append(t)
            name = f"{model} | {vname}"
            results[name] = by_model[model][vname] = pd.concat(frames, ignore_index=True)

    table = pooled_table(results)
    table.insert(0, "model", [n.split(" | ")[0] for n in table.index])
    cols = ["trades", "win_rate", "avg_r", "ci_low", "ci_high", "max_dd_r", "pairs_up"]
    print(f"\nEvery model x variant, pooled over {len(args.symbols)} symbols (training period):")
    for model in args.models:
        print(f"\n{model}:")
        print(show(table[table.model == model], cols))
        per = pd.DataFrame({v: t.groupby("symbol")["r"].mean() for v, t in by_model[model].items()})
        per["trades"] = list(by_model[model].values())[0].groupby("symbol")["r"].count()
        print(f"  avg R by symbol ({model}, columns = variants; trades = first variant):")
        print("  " + per.round(2).to_string().replace("\n", "\n  "))

    print(f"\nWalk-forward per model (test years {args.test_years}; a variant needs {args.min_trades}+ "
          f"earlier trades to be picked):")
    rows = {}
    for model in args.models:
        folds, oos = walk_forward(by_model[model], args.test_years, min_trades=args.min_trades)
        s = summarize(oos) if len(oos) else summarize(pd.DataFrame({"r": []}))
        rows[model] = {**s, "picks": ", ".join(f"{r.test_year}: {r.picked}" for r in folds.itertuples())}
    wf = pd.DataFrame(rows).T.sort_values("avg_r", ascending=False)
    print(show(wf, ["trades", "win_rate", "avg_r", "ci_low", "ci_high", "total_r", "max_dd_r", "picks"]))

    folds, oos = walk_forward(results, args.test_years, min_trades=args.min_trades)
    print("\nWalk-forward over the whole library (best model + variant on earlier years):")
    print(show(folds.set_index("test_year"), ["picked", "in_sample_r", "oos_trades", "oos_r"]))
    if len(oos):
        s = summarize(oos)
        print(f"Joined test years: {s['trades']} trades, avg {s['avg_r']:+.2f}R "
              f"(range {s['ci_low']:+.2f} to {s['ci_high']:+.2f}), total {s['total_r']:+.1f}R. {verdict(s)}")
    print(f"\n{len(results)} model x variant combinations were tried; the best in-sample ones are flattered by luck.")

    out = ROOT / "output"
    out.mkdir(exist_ok=True)
    table.to_csv(out / "model_library.csv")
    pd.concat([t.assign(config=k) for k, t in results.items()], ignore_index=True).to_csv(
        out / "model_library_trades.csv", index=False)
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
