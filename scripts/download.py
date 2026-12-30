"""Download history from your MT5 terminal into data/raw/.

    python scripts/download.py                       # default pairs + timeframes, 2 years
    python scripts/download.py --symbols XAUUSD --timeframes M5 H1 --years 1
    python scripts/download.py --check-time          # verify broker clock assumption

MT5 must be open and logged in. If history comes back short, raise
Tools > Options > Charts > "Max bars in chart" in MT5 and scroll the charts back.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ict_analyzer.data import mt5_loader  # noqa: E402

DEFAULT_SYMBOLS = ["XAUUSD", "EURUSD", "GBPUSD"]
DEFAULT_TFS = ["M1", "M5", "M15", "H1", "H4", "D1"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS)
    p.add_argument("--timeframes", nargs="+", default=DEFAULT_TFS)
    p.add_argument("--years", type=float, default=2.0)
    p.add_argument("--check-time", action="store_true")
    p.add_argument("--full", action="store_true", help="re-fetch the whole range, e.g. after raising Max bars")
    args = p.parse_args()

    mt5_loader.connect()
    try:
        if args.check_time:
            print(mt5_loader.check_server_time(args.symbols[0]))
            return
        for sym in args.symbols:
            try:
                mt5_loader.save_symbol_info(sym)
            except Exception as e:
                print(f"{sym:8} details FAILED: {e}")
            for tf in args.timeframes:
                try:
                    df = mt5_loader.update(sym, tf, years=args.years, full=args.full)
                    print(f"{sym:8} {tf:4} {len(df):>8} bars  {df.index[0]:%Y-%m-%d} -> {df.index[-1]:%Y-%m-%d %H:%M} UTC")
                except Exception as e:  # keep going with the other symbols
                    print(f"{sym:8} {tf:4} FAILED: {e}")
    finally:
        mt5_loader.shutdown()


if __name__ == "__main__":
    main()
