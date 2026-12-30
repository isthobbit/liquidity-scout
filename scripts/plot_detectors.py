"""Draw detector output on a candlestick chart so you can check it by eye.

    python scripts/plot_detectors.py --symbol XAUUSD --bars 300
    python scripts/plot_detectors.py --symbol EURUSD --end "2026-12-18 12:00" --show ob,breaker,ote

Writes output/<symbol>_<tf>.html and opens it in your browser.

Every layer is in the legend: click an entry to hide or show it, double-click to show only that one.
--layers and --show only choose what is visible when the chart opens.

  layers (--layers): kz (killzones), structure (BOS / MSS), levels (PDH/PDL, PWH/PWL, month, Asia,
                     London, midnight open), eq (equal highs/lows), sweeps, swings, fvg,
                     dr (H1 dealing range + equilibrium), ipda (20/60-day range), proj (CBDR / flout / Asia
                     standard deviations), opens (08:30 / 09:30 NY), macros
  PD arrays (--show): ob, breaker, mitigation, ifvg, bpr, vi, rejection, ote, unicorn, ndog, nwog

Zones are drawn from their source candle until price first comes back to them (--until touch),
or until a close through them (--until invalid), at most --max-box bars. Only zones that formed
inside the visible window are drawn.
"""
import argparse
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from ict_analyzer.charts import LAYERS, ZONES, build_chart  # noqa: E402
from ict_analyzer.data import mt5_loader  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--symbol", default="XAUUSD")
    p.add_argument("--tf", default="M5")
    p.add_argument("--bars", type=int, default=300)
    p.add_argument("--end", help="last bar to show, NY time, e.g. '2026-11-20 12:00'")
    p.add_argument("--swing", type=int, default=3, help="bars each side for swing points")
    p.add_argument("--min-fvg-atr", type=float, default=0.3)
    p.add_argument("--eq-tol", type=float, default=0.1, help="equal highs/lows tolerance, in ATRs")
    p.add_argument("--reclaim", type=int, default=1, help="bars allowed to close back after a sweep")
    p.add_argument("--swing-sweeps", action="store_true", help="also mark sweeps of ordinary swing points")
    p.add_argument("--layers", default="kz,structure,levels,sweeps",
                   help=f"visible at start, from: {','.join(LAYERS)}")
    p.add_argument("--show", default="ob,breaker", help="PD arrays visible at start, or 'none'")
    p.add_argument("--until", choices=["touch", "invalid"], default="touch", help="where zone boxes end")
    p.add_argument("--max-box", type=int, default=120, help="longest zone box, in bars")
    p.add_argument("--no-open", action="store_true", help="write the file without opening a browser")
    args = p.parse_args()

    layers = {k.strip() for k in args.layers.split(",") if k.strip()}
    show = set() if args.show == "none" else {k.strip() for k in args.show.split(",") if k.strip()}
    bad = (layers - set(LAYERS)) | (show - set(ZONES))
    if bad:
        p.error(f"unknown names: {sorted(bad)}")

    full = mt5_loader.load(args.symbol, args.tf)
    if args.end:
        end = pd.Timestamp(args.end, tz="America/New_York").tz_convert("UTC")
        full = full[full.index <= end]
    df = full.iloc[-(args.bars + 500):]  # extra history so structure and levels have context
    fig = build_chart(df, args.symbol, args.tf, bars=args.bars, layers=layers, show=show, until=args.until,
                      max_box=args.max_box, swing_n=args.swing, min_fvg_atr=args.min_fvg_atr, eq_tol=args.eq_tol,
                      reclaim=args.reclaim, swing_sweeps=args.swing_sweeps)

    out = ROOT / "output" / f"{args.symbol}_{args.tf}.html"
    out.parent.mkdir(exist_ok=True)
    fig.write_html(out, config={"scrollZoom": True})
    print(f"Wrote {out}")
    if not args.no_open:
        webbrowser.open(out.as_uri())


if __name__ == "__main__":
    main()
