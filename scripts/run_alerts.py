"""Charting and alert assistant: watch MT5 for ICT events and send them to Telegram with a chart.

    python scripts/run_alerts.py --dry-run                 live, but print alerts here instead of sending
    python scripts/run_alerts.py                           live, send to Telegram (needs .env, see below)
    python scripts/run_alerts.py --replay 2026-12-21       stored data, every alert since that date (NY), printed
    python scripts/run_alerts.py --test                    send a test message to Telegram
    python scripts/run_alerts.py --find-chat               print the chat id after you message your bot

Settings: config/alerts.toml (symbols, timeframes, which alerts, filters).
Telegram setup: see src/ict_analyzer/delivery/telegram.py (bot token + chat id in .env).

Only reads prices from MT5. It never places, changes or closes orders.
Each scan uses closed candles only. Sent alerts are remembered in data/alerts_state.json, so a restart
does not repeat them, and logged to output/alerts/alerts.csv for review.
"""
import argparse
import json
import re
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from ict_analyzer.charts import build_chart, save_png  # noqa: E402
from ict_analyzer.data import mt5_loader  # noqa: E402
from ict_analyzer.delivery.telegram import Telegram  # noqa: E402
from ict_analyzer.signals.scanner import Alert, AlertConfig, format_alert, ny, scan  # noqa: E402

STATE = ROOT / "data" / "alerts_state.json"
OUT = ROOT / "output" / "alerts"
TF_MIN = {"M1": 1, "M5": 5, "M15": 15, "M30": 30, "H1": 60, "H4": 240}


def plain(html: str) -> str:
    return re.sub(r"<[^>]+>", "", html).replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")


class State:
    def __init__(self, path: Path = STATE):
        self.path = path
        data = json.loads(path.read_text()) if path.exists() else {}
        self.last_bar = {k: pd.Timestamp(v) for k, v in data.get("last_bar", {}).items()}
        self.sent = data.get("sent", [])

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"last_bar": {k: v.isoformat() for k, v in self.last_bar.items()},
                                         "sent": self.sent[-2000:]}, indent=1))


def chart_for(alert: Alert, df: pd.DataFrame, cfg: AlertConfig) -> Path:
    upto = df[df.index <= alert.time]
    show = {"fvg", "ob", "breaker", "unicorn"} if alert.kind == "setup" else {"fvg"}
    fig = build_chart(upto.iloc[-(cfg.chart_bars + 500):], alert.symbol, alert.tf, bars=cfg.chart_bars,
                      layers={"kz", "structure", "levels", "sweeps", "eq"}, show=show, marks=alert.plan, pad_bars=cfg.chart_bars // 10,
                      title=f"{alert.symbol} {alert.tf} · {alert.headline} · {ny(alert.closed)}")
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", alert.key)[:120] + ".png"
    return save_png(fig, OUT / name)


def log_alert(alert: Alert, sent: bool):
    OUT.mkdir(parents=True, exist_ok=True)
    row = {"closed_ny": pd.Timestamp(alert.closed).tz_convert("America/New_York").strftime("%Y-%m-%d %H:%M"),
           "symbol": alert.symbol, "tf": alert.tf, "kind": alert.kind, "direction": alert.direction,
           "headline": alert.headline, "score": alert.score, "checks": len(alert.checks),
           "entry": (alert.plan or {}).get("entry"), "stop": (alert.plan or {}).get("stop"),
           "target": (alert.plan or {}).get("target"), "sent": sent, "key": alert.key}
    path = OUT / "alerts.csv"
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)


def deliver(alerts: list[Alert], df: pd.DataFrame, cfg: AlertConfig, tg: Telegram | None, state: State | None):
    for a in alerts:
        if state is not None and a.key in state.sent:
            continue
        text = format_alert(a)
        path = None
        if cfg.chart:
            try:
                path = chart_for(a, df, cfg)
            except Exception as e:  # a chart problem must not stop the alert
                print(f"  (chart failed: {e})")
        if tg is not None:
            if path:
                tg.send_photo(path, text)
            else:
                tg.send_text(text)
        print(plain(text) + (f"\n  chart: {path}" if path else "") + "\n")
        log_alert(a, sent=tg is not None)
        if state is not None:
            state.sent.append(a.key)
            state.save()


def replay(cfg: AlertConfig, since_ny: str, symbols, timeframes):
    since = pd.Timestamp(since_ny, tz="America/New_York").tz_convert("UTC")
    total = 0
    for sym in symbols:
        for tf in timeframes:
            df = mt5_loader.load(sym, tf)
            df = df[df.index >= since - pd.Timedelta(days=cfg.history_days)]
            alerts = scan(df, sym, tf, cfg, since=since - pd.Timedelta(seconds=1))
            print(f"===== {sym} {tf}: {len(alerts)} alerts since {since_ny}\n")
            deliver(alerts, df, cfg, tg=None, state=None)
            total += len(alerts)
    print(f"{total} alerts in total. Charts in {OUT}")


def live(cfg: AlertConfig, tg: Telegram | None, once: bool):
    state = State()
    mt5_loader.connect()
    print(f"Watching {', '.join(cfg.symbols)} on {', '.join(cfg.timeframes)} "
          f"({'Telegram' if tg else 'dry run, printing only'}). Ctrl+C to stop.")
    while True:
        for sym in cfg.symbols:
            for tf in cfg.timeframes:
                key = f"{sym}_{tf}"
                try:
                    last = mt5_loader.fetch_recent(sym, tf, 1).index[-1]
                    if key in state.last_bar and last <= state.last_bar[key]:
                        continue
                    bar = pd.Timedelta(minutes=TF_MIN[tf])
                    tick = mt5_loader.last_tick_time(sym)
                    if tick is not None and tick - (last + bar) > 2 * bar:
                        # prices are moving but the candles are old: MT5 is still syncing this chart
                        print(f"{key}: waiting for MT5 to sync candles (latest closed {ny(last + bar)})")
                        continue
                    bars = int(cfg.history_days * 1440 / TF_MIN[tf])
                    df = mt5_loader.fetch_recent(sym, tf, bars)
                    t0 = time.time()
                    alerts = scan(df, sym, tf, cfg, since=state.last_bar.get(key))
                    print(f"{pd.Timestamp.now(tz='America/New_York'):%H:%M:%S} {key}: candle closed {ny(last + pd.Timedelta(minutes=TF_MIN[tf]))}, "
                          f"{len(alerts)} alert(s), scan {time.time() - t0:.1f}s")
                    now = pd.Timestamp.now(tz="UTC")
                    for a in alerts:
                        late = (now - a.closed) / bar
                        if late > 3:
                            a.details.insert(0, f"⏱ Late: this candle closed {(now - a.closed).seconds // 60} min ago")
                    deliver(alerts, df, cfg, tg, state)
                    state.last_bar[key] = df.index[-1]
                    state.save()
                except Exception:
                    print(f"{key}: error\n{traceback.format_exc()}")
                    try:  # the terminal may have restarted
                        mt5_loader.shutdown()
                        mt5_loader.connect()
                    except Exception as e:
                        print(f"  reconnect failed: {e}")
        if once:
            break
        time.sleep(cfg.poll_seconds)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="settings file (default config/alerts.toml)")
    p.add_argument("--dry-run", action="store_true", help="print alerts instead of sending them")
    p.add_argument("--once", action="store_true", help="one pass over the watchlist, then exit")
    p.add_argument("--replay", metavar="DATE", help="offline: alerts from stored data since DATE (NY time)")
    p.add_argument("--symbols", nargs="+", help="override the watchlist")
    p.add_argument("--tf", nargs="+", help="override the timeframes")
    p.add_argument("--test", action="store_true", help="send a test message to Telegram")
    p.add_argument("--find-chat", action="store_true", help="list chats that messaged your bot")
    args = p.parse_args()

    cfg = AlertConfig.load(args.config)
    if args.symbols:
        cfg.symbols = [s.upper() for s in args.symbols]
    if args.tf:
        cfg.timeframes = [t.upper() for t in args.tf]

    if args.replay:
        replay(cfg, args.replay, cfg.symbols, cfg.timeframes)
        return
    if args.find_chat or args.test:
        tg = Telegram()
        if not tg.token:
            sys.exit("TELEGRAM_BOT_TOKEN is not set in .env (see src/ict_analyzer/delivery/telegram.py)")
        if args.find_chat:
            chats = tg.find_chats()
            print("\n".join(f"chat id {cid}  ({name})" for cid, name in chats) or
                  "No messages yet: send any message to your bot in Telegram, then run this again.")
            return
        if not tg.chat_id:
            sys.exit("TELEGRAM_CHAT_ID is not set in .env; run with --find-chat first")
        tg.send_text("✅ <b>ICT Analyzer</b> is connected. Alerts will arrive here.")
        print("Test message sent.")
        return

    tg = None
    if not args.dry_run:
        tg = Telegram()
        if not tg.configured:
            sys.exit("Telegram is not set up (.env needs TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID). "
                     "Use --dry-run to print alerts here instead.")
    try:
        live(cfg, tg, once=args.once)
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        mt5_loader.shutdown()


if __name__ == "__main__":
    main()
