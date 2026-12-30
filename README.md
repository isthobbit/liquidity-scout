# Liquidity Scout

Scans forex pairs and gold for ICT / Smart Money events (sweeps, structure shifts, setups), charts them,
and sends them to Telegram with a context checklist, as an assistant for your own decisions.
It also backtests every rule-based model: none showed an edge (docs/PLAN.md), so alerts are not trade signals.
It only reads prices from MT5 and never places orders.

- Plan: [docs/PLAN.md](docs/PLAN.md)
- Rule definitions: [docs/strategy-rules.md](docs/strategy-rules.md)
- Every ICT concept and model, and what's built: [docs/ict-catalog.md](docs/ict-catalog.md)

## Setup

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env   # then fill in MT5 + Telegram details
```

## Use

Activate the project's environment first in each new terminal (`.venv\Scripts\Activate.ps1`),
or run scripts with `.venv\Scripts\python.exe` instead of `python`.

```
python scripts/download.py                        # MT5 open and logged in
python scripts/plot_detectors.py --symbol XAUUSD  # check detectors by eye
python scripts/backtest.py --symbol XAUUSD --spread 0.30 --compare
pytest tests
```

### Alert assistant

Settings in [config/alerts.toml](config/alerts.toml): watchlist, timeframes, which alerts, filters.

```
python scripts/run_alerts.py --replay 2026-12-21   # try it on stored data: every alert since that date
python scripts/run_alerts.py --dry-run             # live from MT5, printed here, nothing sent
python scripts/run_alerts.py                       # live, sent to Telegram with a chart
```

Telegram, once: message @BotFather, send /newbot, and put the token in `.env` as `TELEGRAM_BOT_TOKEN`.
Send your bot any message, run `python scripts/run_alerts.py --find-chat`, and put the number in `.env`
as `TELEGRAM_CHAT_ID`. `--test` sends a test message. Keep the terminal (and MT5) open while it runs.

Own window: double-click `scripts/start_alerts.cmd`. It starts MT5 if needed, waits a minute, runs the alerts
in a window titled "ICT alerts" (independent of VS Code), and restarts them if they stop. Close the window to stop.

Alerts: **setup** (a model fired, with limit / stop / target), **sweep** (key level swept and closed back),
**shift** (MSS with displacement after a sweep). Each has a 5-point context checklist (H4 / D1 bias,
killzone, 20-day premium / discount, draw on liquidity); `min_checks` filters on it. Every alert is logged to
`output/alerts/alerts.csv`, with charts in `output/alerts/`.

Not financial advice. Use on a demo account until forward-tested.
