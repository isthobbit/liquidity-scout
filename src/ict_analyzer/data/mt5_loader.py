"""Download candles from a running MetaTrader 5 terminal and store them as parquet.

Times: MT5 returns bar times in *broker server time*. Most forex brokers run their
server clock at New York + 7h (so the daily candle opens at 17:00 New York). That is the
default assumption here. Override with MT5_SERVER_TZ in .env if your broker differs:
    MT5_SERVER_TZ=ny+7     (default, DST follows New York)
    MT5_SERVER_TZ=utc+2    (fixed offset, no DST)
Run `python scripts/download.py --check-time` to compare against your broker's clock.

All DataFrames returned by this module are indexed by tz-aware UTC timestamps.
"""
from __future__ import annotations

import os
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

try:
    import MetaTrader5 as mt5
except ImportError:  # allows the rest of the package to work without MT5 installed
    mt5 = None

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
NY = "America/New_York"

# Days of history fetched per request, so we stay under the terminal's per-call limits.
CHUNK_DAYS = {"M1": 20, "M5": 90, "M15": 180, "M30": 365, "H1": 365, "H4": 3650, "D1": 3650}


def _require_mt5():
    if mt5 is None:
        raise ImportError("MetaTrader5 package not installed: pip install MetaTrader5")


def _tf(name: str) -> int:
    _require_mt5()
    try:
        return getattr(mt5, f"TIMEFRAME_{name.upper()}")
    except AttributeError as e:
        raise ValueError(f"Unknown timeframe {name!r}") from e


def connect() -> None:
    """Connect to the MT5 terminal. Uses the logged-in account unless MT5_LOGIN is set."""
    _require_mt5()
    try:
        from dotenv import load_dotenv
        load_dotenv(PROJECT_ROOT / ".env")
    except ImportError:
        pass
    kwargs = {}
    if os.getenv("MT5_LOGIN"):
        kwargs = dict(
            login=int(os.environ["MT5_LOGIN"]),
            password=os.getenv("MT5_PASSWORD", ""),
            server=os.getenv("MT5_SERVER", ""),
        )
    if not mt5.initialize(**kwargs):
        raise RuntimeError(
            f"MT5 initialize failed: {mt5.last_error()}. Is the terminal installed, open and logged in?"
        )


def shutdown() -> None:
    if mt5 is not None:
        mt5.shutdown()


def resolve_symbol(name: str) -> str:
    """Map a plain name like 'XAUUSD' to the broker's symbol (e.g. 'XAUUSD.m', 'XAUUSDm')."""
    _require_mt5()
    if mt5.symbol_info(name) is not None:
        broker_name = name
    else:
        matches = [s.name for s in (mt5.symbols_get(f"*{name}*") or [])]
        if not matches:
            raise ValueError(f"Symbol {name!r} not found at this broker")
        broker_name = min(matches, key=len)
    if not mt5.symbol_select(broker_name, True):
        raise RuntimeError(f"Could not enable {broker_name} in Market Watch")
    return broker_name


# ---------- time conversion ----------

def _server_tz_mode() -> str:
    return os.getenv("MT5_SERVER_TZ", "ny+7").strip().lower()


def server_to_utc(server_epoch: pd.Series) -> pd.DatetimeIndex:
    """Convert MT5 'time' values (server clock, seconds) to a UTC DatetimeIndex."""
    naive = pd.to_datetime(server_epoch, unit="s")
    mode = _server_tz_mode()
    m = re.fullmatch(r"(ny|utc)([+-]\d+(?:\.\d+)?)", mode)
    if not m:
        raise ValueError(f"MT5_SERVER_TZ={mode!r} not understood; use e.g. 'ny+7' or 'utc+2'")
    base, hours = m.group(1), float(m.group(2))
    shifted = naive - pd.Timedelta(hours=hours)
    if base == "utc":
        return pd.DatetimeIndex(shifted).tz_localize("UTC")
    return (
        pd.DatetimeIndex(shifted)
        .tz_localize(NY, ambiguous=True, nonexistent="shift_forward")
        .tz_convert("UTC")
    )


def check_server_time(symbol: str = "EURUSD") -> str:
    """Compare the latest tick's server time with real UTC (only meaningful while the market is open)."""
    sym = resolve_symbol(symbol)
    tick = mt5.symbol_info_tick(sym)
    if tick is None:
        return "No tick available."
    detected = (tick.time - time.time()) / 3600
    assumed = server_to_utc(pd.Series([tick.time]))[0]
    now = datetime.now(timezone.utc)
    return (
        f"Server clock is ~UTC{detected:+.1f}h (based on last tick).\n"
        f"Using MT5_SERVER_TZ={_server_tz_mode()}: last tick -> {assumed:%Y-%m-%d %H:%M} UTC, "
        f"real now = {now:%Y-%m-%d %H:%M} UTC.\n"
        "If these differ by whole hours while the market is open, set MT5_SERVER_TZ in .env."
    )


# ---------- downloading ----------

def fetch(symbol: str, timeframe: str, start: datetime, end: datetime) -> pd.DataFrame:
    """Fetch candles between start and end (UTC datetimes). Returns OHLC indexed by UTC time."""
    broker_sym = resolve_symbol(symbol)
    tf = _tf(timeframe)
    chunk = timedelta(days=CHUNK_DAYS.get(timeframe.upper(), 365))
    # pad by a day each side so the server-time offset can't cut bars off the edges
    cur, stop = start - timedelta(days=1), end + timedelta(days=1)
    frames = []
    while cur < stop:
        nxt = min(cur + chunk, stop)
        rates = mt5.copy_rates_range(broker_sym, tf, cur, nxt)
        if rates is not None and len(rates):
            frames.append(pd.DataFrame(rates))
        cur = nxt
    if not frames:
        raise RuntimeError(
            f"No data for {broker_sym} {timeframe}: {mt5.last_error()}. "
            "Scroll the chart back in MT5 or raise Tools > Options > Charts > Max bars."
        )
    raw = pd.concat(frames).drop_duplicates("time").sort_values("time")
    df = raw[["open", "high", "low", "close", "tick_volume", "spread"]].copy()
    df.index = server_to_utc(raw["time"])
    df.index.name = "time"
    start_utc = pd.Timestamp(start).tz_localize("UTC") if pd.Timestamp(start).tzinfo is None else pd.Timestamp(start)
    end_utc = pd.Timestamp(end).tz_localize("UTC") if pd.Timestamp(end).tzinfo is None else pd.Timestamp(end)
    return df[(df.index >= start_utc) & (df.index <= end_utc)]


def fetch_recent(symbol: str, timeframe: str, bars: int) -> pd.DataFrame:
    """The last `bars` CLOSED candles (position 0, the candle still forming, is left out). For live scanning."""
    rates = mt5.copy_rates_from_pos(resolve_symbol(symbol), _tf(timeframe), 1, bars)
    if rates is None or not len(rates):
        raise RuntimeError(f"No recent data for {symbol} {timeframe}: {mt5.last_error()}")
    raw = pd.DataFrame(rates)
    df = raw[["open", "high", "low", "close", "tick_volume", "spread"]].copy()
    df.index = server_to_utc(raw["time"])
    df.index.name = "time"
    return df


def last_tick_time(symbol: str) -> pd.Timestamp | None:
    """Time (UTC) of the latest price tick, or None if there is none."""
    tick = mt5.symbol_info_tick(resolve_symbol(symbol))
    if tick is None or not tick.time:
        return None
    return server_to_utc(pd.Series([tick.time]))[0]


def parquet_path(symbol: str, timeframe: str) -> Path:
    return RAW_DIR / f"{symbol.upper()}_{timeframe.upper()}.parquet"


def update(symbol: str, timeframe: str, years: float = 2.0, full: bool = False) -> pd.DataFrame:
    """Download (or top up) stored history for one symbol/timeframe and save it.

    full: fetch the whole `years` range again (to extend history backwards), merged with what is stored.
    """
    path = parquet_path(symbol, timeframe)
    end = datetime.now(timezone.utc)
    old = pd.read_parquet(path) if path.exists() else None
    if old is not None and not full:
        start = old.index[-1].to_pydatetime() - timedelta(days=1)
    else:
        start = end - timedelta(days=365 * years)
    new = fetch(symbol, timeframe, start, end)
    df = new if old is None else pd.concat([old, new])
    df = df[~df.index.duplicated(keep="last")].sort_index()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return df


def load(symbol: str, timeframe: str) -> pd.DataFrame:
    """Load stored candles (run scripts/download.py first)."""
    path = parquet_path(symbol, timeframe)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run scripts/download.py first")
    return pd.read_parquet(path)


# ---------- symbol details

INFO_PATH = RAW_DIR / "symbols.json"


def save_symbol_info(symbol: str) -> dict:
    """Store the broker's price precision for a symbol (needed to turn the 'spread' column, in points,
    into prices). Kept in data/raw/symbols.json."""
    import json
    info = mt5.symbol_info(resolve_symbol(symbol))
    data = json.loads(INFO_PATH.read_text()) if INFO_PATH.exists() else {}
    data[symbol.upper()] = {"broker_name": info.name, "digits": info.digits, "point": info.point,
                            "contract_size": info.trade_contract_size}
    INFO_PATH.parent.mkdir(parents=True, exist_ok=True)
    INFO_PATH.write_text(json.dumps(data, indent=1, sort_keys=True))
    return data[symbol.upper()]


def symbol_info(symbol: str) -> dict:
    import json
    data = json.loads(INFO_PATH.read_text()) if INFO_PATH.exists() else {}
    if symbol.upper() not in data:
        raise KeyError(f"no stored details for {symbol}; run scripts/download.py --symbols {symbol}")
    return data[symbol.upper()]
