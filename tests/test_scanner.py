"""Alert assistant: no lookahead in the scanner, message format, Telegram delivery, settings, de-duplication."""
import sys
from pathlib import Path

import httpx
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ict_analyzer.data import mt5_loader  # noqa: E402
from ict_analyzer.delivery.telegram import Telegram  # noqa: E402
from ict_analyzer.signals.scanner import Alert, AlertConfig, format_alert, scan  # noqa: E402


def real(symbol="EURUSD", tf="M15", days=40):
    try:
        df = mt5_loader.load(symbol, tf)
    except FileNotFoundError:
        pytest.skip("no stored data; run scripts/download.py")
    df = df.iloc[:-1]  # the stored last candle may have been still forming
    return df[df.index >= df.index[-1] - pd.Timedelta(days=days)]


@pytest.mark.parametrize("symbol", ["EURUSD", "XAUUSD"])
def test_scan_once_equals_scan_bar_by_bar(symbol):
    """An alert found by one scan over a long window must also be found, identical, when the data
    stops at that alert's candle. Otherwise the scanner used candles from after the event."""
    df = real(symbol)
    cfg = AlertConfig(chart=False)
    since = df.index[-1] - pd.Timedelta(days=7)
    alerts = scan(df, symbol, "M15", cfg, since=since)
    assert alerts, "expected some alerts in a week of M15 data"
    for t in sorted({a.time for a in alerts}):
        cut = df[df.index <= t]
        live = {a.key: a for a in scan(cut, symbol, "M15", cfg, since=cut.index[-2])}
        once = {a.key: a for a in alerts if a.time == t}
        assert set(live) == set(once), f"alerts at {t} differ: {set(live) ^ set(once)}"
        for k, a in once.items():
            assert live[k].plan == a.plan
            assert live[k].checks == a.checks


def test_first_scan_reports_only_the_last_candle():
    df = real()
    alerts = scan(df, "EURUSD", "M15", AlertConfig(chart=False), since=None)
    assert all(a.time == df.index[-1] for a in alerts)


def test_min_checks_and_killzone_filters():
    df = real()
    since = df.index[-1] - pd.Timedelta(days=7)
    every = scan(df, "EURUSD", "M15", AlertConfig(chart=False), since=since)
    strict = scan(df, "EURUSD", "M15", AlertConfig(chart=False, min_checks=4), since=since)
    assert {a.key for a in strict} <= {a.key for a in every}
    assert all(a.score >= 4 for a in strict)
    london = scan(df, "EURUSD", "M15", AlertConfig(chart=False, killzones=["london"]), since=since)
    assert all("in London" in [c for c, _ in a.checks] for a in london)


def make_alert(**kw):
    base = dict(key="k1", kind="setup", symbol="EURUSD", tf="M5", time=pd.Timestamp("2026-12-21 12:00", tz="UTC"),
                direction="bull", headline="Unicorn LONG <test>", details=["Limit 1.1 & more"],
                checks=[("H4 bias bullish", True), ("D1 bias bearish", False)])
    base.update(kw)
    return Alert(**base)


def test_format_alert():
    text = format_alert(make_alert())
    assert "Unicorn LONG &lt;test&gt;" in text and "1.1 &amp; more" in text  # HTML-escaped
    assert "Context 1/2" in text
    assert "07:05 NY" in text  # 12:00 UTC open + 5 minutes = 07:05 New York close
    assert "No order was placed" in text


def fake_telegram(handler):
    return Telegram(token="SECRET123", chat_id="42", client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_telegram_long_caption_is_split(tmp_path):
    calls = []

    def handler(request):
        calls.append(request.url.path.rsplit("/", 1)[-1])
        return httpx.Response(200, json={"ok": True, "result": {}})

    png = tmp_path / "c.png"
    png.write_bytes(b"\x89PNG")
    fake_telegram(handler).send_photo(png, "headline\n" + "x" * 2000)
    assert calls == ["sendPhoto", "sendMessage"]


def test_telegram_error_hides_token():
    tg = fake_telegram(lambda r: httpx.Response(401, json={"ok": False, "description": "Unauthorized"}))
    with pytest.raises(RuntimeError) as e:
        tg.send_text("hi")
    assert "Unauthorized" in str(e.value) and "SECRET123" not in str(e.value)


def test_config_file_loads_and_rejects_typos(tmp_path):
    cfg = AlertConfig.load(ROOT / "config" / "alerts.toml")
    assert cfg.symbols and cfg.timeframes
    bad = tmp_path / "a.toml"
    bad.write_text('[alerts]\nmodels = ["unicorn"]\nmin_chekcs = 2\n')
    with pytest.raises(ValueError, match="min_chekcs"):
        AlertConfig.load(bad)
    bad.write_text('[alerts]\nmodels = ["unicron"]\n')
    with pytest.raises(ValueError, match="unicron"):
        AlertConfig.load(bad)


def test_deliver_sends_each_alert_once(tmp_path, monkeypatch):
    import run_alerts
    monkeypatch.setattr(run_alerts, "OUT", tmp_path)
    sent = []
    tg = fake_telegram(lambda r: (sent.append(1), httpx.Response(200, json={"ok": True, "result": {}}))[1])
    state = run_alerts.State(tmp_path / "state.json")
    cfg = AlertConfig(chart=False)
    a = make_alert()
    run_alerts.deliver([a], None, cfg, tg, state)
    run_alerts.deliver([a], None, cfg, tg, run_alerts.State(tmp_path / "state.json"))  # e.g. after a restart
    assert len(sent) == 1
    assert len(pd.read_csv(tmp_path / "alerts.csv")) == 1
