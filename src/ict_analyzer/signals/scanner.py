"""Live scanner: find new ICT events on the latest closed candles and describe them as alerts.

The alerts are information for a trader who makes the decision. They are NOT trade signals: every
rule-based version of these setups was backtested without a proven edge (docs/PLAN.md). Each alert
says so, and nothing in this package places orders.

Alert kinds:
  setup   a model from confluence.models fired (sweep -> shift -> entry zone): limit, stop, target
  sweep   a key level (PDH/PDL, PWH/PWL, Asia/London high/low, equal highs/lows...) was swept and closed back
  shift   a market structure shift with displacement, shortly after a sweep the same way

Every alert carries a checklist of context (H4 / D1 bias, killzone, IPDA premium/discount, draw on
liquidity), and `min_checks` in the config drops alerts with too little agreeing context.

All detectors only use candles up to each event's own bar, so scanning a long window once
gives the same alerts as scanning bar by bar (tests/test_scanner.py checks this).
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..confluence.engine import find_setups
from ..confluence.models import MODELS, variants
from ..confluence.setups import Detections, detect

NY = "America/New_York"
ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "config" / "alerts.toml"

MODEL_NAMES = {"2022_model": "2022 model", "silver_bullet": "Silver Bullet", "turtle_soup": "Turtle Soup",
               "unicorn": "Unicorn", "breaker": "Breaker", "ote": "OTE", "ifvg": "IFVG",
               "judas_po3": "Judas / PO3", "asia_sweep": "Asia range sweep", "london_close": "London close",
               "sbr_rbs": "SBR / RBS", "sbr_rbs_swing": "SBR / RBS (incl. swings)",
               "sbr_rbs_ob": "SBR / RBS + OB", "sbr_rbs_engulf": "SBR / RBS + engulfing",
               "sbr_rbs_ob_engulf": "SBR / RBS + OB + engulfing", "h4_sbr_rbs": "H4 SBR / RBS",
               "h4_sbr_rbs_ob": "H4 SBR / RBS + OB", "h4_sbr_rbs_engulf": "H4 SBR / RBS + engulfing",
               "h4_sbr_rbs_ob_engulf": "H4 SBR / RBS + OB + engulfing"}
# training-period backtests (docs/PLAN.md, section 8); shown on every setup alert
BACKTEST_NOTES = {
    "breaker": "-0.10R/trade over 1225 trades, 16 pairs M5",
    "unicorn": "-0.12R/trade over 721 trades, 16 pairs M5",
    "silver_bullet": "-0.17R/trade, 3 pairs M5",
    "turtle_soup": "-0.20 to -0.35R/trade, 3 pairs M5",
    "ote": "-0.13R/trade, 3 pairs M5",
    "ifvg": "-0.16R/trade, 3 pairs M5",
    "judas_po3": "-0.14R/trade, 3 pairs M5",
    "2022_model": "about 0R/trade before costs, 3 pairs M5",
    "sbr_rbs": "-0.43R/trade over 10630 trades, 16 pairs M15",
    "sbr_rbs_swing": "-0.46R/trade, 16 pairs M15",
    "sbr_rbs_ob": "-0.26R/trade, 16 pairs M15",
    "sbr_rbs_engulf": "-0.18R/trade, 16 pairs M15",
    "sbr_rbs_ob_engulf": "-0.18R/trade, 16 pairs M15",
    "h4_sbr_rbs": "-0.14R/trade over 6771 trades, 16 pairs M15 (gold alone +0.08R over 409, within luck)",
    "h4_sbr_rbs_ob": "-0.16R/trade, 16 pairs M15",
    "h4_sbr_rbs_engulf": "-0.13R/trade, 16 pairs M15 (gold alone +0.10R over 223, within luck)",
    "h4_sbr_rbs_ob_engulf": "-0.11R/trade over 894 trades, 16 pairs M15",
}
LEVEL_LABELS = {"pdh": "PDH", "pdl": "PDL", "pwh": "PWH", "pwl": "PWL", "pmh": "prev month high",
                "pml": "prev month low", "pqh": "prev quarter high", "pql": "prev quarter low",
                "asia_high": "Asia high", "asia_low": "Asia low", "london_high": "London high",
                "london_low": "London low", "eqh": "equal highs", "eql": "equal lows",
                "swing_high": "swing high", "swing_low": "swing low"}
TF_MINUTES = {"M1": 1, "M5": 5, "M15": 15, "M30": 30, "H1": 60, "H4": 240, "D1": 1440}
ZONE_LABELS = {"ob": "order block", "breaker": "breaker", "fvg": "FVG"}
FLIP_LABELS = {"SBR": "SBR level", "RBS": "RBS level", "OB": "order block", "ENG": "engulfing"}
KZ_LABELS = {"asia": "Asia", "london": "London", "ny_am": "NY AM", "ny_pm": "NY PM",
             "london_close": "London close", "": "outside killzones"}


@dataclass
class AlertConfig:
    symbols: list[str] = field(default_factory=lambda: ["XAUUSD", "EURUSD", "GBPUSD"])
    timeframes: list[str] = field(default_factory=lambda: ["M5", "M15"])
    history_days: int = 45
    kinds: list[str] = field(default_factory=lambda: ["setup", "sweep", "shift"])
    models: list[str] = field(default_factory=lambda: ["2022_model", "unicorn", "breaker", "silver_bullet"])
    variant: str = "2R"
    sweep_levels: list[str] = field(default_factory=lambda: ["pdh", "pdl", "pwh", "pwl", "asia_high", "asia_low",
                                                             "london_high", "london_low", "eqh", "eql"])
    min_sweep_depth_atr: float = 0.1  # ignore sweeps that poke past the level by less than this
    shift_after_sweep_bars: int = 24
    killzones: list[str] = field(default_factory=list)  # empty = any time
    min_checks: int = 0
    chart: bool = True
    chart_bars: int = 120
    poll_seconds: int = 15

    @classmethod
    def load(cls, path: Path | str | None = None) -> "AlertConfig":
        path = Path(path) if path else DEFAULT_CONFIG
        if not path.exists():
            return cls()
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        flat = {}
        for v in data.values():  # sections are only for readability
            flat.update(v if isinstance(v, dict) else {})
        flat.update({k: v for k, v in data.items() if not isinstance(v, dict)})
        known = cls.__dataclass_fields__
        unknown = set(flat) - set(known)
        if unknown:
            raise ValueError(f"{path}: unknown settings {sorted(unknown)}")
        bad = set(flat.get("models", [])) - set(MODELS)
        if bad:
            raise ValueError(f"{path}: unknown models {sorted(bad)}; choose from {sorted(MODELS)}")
        return cls(**flat)


@dataclass
class Alert:
    key: str  # unique id, used to never send the same alert twice
    kind: str
    symbol: str
    tf: str
    time: pd.Timestamp  # open time (UTC) of the bar whose close made the event known
    direction: str  # 'bull' / 'bear'
    headline: str
    details: list[str]
    checks: list[tuple[str, bool]]
    plan: dict | None = None  # entry / stop / target for setups
    chart_path: Path | None = None

    @property
    def closed(self) -> pd.Timestamp:
        """When the event's candle closed, i.e. when the alert could first be known."""
        return pd.Timestamp(self.time) + pd.Timedelta(minutes=TF_MINUTES.get(self.tf.upper(), 0))

    @property
    def score(self) -> int:
        return sum(ok for _, ok in self.checks)


# ---------------------------------------------------------------- context checklist

def checklist(det: Detections, i: int, direction: str) -> list[tuple[str, bool]]:
    """Context at bar i, each item marked True if it agrees with the direction."""
    sign = 1 if direction == "bull" else -1
    out = []
    for k, label in (("h4", "H4 bias"), ("d1", "D1 bias")):
        b = int(det.bias[k][i])
        word = {1: "bullish", -1: "bearish", 0: "unclear"}[b]
        out.append((f"{label} {word}", b == sign))
    kz = det.killzone[i]
    out.append((f"in {KZ_LABELS.get(kz, kz)}" if kz else "outside killzones", bool(kz)))
    if det.ctx is not None:
        pos = det.ctx["ipda20_pos"].iloc[i]
        if not np.isnan(pos):
            zone = "discount" if pos < 0.5 else "premium"
            ok = (pos < 0.5) if sign == 1 else (pos > 0.5)
            out.append((f"{zone} of the 20-day range ({pos:.0%})", ok))
        draw = int(det.ctx["draw"].iloc[i])
        if draw:
            name = det.ctx["liq_above_name" if draw == 1 else "liq_below_name"].iloc[i]
            label = LEVEL_LABELS.get(str(name), str(name))
            out.append((f"nearest draw {'above' if draw == 1 else 'below'} ({label})", draw == sign))
    return out


def level_label(name: str) -> str:
    """'pdh' -> 'PDH', 'H4_eql' -> 'H4 equal lows'."""
    tf, _, base = name.partition("_") if name[:2] in ("H1", "H4", "D1") else ("", "", name)
    text = LEVEL_LABELS.get(base, base)
    return f"{tf} {text}" if tf else text


def ny(ts: pd.Timestamp) -> str:
    return pd.Timestamp(ts).tz_convert(NY).strftime("%a %d %b %H:%M NY")


def fmt(price: float, ref: float) -> str:
    return f"{price:.5f}" if ref < 20 else (f"{price:.3f}" if ref < 500 else f"{price:.2f}")


# ---------------------------------------------------------------- the scan

def scan(df: pd.DataFrame, symbol: str, tf: str, cfg: AlertConfig, since: pd.Timestamp | None = None,
         det: Detections | None = None) -> list[Alert]:
    """Alerts for events made known by candles AFTER `since` (UTC bar open time); None = only the last candle.

    df must contain closed candles only.
    """
    if len(df) < 50:
        return []
    det = det if det is not None else detect(df, full=True)
    times = df.index
    first_new = int(np.searchsorted(times, since, side="right")) if since is not None else len(df) - 1
    if first_new >= len(df):
        return []
    ref = float(df["close"].iloc[-1])
    alerts: list[Alert] = []

    def new(i) -> bool:
        return first_new <= i < len(df)

    # --- model setups
    if "setup" in cfg.kinds:
        for model in cfg.models:
            vs = variants(model)
            settings = vs.get(cfg.variant) or next(iter(vs.values()))
            setups = find_setups(det, model=model, **settings)
            for s in setups[setups["signal_idx"].map(new)].itertuples():
                i = int(s.signal_idx)
                swept = ", ".join(level_label(n) for n in str(s.swept).split("+") if n and n != "nan")
                order = "Market (next open)" if s.order == "market" else f"Limit {fmt(s.entry, ref)}"
                details = [
                    f"{order} · Stop {fmt(s.stop, ref)} · Target {fmt(s.target, ref)} "
                    f"({s.planned_rr:.1f}R{', ' + LEVEL_LABELS.get(s.target_name, s.target_name) if s.target_name not in ('', '2R', 'rr') else ''})",
                ]
                parts = str(s.anchor_kind).split("+")
                flip = parts[0] in ("RBS", "SBR")
                if flip:
                    role = "support" if parts[0] == "RBS" else "resistance"
                    broke = times[int(s.anchor_idx)] + pd.Timedelta(minutes=TF_MINUTES.get(tf.upper(), 0))
                    level = getattr(s, "level", s.zone_top)
                    details.append(f"{swept[:1].upper() + swept[1:]} {fmt(level, ref)} broken {ny(broke)}, "
                                   f"retested and held as {role}")
                    if s.zone_kind not in ("level", ""):
                        details.append(f"Retest traded into a {'bullish' if s.direction == 'bull' else 'bearish'} "
                                       f"{ZONE_LABELS.get(s.zone_kind, s.zone_kind)} "
                                       f"{fmt(s.zone_bottom, ref)}-{fmt(s.zone_top, ref)}")
                    if "ENG" in parts:
                        details.append(f"Rejection candle: {'bullish' if s.direction == 'bull' else 'bearish'} engulfing")
                elif swept:
                    details.append(f"Liquidity taken: {swept}")
                if isinstance(s.zone_kind, str) and s.zone_kind and not flip:
                    details.append(f"Entry zone: {s.zone_kind.upper() if len(s.zone_kind) <= 4 else s.zone_kind}")
                details.append(f"Backtest ({cfg.variant}): {BACKTEST_NOTES.get(model, 'no edge found')}, no proven edge")
                alerts.append(Alert(
                    key=f"setup|{symbol}|{tf}|{model}|{times[i].isoformat()}|{s.direction}",
                    kind="setup", symbol=symbol, tf=tf, time=times[i], direction=s.direction,
                    headline=(" + ".join(FLIP_LABELS.get(x, x) for x in parts) + " " if flip
                              else f"{MODEL_NAMES.get(model, model)} ") + ("LONG" if s.direction == "bull" else "SHORT"),
                    details=details, checks=checklist(det, i, s.direction),
                    plan=dict(time=times[i], direction=s.direction, entry=float(s.entry), stop=float(s.stop),
                              target=float(s.target), label=model,
                              level=float(s.level) if flip and hasattr(s, "level") else None,
                              level_label=swept, level_from=times[int(s.anchor_idx)] if flip else None)))

    # --- key level sweeps (several levels taken by one candle -> one alert)
    sw = det.sweeps
    if len(sw):
        sw = sw[(sw["outcome"] == "sweep") & sw["name"].isin(cfg.sweep_levels)
                & (sw["depth_atr"] >= cfg.min_sweep_depth_atr)]
        sw = sw[sw["known_idx"].map(new)]
    if "sweep" in cfg.kinds and len(sw):
        for (i, side), g in sw.groupby(["known_idx", "side"]):
            i = int(i)
            direction = g["direction"].iloc[0]
            names = ", ".join(dict.fromkeys(LEVEL_LABELS.get(n, n) for n in g["name"]))
            ext = g["extreme"].iloc[0]
            alerts.append(Alert(
                key=f"sweep|{symbol}|{tf}|{times[i].isoformat()}|{side}",
                kind="sweep", symbol=symbol, tf=tf, time=times[i], direction=direction,
                headline=f"Sweep of {names}",
                details=[f"Wick to {fmt(ext, ref)}, closed back {'above' if side == 'low' else 'below'} "
                         f"{fmt(g['level'].iloc[0], ref)}",
                         f"Watch for a {'bullish' if direction == 'bull' else 'bearish'} shift + FVG / OB"],
                checks=checklist(det, i, direction)))

    # --- structure shift with displacement, after a sweep the same way
    if "shift" in cfg.kinds and len(det.structure):
        st = det.structure
        st = st[(st["kind"] == "MSS") & st["displacement"].astype(bool) & st["idx"].map(new)]
        allsw = det.sweeps
        if len(allsw):
            allsw = allsw[(allsw["outcome"] == "sweep") & allsw["name"].isin(cfg.sweep_levels)
                          & (allsw["depth_atr"] >= cfg.min_sweep_depth_atr)]
        for e in st.itertuples():
            i = int(e.idx)
            prior = allsw[(allsw["direction"] == e.direction) & (allsw["known_idx"] <= i)
                          & (allsw["known_idx"] >= i - cfg.shift_after_sweep_bars)] if len(allsw) else allsw
            if prior.empty:
                continue
            names = ", ".join(dict.fromkeys(LEVEL_LABELS.get(n, n) for n in prior["name"]))
            alerts.append(Alert(
                key=f"shift|{symbol}|{tf}|{times[i].isoformat()}|{e.direction}",
                kind="shift", symbol=symbol, tf=tf, time=times[i], direction=e.direction,
                headline=f"{'Bullish' if e.direction == 'bull' else 'Bearish'} MSS after sweep",
                details=[f"Closed {'above' if e.direction == 'bull' else 'below'} {fmt(e.level, ref)} "
                         f"with displacement ({e.body_atr:.1f} ATR body)",
                         f"Swept first: {names}",
                         "Watch for a retrace into the FVG / OB left by the move"],
                checks=checklist(det, i, e.direction)))

    alerts = list({a.key: a for a in reversed(alerts)}.values())[::-1]  # one per key (first wins)
    if cfg.killzones:
        alerts = [a for a in alerts if det.killzone[times.get_loc(a.time)] in cfg.killzones]
    return [a for a in alerts if a.score >= cfg.min_checks]


# ---------------------------------------------------------------- message text

def format_alert(a: Alert) -> str:
    """Telegram HTML message."""
    icon = "🟢" if a.direction == "bull" else "🔴"
    kind = {"setup": "SETUP", "sweep": "SWEEP", "shift": "SHIFT"}[a.kind]
    lines = [f"{icon} <b>{a.symbol} {a.tf} · {kind}</b>", f"<b>{esc(a.headline)}</b>",
             f"Candle closed: {ny(a.closed)}"]
    lines += [esc(d) for d in a.details]
    lines.append(f"Context {a.score}/{len(a.checks)}:")
    lines += [f"{'✅' if ok else '▫️'} {esc(text)}" for text, ok in a.checks]
    lines.append("<i>Information only. No order was placed.</i>")
    return "\n".join(lines)


def esc(s: str) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
