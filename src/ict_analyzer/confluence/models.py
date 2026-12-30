"""The ICT model library: each model is a preset of confluence.engine.find_setups.

Definitions follow docs/ict-catalog.md (section B). Where sources disagree, the alternatives are left as
engine parameters, and `variants()` lists the ones the research script tries for every model.
"""
from __future__ import annotations

import numpy as np

from .engine import find_setups
from .setups import Detections

KEY_LEVELS = ("pdh", "pdl", "pwh", "pwl", "pmh", "pml", "pqh", "pql",
              "asia_high", "asia_low", "london_high", "london_low")
MAIN_KILLZONES = {"killzone": ("london", "ny_am", "ny_pm")}


# ---------------------------------------------------------------- filters

def beyond_midnight_open(det: Detections, sig: int, direction: str, extreme: float) -> bool:
    """Judas swing: the false move went against the day, below the midnight open for a long
    (above it for a short)."""
    mo = det.ctx["midnight_open"].to_numpy()[sig]
    if np.isnan(mo):
        return False
    return extreme < mo if direction == "bull" else extreme > mo


def against_day_move(det: Detections, sig: int, direction: str, extreme: float) -> bool:
    """London close reversal: fade the day's move. Long only if price is below the midnight open."""
    mo = det.ctx["midnight_open"].to_numpy()[sig]
    if np.isnan(mo):
        return False
    close = det.df["close"].to_numpy()[sig]
    return close < mo if direction == "bull" else close > mo


# ---------------------------------------------------------------- the library

MODELS: dict[str, dict] = {
    # 2022 model core: sweep of key liquidity -> MSS with displacement -> FVG entry
    "2022_model": dict(shift="mss"),
    # Silver Bullet: inside an SB hour, liquidity taken (any, incl. swing points) -> FVG toward the draw
    "silver_bullet": dict(shift="none", sweep_names="all", zone_window=12,
                          windows={"silver_bullet": ("sb_london", "sb_am", "sb_pm")}),
    # Turtle Soup: false break of a prior day/week/session high or low, enter on the close back inside
    "turtle_soup": dict(shift="none", sweep_names=KEY_LEVELS, entry_kinds=None),
    # Unicorn: sweep -> shift -> breaker overlapping an FVG, entry in the overlap
    "unicorn": dict(shift="mss_bos", entry_kinds=("unicorn",), zone_window=6),
    # Breaker: sweep -> shift -> retrace into the breaker block
    "breaker": dict(shift="mss_bos", entry_kinds=("breaker",), zone_window=6),
    # OTE: trend continuation; displacement break with the H4 trend -> 62-79% retracement of the leg
    "ote": dict(shift="mss_bos", require_sweep=False, entry_kinds=("ote",), zone_window=0, bias="h4",
                max_bars_to_shift=48),
    # IFVG: sweep -> an FVG against the new direction is closed through -> entry on its retest
    "ifvg": dict(shift="none", entry_kinds=("ifvg",), zone_window=24, sweep_names="all"),
    # Judas swing / PO3: false move beyond the midnight open in London or NY AM, against the H4 bias,
    # then MSS -> FVG
    "judas_po3": dict(shift="mss_bos", windows={"killzone": ("london", "ny_am")}, bias="h4",
                      filters=(beyond_midnight_open,), sweep_names="all"),
    # Asia range sweep (LIQUIDITY IN THE FOREX MARKET pdf): London / NY AM takes one side of the Asian
    # range -> shift -> OB or FVG -> target the other side
    "asia_sweep": dict(shift="mss_bos", sweep_names=("asia_high", "asia_low"),
                       windows={"killzone": ("london", "ny_am")}, entry_kinds=("ob", "fvg"),
                       target="liquidity", target_names=("asia_high", "asia_low"), min_rr=1.0),
    # London close: 10:00-12:00 NY, a sweep then shift that fades the day's move
    "london_close": dict(shift="mss_bos", sweep_names="all", windows={"killzone": ("london_close",)},
                         filters=(against_day_move,)),
    # SBR / RBS: a key level (PDH/PDL, PWH/PWL, Asia/London H/L, equal highs/lows...) broken and held,
    # retested from the other side and rejected -> market entry, stop beyond the retest
    "sbr_rbs": dict(setup="flip"),
    # the same, also on ordinary swing highs / lows
    "sbr_rbs_swing": dict(setup="flip", sweep_names="all"),
    # SBR / RBS with confirmation: the retest trades into an order block at the level, and/or the rejection
    # candle is an engulfing candle (stop beyond the OB too)
    "sbr_rbs_ob": dict(setup="flip", flip_zone_kinds=("ob",)),
    "sbr_rbs_engulf": dict(setup="flip", flip_engulfing=True),
    "sbr_rbs_ob_engulf": dict(setup="flip", flip_zone_kinds=("ob",), flip_engulfing=True),
    # SBR / RBS of an H4 level (swing / equal highs and lows, broken by an H4 close), entered on the entry
    # timeframe when the retest is rejected; optionally an entry-timeframe OB at the level and an engulfing candle.
    # Any time of day: an H4 level can be retested in any session.
    "h4_sbr_rbs": dict(setup="flip", flip_htf="4h", windows={}),
    "h4_sbr_rbs_ob": dict(setup="flip", flip_htf="4h", flip_zone_kinds=("ob",), windows={}),
    "h4_sbr_rbs_engulf": dict(setup="flip", flip_htf="4h", flip_engulfing=True, flip_engulf_bars=12, windows={}),
    "h4_sbr_rbs_ob_engulf": dict(setup="flip", flip_htf="4h", flip_zone_kinds=("ob",), flip_engulfing=True,
                                 flip_engulf_bars=12, windows={}),
}

# settings tried for every model (on top of its preset); each model's own fixed choices win
VARIANTS = {
    "2R": dict(target="rr", rr=2.0),
    "liq": dict(target="liquidity", min_rr=1.5),
    "2R h4": dict(target="rr", rr=2.0, bias="h4"),
    "liq h4": dict(target="liquidity", min_rr=1.5, bias="h4"),
}
FIXED = {  # parameters a model's definition fixes, so variants may not override them
    "ote": ("bias",), "judas_po3": ("bias",), "asia_sweep": ("target", "target_names", "min_rr", "rr"),
}


def variants(model: str) -> dict[str, dict]:
    """Variant name -> full settings for one model, skipping variants that only repeat a fixed choice."""
    base = MODELS[model]
    out = {}
    for name, v in VARIANTS.items():
        v = {k: val for k, val in v.items() if k not in FIXED.get(model, ())}
        cfg = {**base, **v}
        key = tuple(sorted((k, str(val)) for k, val in cfg.items()))
        if key not in {tuple(sorted((k, str(val)) for k, val in c.items())) for c in out.values()}:
            out[name] = cfg
    return out


def run_model(det: Detections, model: str, **overrides):
    return find_setups(det, model=model, **{**MODELS[model], **overrides})
