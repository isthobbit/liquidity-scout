"""PD arrays: order blocks, breakers, mitigation blocks, inverse FVGs, balanced price ranges,
volume imbalances, rejection blocks, OTE zones and opening gaps (NDOG / NWOG).

Every function returns zones in the same format, so setups, charts and backtests can treat them alike:

  kind             'ob', 'breaker', 'mitigation', 'unicorn', 'ifvg', 'bpr', 'vi', 'rejection', 'ote',
                   'ndog', 'nwog'
  direction        'bull' (support: expect price to bounce up from it) or 'bear' (resistance)
  top, bottom      zone edges
  mid              50% level (mean threshold for blocks, CE for gaps, 70.5% "sweet spot" for OTE)
  start_idx        first bar of the zone's source candles
  formed_idx       bar at whose close the zone is known. Use it only after this bar.
  touched_idx      first bar after formed_idx that trades into the zone
  mid_idx          first bar after formed_idx that reaches `mid`
  invalidated_idx  first bar after formed_idx that closes beyond the far edge (zone failed)
-1 = did not happen within `max_lookahead` bars. Extra columns are specific to each kind.

Definitions are in docs/ict-catalog.md. Sources disagree on several details; those are parameters.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.sessions import add_session_columns
from .common import atr, first_true

ZONE_COLS = ["kind", "direction", "top", "bottom", "mid", "start_idx", "formed_idx",
             "touched_idx", "mid_idx", "invalidated_idx"]


# ---------------------------------------------------------------- shared

def _lifecycle(df: pd.DataFrame, zones: list[dict], max_lookahead: int) -> pd.DataFrame:
    """Fill touched / mid / invalidated for raw zones and return them as a DataFrame."""
    h, l, c = (df[k].to_numpy() for k in ("high", "low", "close"))
    n = len(df)
    for z in zones:
        a = int(z["formed_idx"]) + 1
        b = min(n, a + max_lookahead)
        if z["direction"] == "bull":  # support: price comes down into it
            t = first_true(l[a:b] <= z["top"])
            m = first_true(l[a:b] <= z["mid"])
            x = first_true(c[a:b] < z["bottom"])
        else:
            t = first_true(h[a:b] >= z["bottom"])
            m = first_true(h[a:b] >= z["mid"])
            x = first_true(c[a:b] > z["top"])
        z["touched_idx"], z["mid_idx"], z["invalidated_idx"] = (a + v if v >= 0 else -1 for v in (t, m, x))
    extra = sorted({k for z in zones for k in z} - set(ZONE_COLS))
    out = pd.DataFrame(zones, columns=ZONE_COLS + extra)
    return out.sort_values("formed_idx", kind="stable").reset_index(drop=True)


def add_times(df: pd.DataFrame, zones: pd.DataFrame) -> pd.DataFrame:
    """Add *_time columns for every *_idx column (NaT where -1)."""
    out = zones.copy()
    for col in [c for c in zones.columns if c.endswith("_idx")]:
        out[col.replace("_idx", "_time")] = [df.index[int(i)] if i >= 0 else pd.NaT for i in zones[col]]
    return out


# ---------------------------------------------------------------- order blocks, breakers, mitigation

def order_blocks(
    df: pd.DataFrame,
    structure: pd.DataFrame,
    fvgs: pd.DataFrame | None = None,
    use_body: bool = False,
    require_displacement: bool = True,
    require_fvg: bool = False,
    max_search: int = 10,
    max_lookahead: int = 5000,
) -> pd.DataFrame:
    """Order block = last opposite-colour candle before the move that broke structure.

    Bullish: for a bullish BOS/MSS at bar i, find the lowest low of the leg (between the broken swing
    and i). The OB is the last down-close candle at or before that low (searching back at most
    max_search bars). Zone = that candle's full range (use_body=True: open-close only).
    Known at the close of the break bar i. mid = mean threshold (50% of the candle body).
    require_fvg: the leg from the OB to the break must leave an FVG in the same direction.
    Extra columns: break_idx, leg_extreme_idx, leg_far (the leg's high for bull OBs), break_kind.
    """
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    ev = structure if not require_displacement else structure[structure["displacement"].astype(bool)]
    if require_fvg and fvgs is None:
        raise ValueError("require_fvg needs fvgs")
    zones = []
    for e in ev.itertuples():
        i, s = int(e.idx), int(e.swing_idx)
        bull = e.direction == "bull"
        seg = l[s:i + 1] if bull else h[s:i + 1]
        ext = s + int(seg.argmin() if bull else seg.argmax())
        ob = -1
        for k in range(ext, max(-1, ext - max_search - 1), -1):
            if (c[k] < o[k]) if bull else (c[k] > o[k]):
                ob = k
                break
        if ob < 0:
            continue
        if require_fvg:
            f = fvgs[(fvgs["direction"] == e.direction) & (fvgs["start_idx"] >= ob) & (fvgs["formed_idx"] <= i)]
            if f.empty:
                continue
        top = max(o[ob], c[ob]) if use_body else h[ob]
        bottom = min(o[ob], c[ob]) if use_body else l[ob]
        far = h[ext:i + 1].max() if bull else l[ext:i + 1].min()
        zones.append({"kind": "ob", "direction": e.direction, "top": top, "bottom": bottom,
                      "mid": (o[ob] + c[ob]) / 2, "start_idx": ob, "formed_idx": i,
                      "break_idx": i, "leg_extreme_idx": ext, "leg_far": far, "break_kind": e.kind})
    return _lifecycle(df, zones, max_lookahead)


def breakers(df: pd.DataFrame, obs: pd.DataFrame, max_lookahead: int = 5000) -> pd.DataFrame:
    """Failed order blocks, flipped to the other direction. Known at the close that broke the OB.

    breaker:    before failing, price ran the leg's extreme (a bullish OB: a higher high than the leg
                that created it), i.e. liquidity was swept first. The classic ICT breaker.
    mitigation: failed without that sweep (a lower high, then the break).
    Extra columns: ob_formed_idx, swept (bool).
    """
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    zones = []
    for z in obs[obs["invalidated_idx"] >= 0].itertuples():
        x, f = int(z.invalidated_idx), int(z.formed_idx)
        bull_ob = z.direction == "bull"
        between = slice(f + 1, x)
        if x > f + 1:
            swept = h[between].max() > z.leg_far if bull_ob else l[between].min() < z.leg_far
        else:
            swept = False
        zones.append({"kind": "breaker" if swept else "mitigation",
                      "direction": "bear" if bull_ob else "bull", "top": z.top, "bottom": z.bottom,
                      "mid": z.mid, "start_idx": z.start_idx, "formed_idx": x,
                      "ob_formed_idx": f, "swept": bool(swept)})
    return _lifecycle(df, zones, max_lookahead)


# ---------------------------------------------------------------- gaps

def inverse_fvgs(df: pd.DataFrame, fvgs: pd.DataFrame, max_lookahead: int = 5000) -> pd.DataFrame:
    """An FVG that price closed through flips: a failed bullish FVG becomes bearish resistance.
    Known at the close that invalidated the FVG. Extra column: fvg_formed_idx."""
    zones = [{"kind": "ifvg", "direction": "bear" if f.direction == "bull" else "bull",
              "top": f.top, "bottom": f.bottom, "mid": f.ce, "start_idx": f.start_idx,
              "formed_idx": int(f.invalidated_idx), "fvg_formed_idx": int(f.formed_idx)}
             for f in fvgs[fvgs["invalidated_idx"] >= 0].itertuples()]
    return _lifecycle(df, zones, max_lookahead)


def balanced_price_ranges(df: pd.DataFrame, fvgs: pd.DataFrame, max_gap_bars: int = 20,
                          max_lookahead: int = 5000) -> pd.DataFrame:
    """Overlap of a bullish and a bearish FVG formed within max_gap_bars of each other.
    (Price normally runs through the older gap to create the newer one, so the older is usually
    already closed through; that is expected.) Direction = the newer FVG's direction (the latest displacement). Known when the newer one forms.
    Extra columns: older_formed_idx."""
    fv = fvgs.sort_values("formed_idx")
    bull, bear = fv[fv["direction"] == "bull"], fv[fv["direction"] == "bear"]
    zones = []
    for new_set, old_set in ((bull, bear), (bear, bull)):
        o_formed = old_set["formed_idx"].to_numpy()
        o_top, o_bottom = old_set["top"].to_numpy(), old_set["bottom"].to_numpy()
        o_start = old_set["start_idx"].to_numpy()
        for f in new_set.itertuples():
            k = int(f.formed_idx)
            cand = np.flatnonzero((o_formed < k) & (o_formed >= k - max_gap_bars))
            for j in cand:
                top, bottom = min(f.top, o_top[j]), max(f.bottom, o_bottom[j])
                if top <= bottom:
                    continue
                zones.append({"kind": "bpr", "direction": f.direction, "top": top, "bottom": bottom,
                              "mid": (top + bottom) / 2, "start_idx": int(min(o_start[j], f.start_idx)),
                              "formed_idx": k, "older_formed_idx": int(o_formed[j])})
    return _lifecycle(df, zones, max_lookahead)


def volume_imbalances(df: pd.DataFrame, min_size_atr: float = 0.05, atr_period: int = 14,
                      max_lookahead: int = 5000) -> pd.DataFrame:
    """Two consecutive candles whose bodies do not overlap while their wicks do.
    Bullish: open[k] > close[k-1] (both up-close candles), low[k] <= high[k-1]. Zone = [close[k-1], open[k]].
    Ignores gaps smaller than min_size_atr x ATR (on FX, 1-point body gaps are noise)."""
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    a = atr(df, atr_period).to_numpy()
    prev_c, prev_o, prev_h, prev_l = c[:-1], o[:-1], h[:-1], l[:-1]
    cur_o, cur_c, cur_h, cur_l = o[1:], c[1:], h[1:], l[1:]
    size_min = min_size_atr * a[1:]
    bull = (prev_c > prev_o) & (cur_c > cur_o) & (cur_o - prev_c > size_min) & (cur_l <= prev_h)
    bear = (prev_c < prev_o) & (cur_c < cur_o) & (prev_c - cur_o > size_min) & (cur_h >= prev_l)
    zones = []
    for k in np.flatnonzero(bull) + 1:
        zones.append({"kind": "vi", "direction": "bull", "top": o[k], "bottom": c[k - 1],
                      "mid": (o[k] + c[k - 1]) / 2, "start_idx": k - 1, "formed_idx": k})
    for k in np.flatnonzero(bear) + 1:
        zones.append({"kind": "vi", "direction": "bear", "top": c[k - 1], "bottom": o[k],
                      "mid": (o[k] + c[k - 1]) / 2, "start_idx": k - 1, "formed_idx": k})
    return _lifecycle(df, zones, max_lookahead)


def opening_gaps(df: pd.DataFrame, min_size: float = 0.0, max_lookahead: int = 50000) -> pd.DataFrame:
    """NDOG: gap between the last close of a forex day (17:00 NY) and the first open of the next.
    NWOG: the same between Friday's close and the week's first open (replaces that day's NDOG).
    Direction = 'bull' for a gap up (the gap sits below price, acting as support), 'bear' for a gap down.
    Known at the close of the first bar after the gap. Extra column: size."""
    s = add_session_columns(df)
    o, c = df["open"].to_numpy(), df["close"].to_numpy()
    tday = s["trading_day"].to_numpy()
    first = np.flatnonzero(tday[1:] != tday[:-1]) + 1
    week = pd.DatetimeIndex(s["trading_day"]).to_period("W").astype(str).to_numpy()
    zones = []
    for k in first:
        gap = o[k] - c[k - 1]
        if abs(gap) <= min_size:
            continue
        top, bottom = max(o[k], c[k - 1]), min(o[k], c[k - 1])
        zones.append({"kind": "nwog" if week[k] != week[k - 1] else "ndog",
                      "direction": "bull" if gap > 0 else "bear", "top": top, "bottom": bottom,
                      "mid": (top + bottom) / 2, "start_idx": k - 1, "formed_idx": k, "size": abs(gap)})
    return _lifecycle(df, zones, max_lookahead)


def unicorns(df: pd.DataFrame, brk: pd.DataFrame, fvgs: pd.DataFrame, max_gap_bars: int = 3,
             max_lookahead: int = 5000) -> pd.DataFrame:
    """Unicorn: a breaker overlapping an FVG of the same direction, formed within max_gap_bars of each other.
    Zone = the overlap. Known when the later of the two is known. Extra columns: breaker_formed_idx."""
    b = brk[brk["kind"] == "breaker"]
    zones = []
    for d in ("bull", "bear"):
        f = fvgs[fvgs["direction"] == d]
        f_formed, f_top, f_bottom = (f[c].to_numpy() for c in ("formed_idx", "top", "bottom"))
        for z in b[b["direction"] == d].itertuples():
            k = int(z.formed_idx)
            for j in np.flatnonzero(np.abs(f_formed - k) <= max_gap_bars):
                top, bottom = min(z.top, f_top[j]), max(z.bottom, f_bottom[j])
                if top <= bottom:
                    continue
                zones.append({"kind": "unicorn", "direction": d, "top": top, "bottom": bottom,
                              "mid": (top + bottom) / 2, "start_idx": int(z.start_idx),
                              "formed_idx": max(k, int(f_formed[j])), "breaker_formed_idx": k})
    return _lifecycle(df, zones, max_lookahead)


# ---------------------------------------------------------------- wicks and retracements

def rejection_blocks(df: pd.DataFrame, swings: pd.DataFrame, min_wick_atr: float = 0.5,
                     atr_period: int = 14, max_lookahead: int = 5000) -> pd.DataFrame:
    """Wick zone of a swing candle: for a swing high, from the top of its body to its high (bearish).
    Only wicks of at least min_wick_atr x ATR count. Known when the swing is confirmed.
    Usually only interesting where the wick swept liquidity: join with find_sweeps on source idx."""
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    a = atr(df, atr_period).to_numpy()
    zones = []
    for s in swings.itertuples():
        i = int(s.idx)
        if s.kind == "high":
            top, bottom, d = h[i], max(o[i], c[i]), "bear"
        else:
            top, bottom, d = min(o[i], c[i]), l[i], "bull"
        if top - bottom < min_wick_atr * a[i]:
            continue
        zones.append({"kind": "rejection", "direction": d, "top": top, "bottom": bottom,
                      "mid": (top + bottom) / 2, "start_idx": i, "formed_idx": int(s.confirmed_idx)})
    return _lifecycle(df, zones, max_lookahead)


def ote_zones(df: pd.DataFrame, structure: pd.DataFrame, low_fib: float = 0.62, high_fib: float = 0.79,
              sweet: float = 0.705, require_displacement: bool = True,
              max_lookahead: int = 5000) -> pd.DataFrame:
    """Optimal trade entry: 62-79% retracement of the leg that broke structure, measured on wicks
    from the leg's origin (lowest low between the broken swing and the break, for a bullish leg) to the
    highest high reached by the break bar. Fixed at the break bar (known then); ICT redraws it if the
    leg extends, which would need information from later bars.
    invalidated = a close beyond the leg's origin (100%). Extra columns: leg_low, leg_high."""
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    ev = structure if not require_displacement else structure[structure["displacement"].astype(bool)]
    zones = []
    for e in ev.itertuples():
        i, s = int(e.idx), int(e.swing_idx)
        if e.direction == "bull":
            ext = s + int(l[s:i + 1].argmin())
            lo, hi = l[ext], h[ext:i + 1].max()
            rng = hi - lo
            top, bottom, mid, d = hi - low_fib * rng, hi - high_fib * rng, hi - sweet * rng, "bull"
        else:
            ext = s + int(h[s:i + 1].argmax())
            hi, lo = h[ext], l[ext:i + 1].min()
            rng = hi - lo
            bottom, top, mid, d = lo + low_fib * rng, lo + high_fib * rng, lo + sweet * rng, "bear"
        if rng <= 0:
            continue
        zones.append({"kind": "ote", "direction": d, "top": top, "bottom": bottom, "mid": mid,
                      "start_idx": ext, "formed_idx": i, "leg_low": lo, "leg_high": hi})
    out = _lifecycle(df, zones, max_lookahead)
    # OTE fails at the leg's origin, not at the zone's far edge: recompute invalidation
    c = df["close"].to_numpy()
    n = len(df)
    inv = []
    for z in out.itertuples():
        a = int(z.formed_idx) + 1
        b = min(n, a + max_lookahead)
        x = first_true(c[a:b] < z.leg_low) if z.direction == "bull" else first_true(c[a:b] > z.leg_high)
        inv.append(a + x if x >= 0 else -1)
    out["invalidated_idx"] = inv
    return out


# ---------------------------------------------------------------- everything at once

def all_pd_arrays(df: pd.DataFrame, swings: pd.DataFrame, structure: pd.DataFrame,
                  fvgs: pd.DataFrame) -> pd.DataFrame:
    """Every PD array kind in one table (default settings)."""
    obs = order_blocks(df, structure, fvgs)
    brk = breakers(df, obs)
    parts = [obs, brk, unicorns(df, brk, fvgs), inverse_fvgs(df, fvgs), balanced_price_ranges(df, fvgs),
             volume_imbalances(df), rejection_blocks(df, swings), ote_zones(df, structure), opening_gaps(df)]
    parts = [p for p in parts if len(p)]
    if not parts:
        return pd.DataFrame(columns=ZONE_COLS)
    return pd.concat(parts, ignore_index=True).sort_values("formed_idx", kind="stable").reset_index(drop=True)
