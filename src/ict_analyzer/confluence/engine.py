"""General setup engine. Every ICT model in confluence/models.py is a preset of `find_setups`.

The skeleton (bullish; bearish is the mirror image):
  1. Anchor
       shift='mss' / 'mss_bos': a bullish structure break (optionally with displacement). If require_sweep,
                                a low-side sweep must have been confirmed in the `max_bars_to_shift` bars before it.
       shift='none':            the sweep itself (its reclaim bar) is the anchor.
  2. Signal bar: the first bar from the anchor up to `zone_window` bars later at which
       - the sweep's low is still intact,
       - an entry zone of an allowed kind exists (see below), unless entry_kinds is None,
       - the bar is inside the allowed time windows, the bias agrees, and every extra filter passes.
  3. Entry zone: the most recently formed zone of an allowed kind and direction, known by the signal bar,
     not yet traded into, and formed after the swing low (for FVGs: starting after it).
     Limit entry at its edge (entry_at='edge') or its 50% level ('mid'). entry_kinds=None: market entry
     at the next bar's open (order='market').
  4. Stop: beyond the lowest low since the sweep (or the last `max_bars_to_shift` bars), plus a buffer.
  5. Target: rr x risk, or the nearest untaken opposing liquidity between min_rr and max_rr
     (optionally only levels named in target_names).

setup='flip' is a different skeleton: SBR / RBS (detectors.liquidity.level_flips). A level broken and held,
retested from the other side and rejected; market entry at the next open, stop beyond the retest's extreme.
The window, bias, target and stop-buffer settings work the same way; sweep_names chooses the levels.
Optional confirmation: flip_zone_kinds (e.g. ('ob',)) = the retest must trade into a still-valid zone of that
kind and the trade's direction lying at the level (stop then goes beyond the zone too); flip_engulfing = the
rejection candle must be an engulfing candle in the trade's direction.
flip_htf (e.g. '4h'): the levels are HTF swing / equal highs and lows broken by an HTF close, retested and
rejected on the entry candles (confluence.flips.htf_level_flips).

Everything is evaluated at the close of the signal bar with information known then
(tests/test_engine.py checks that cutting off the future changes nothing).
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from ..detectors.bias import combine
from ..detectors.liquidity import level_flips
from .flips import htf_level_flips
from .patterns import engulfing
from .setups import Detections

# sweepable levels that are not ordinary swing points
NON_SWING = None

ENGINE_COLS = ["model", "signal_idx", "signal_time", "direction", "order", "entry", "stop", "target", "risk",
               "extreme", "extreme_idx", "anchor_idx", "anchor_kind", "swept", "n_swept", "zone_kind",
               "zone_idx", "zone_top", "zone_bottom", "target_name", "planned_rr", "killzone",
               "bias_h4", "bias_d1"]

Filter = Callable[[Detections, int, str, float], bool]  # (det, signal_idx, direction, extreme) -> keep?


def _sweeps(det: Detections, names) -> pd.DataFrame:
    """Confirmed sweeps of the chosen levels. names: None = all except swing points, 'all' = everything,
    or a tuple of level names (may include 'swing_high' / 'swing_low')."""
    parts = [det.sweeps]
    if names == "all" or (isinstance(names, tuple) and any(n.startswith("swing") for n in names)):
        if det.swing_sweeps is None:
            raise ValueError("swing sweeps need detect(full=True)")
        parts.append(det.swing_sweeps)
    s = pd.concat([p for p in parts if p is not None and len(p)], ignore_index=True)
    if s.empty:
        return s
    s = s[s["outcome"] == "sweep"]
    if isinstance(names, tuple):
        s = s[s["name"].isin(names)]
    return s


def find_setups(
    det: Detections,
    model: str = "custom",
    shift: str = "mss",
    require_displacement: bool = True,
    require_sweep: bool = True,
    sweep_names=NON_SWING,
    max_bars_to_shift: int = 24,
    entry_kinds: tuple[str, ...] | None = ("fvg",),
    zone_window: int = 3,
    entry_at: str = "edge",
    windows: dict | None = None,
    bias: str | None = None,
    target: str = "rr",
    rr: float = 2.0,
    min_rr: float = 1.5,
    max_rr: float = 10.0,
    target_names: tuple[str, ...] | None = None,
    stop_buffer_atr: float = 0.1,
    filters: tuple[Filter, ...] = (),
    setup: str = "zone",
    flip_away_atr: float = 0.5,
    flip_max_bars: int = 48,
    flip_zone_kinds: tuple[str, ...] | None = None,
    flip_engulfing: bool = False,
    flip_engulf_bars: int = 6,
    flip_htf: str | None = None,
) -> pd.DataFrame:
    """One row per setup, at most one per anchor. See the module docstring.

    windows: {column: allowed values} on the signal bar, columns from det.sessions
             (killzone, silver_bullet, macro, weekday). Default: London, NY AM, NY PM killzones.
    """
    if setup not in ("zone", "flip"):
        raise ValueError("setup must be 'zone' or 'flip'")
    if shift not in ("mss", "mss_bos", "none"):
        raise ValueError("shift must be 'mss', 'mss_bos' or 'none'")
    if shift == "none" and not require_sweep:
        raise ValueError("shift='none' anchors on sweeps, so it needs require_sweep=True")
    if entry_at not in ("edge", "mid"):
        raise ValueError("entry_at must be 'edge' or 'mid'")
    if target not in ("rr", "liquidity"):
        raise ValueError("target must be 'rr' or 'liquidity'")
    if entry_kinds is not None and det.zones is None:
        raise ValueError("entry zones need detect(full=True)")
    windows = {"killzone": ("london", "ny_am", "ny_pm")} if windows is None else windows
    win_cols = {}
    for col, allowed in windows.items():
        src = det.sessions[col].to_numpy() if det.sessions is not None else (
            det.killzone if col == "killzone" else None)
        if src is None:
            raise ValueError(f"window column {col!r} needs detect(full=True)")
        win_cols[col] = np.isin(src, list(allowed))
    in_window = np.logical_and.reduce(list(win_cols.values())) if win_cols else np.ones(len(det.df), bool)
    bias_arr = combine(*(det.bias[k] for k in bias.split("+"))) if bias else None

    if setup == "flip":
        return _flip_setups(det, model, sweep_names, in_window, bias_arr, target, rr, min_rr, max_rr,
                            target_names, stop_buffer_atr, filters, flip_away_atr, flip_max_bars,
                            flip_zone_kinds, flip_engulfing, flip_engulf_bars, flip_htf)

    df = det.df
    h, l, c = (df[k].to_numpy() for k in ("high", "low", "close"))
    n = len(df)
    sweeps = _sweeps(det, sweep_names) if require_sweep else pd.DataFrame()
    zeros = np.zeros(n, dtype=int)
    b_h4, b_d1 = det.bias.get("h4", zeros), det.bias.get("d1", zeros)
    rows = []

    if shift == "none":
        anchors_all = sweeps.rename(columns={"known_idx": "idx"})[["idx", "direction"]].assign(kind="sweep")
    else:
        anchors_all = det.structure if shift == "mss_bos" else det.structure[det.structure["kind"] == "MSS"]
        if require_displacement:
            anchors_all = anchors_all[anchors_all["displacement"].astype(bool)]

    for direction in ("bull", "bear"):
        bull = direction == "bull"
        sign = 1 if bull else -1
        if entry_kinds is not None:
            z = det.zones[(det.zones["direction"] == direction) & det.zones["kind"].isin(entry_kinds)]
            z = z.sort_values("formed_idx", kind="stable")  # lets us slice by formation time below
            z_kind, z_start, z_formed, z_touched = (z[c_].to_numpy() for c_ in
                                                    ("kind", "start_idx", "formed_idx", "touched_idx"))
            z_top, z_bottom, z_mid = (z[c_].to_numpy() for c_ in ("top", "bottom", "mid"))
            z_is_gap = np.isin(z_kind, ["fvg", "vi", "bpr"])
        if target == "liquidity":
            tg = det.targets[det.targets["side"] == ("high" if bull else "low")]
            if target_names is not None:
                tg = tg[tg["name"].isin(target_names)]
            t_price, t_act, t_dead = (tg[c_].to_numpy() for c_ in ("price", "active_idx", "dead_idx"))
            t_name = tg["name"].to_numpy()
        if len(sweeps):
            sw = sweeps[sweeps["direction"] == direction]
            s_taken, s_known, s_ext = (sw[c_].to_numpy() for c_ in ("taken_idx", "known_idx", "extreme"))
            s_name = sw["name"].to_numpy()
        else:
            s_taken = s_known = np.array([], dtype=int)
            s_ext, s_name = np.array([]), np.array([])

        anchors = anchors_all[anchors_all["direction"] == direction]
        for m, a_kind in zip(anchors["idx"].to_numpy(), anchors["kind"].to_numpy()):
            m = int(m)
            if shift == "none":
                recent = np.flatnonzero(s_known == m)
            else:
                recent = np.flatnonzero((s_known <= m) & (s_known >= m - max_bars_to_shift))
            if require_sweep and recent.size == 0:
                continue

            for sig in range(m, min(n, m + zone_window + 1)):
                if require_sweep:
                    if bull:
                        ok = [i for i in recent if l[s_taken[i]:sig + 1].min() >= s_ext[i]]
                    else:
                        ok = [i for i in recent if h[s_taken[i]:sig + 1].max() <= s_ext[i]]
                    if not ok:
                        break
                    begin = int(min(s_taken[i] for i in ok))
                    names = sorted({str(s_name[i]) for i in ok})
                else:
                    begin, names = max(0, m - max_bars_to_shift), []
                seg = l[begin:sig + 1] if bull else h[begin:sig + 1]
                ext_idx = begin + int(seg.argmin() if bull else seg.argmax())
                extreme = float(seg.min() if bull else seg.max())

                if entry_kinds is None:
                    k, entry, zk, zi, zt, zb = -1, float(c[sig]), "", -1, np.nan, np.nan
                else:
                    # every candidate formed between the swing extreme and the signal bar
                    lo_, hi_ = np.searchsorted(z_formed, ext_idx, "left"), np.searchsorted(z_formed, sig, "right")
                    sl = slice(lo_, hi_)
                    after = np.where(z_is_gap[sl], z_start[sl] >= ext_idx, True)
                    touched = z_touched[sl]
                    cand = np.flatnonzero(after & ((touched < 0) | (touched > sig)))
                    if cand.size == 0:
                        continue
                    k = lo_ + cand[np.argmax(z_formed[sl][cand])]
                    entry = z_mid[k] if entry_at == "mid" else (z_top[k] if bull else z_bottom[k])
                    zk, zi, zt, zb = z_kind[k], int(z_formed[k]), z_top[k], z_bottom[k]
                if not in_window[sig]:
                    break
                if bias_arr is not None and bias_arr[sig] != sign:
                    break
                if not all(f(det, sig, direction, extreme) for f in filters):
                    break
                buffer = stop_buffer_atr * det.atr[sig]
                stop = extreme - buffer if bull else extreme + buffer
                risk = (entry - stop) * sign
                if risk <= 0:
                    break
                if target == "rr":
                    tp, tp_name = entry + sign * rr * risk, f"{rr:g}R"
                else:
                    reward = (t_price - entry) * sign
                    ok_t = np.flatnonzero((t_act <= sig) & (t_dead > sig)
                                          & (reward >= min_rr * risk) & (reward <= max_rr * risk))
                    if ok_t.size == 0:
                        break
                    j = ok_t[np.argmin(reward[ok_t])]
                    tp, tp_name = float(t_price[j]), str(t_name[j])
                rows.append((model, sig, df.index[sig], direction, "market" if entry_kinds is None else "limit",
                             entry, stop, tp, risk, extreme, ext_idx, m, a_kind, "+".join(names), len(names),
                             zk, zi, zt, zb, tp_name, abs(tp - entry) / risk, det.killzone[sig],
                             int(b_h4[sig]), int(b_d1[sig])))
                break

    out = pd.DataFrame(rows, columns=ENGINE_COLS)
    return out.sort_values("signal_idx", kind="stable").reset_index(drop=True)


def _level_events(det: Detections, names) -> pd.DataFrame:
    """Every sweep / break of the chosen levels (all outcomes), like _sweeps but without the outcome filter."""
    parts = [det.sweeps]
    if names == "all" or (isinstance(names, tuple) and any(n.startswith("swing") for n in names)):
        if det.swing_sweeps is None:
            raise ValueError("swing levels need detect(full=True)")
        parts.append(det.swing_sweeps)
    s = pd.concat([p for p in parts if p is not None and len(p)], ignore_index=True)
    if len(s) and isinstance(names, tuple):
        s = s[s["name"].isin(names)]
    return s


def _flip_setups(det, model, names, in_window, bias_arr, target, rr, min_rr, max_rr, target_names,
                 stop_buffer_atr, filters, away_atr, max_bars, zone_kinds=None, need_engulf=False,
                 engulf_bars=6, htf=None) -> pd.DataFrame:
    """SBR / RBS setups, one per flip that passes the window, bias, filters and target checks."""
    df = det.df
    h, l, c = (df[k].to_numpy() for k in ("high", "low", "close"))
    n = len(df)
    zeros = np.zeros(n, dtype=int)
    b_h4, b_d1 = det.bias.get("h4", zeros), det.bias.get("d1", zeros)
    if htf:
        flips = htf_level_flips(df, htf)
    else:
        flips = level_flips(df, _level_events(det, names), max_bars=max_bars, min_away_atr=away_atr)
    eng = engulfing(df) if need_engulf else None
    if zone_kinds is not None and det.zones is None:
        raise ValueError("flip_zone_kinds needs detect(full=True)")
    zones = det.zones[det.zones["kind"].isin(zone_kinds)] if zone_kinds is not None else None
    rows, levels = [], []
    for f in flips.itertuples():
        sig, direction = int(f.signal_idx), f.direction
        bull = direction == "bull"
        sign = 1 if bull else -1
        extreme = f.extreme
        if eng is not None:
            # the rejection candle: the first engulfing candle in the trade's direction that closes on the
            # right side of the level, from the first close back up to engulf_bars after the touch,
            # unless a close more than 0.1 ATR back through the level comes first
            tol, found = 0.1 * det.atr[int(f.break_idx)], -1
            for j in range(sig, min(n, int(f.touch_idx) + engulf_bars + 1)):
                if (c[j] - f.level) * sign < -tol:
                    break
                if eng[j] == sign and (c[j] - f.level) * sign > 0:
                    found = j
                    break
            if found < 0:
                continue
            sig = found
            seg = l[int(f.touch_idx):sig + 1] if bull else h[int(f.touch_idx):sig + 1]
            extreme = float(seg.min() if bull else seg.max())
        if not in_window[sig] or (bias_arr is not None and bias_arr[sig] != sign):
            continue
        if not all(fl(det, sig, direction, extreme) for fl in filters):
            continue
        ref = getattr(f, "stop_ref", extreme)  # HTF flips: at least outside the flip zone
        far = min(extreme, ref) if bull else max(extreme, ref)
        zk, zi, zt, zb = "level", int(f.break_idx), f.level, f.level
        if zones is not None:
            # a zone of the trade's direction, known before the touch, not closed through by the signal,
            # overlapping what the retest traded: [extreme, level] (with a 0.1 ATR tolerance)
            tol = 0.1 * det.atr[sig]
            lo_r, hi_r = (extreme, f.level) if bull else (f.level, extreme)
            z = zones[(zones["direction"] == direction) & (zones["formed_idx"] < f.touch_idx)
                      & ((zones["invalidated_idx"] < 0) | (zones["invalidated_idx"] > sig))
                      & (zones["bottom"] <= hi_r + tol) & (zones["top"] >= lo_r - tol)]
            if z.empty:
                continue
            zr = z.loc[z["formed_idx"].idxmax()]  # the most recent one
            zk, zi, zt, zb = str(zr["kind"]), int(zr["formed_idx"]), float(zr["top"]), float(zr["bottom"])
            far = min(far, zb) if bull else max(far, zt)  # stop beyond the zone as well
        entry = float(c[sig])  # the simulator fills at the next open and recomputes the risk there
        buffer = stop_buffer_atr * det.atr[sig]
        stop = far - buffer if bull else far + buffer
        risk = (entry - stop) * sign
        if risk <= 0:
            continue
        if target == "rr":
            tp, tp_name = entry + sign * rr * risk, f"{rr:g}R"
        else:
            tg = det.targets[det.targets["side"] == ("high" if bull else "low")]
            if target_names is not None:
                tg = tg[tg["name"].isin(target_names)]
            reward = (tg["price"].to_numpy() - entry) * sign
            ok = np.flatnonzero((tg["active_idx"].to_numpy() <= sig) & (tg["dead_idx"].to_numpy() > sig)
                                & (reward >= min_rr * risk) & (reward <= max_rr * risk))
            if ok.size == 0:
                continue
            j = ok[np.argmin(reward[ok])]
            tp, tp_name = float(tg["price"].to_numpy()[j]), str(tg["name"].to_numpy()[j])
        kind = f.kind + ("+" + zk.upper() if zones is not None else "") + ("+ENG" if eng is not None else "")
        rows.append((model, sig, df.index[sig], direction, "market", entry, stop, tp, risk, far,
                     int(f.touch_idx), int(f.break_idx), kind, str(f.name), 1, zk, zi,
                     zt, zb, tp_name, abs(tp - entry) / risk, det.killzone[sig],
                     int(b_h4[sig]), int(b_d1[sig])))
        levels.append(f.level)
    out = pd.DataFrame(rows, columns=ENGINE_COLS)
    out["level"] = levels  # the broken level (not in ENGINE_COLS: only flip setups have it)
    return out.sort_values("signal_idx", kind="stable").reset_index(drop=True)
