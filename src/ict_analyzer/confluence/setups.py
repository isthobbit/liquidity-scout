"""Setup templates: combine detector events into trade ideas.

First template: sweep -> MSS -> FVG, inside a killzone.

Bullish version (bearish is the mirror image):
  1. A low-side liquidity level is swept (wick below, close back above).
  2. Within `max_bars_to_mss` bars, a bullish MSS closes above a swing high, with displacement.
     The sweep's low must still be intact.
  3. The up-leg leaves a bullish FVG that price has not traded back into yet. It may form
     before the MSS or up to `fvg_window` bars after it.
  4. The signal bar (the bar whose close completes all of the above) is in an allowed killzone.
  5. Optional: the higher-timeframe bias (H4 and/or D1 structure) points the same way.

Entry is a limit order in the FVG, stop beyond the sweep's extreme. Target is either a fixed
R multiple or the nearest opposing liquidity (untaken key level, equal highs/lows or major swing)
that is at least `min_rr` away.
Every condition only uses information available at the close of `signal_idx`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..data.sessions import add_session_columns
from ..detectors.bias import combine, htf_bias
from ..detectors.common import atr, first_true
from ..detectors.context import context_features
from ..detectors.fvg import find_fvgs
from ..detectors.liquidity import (
    equal_levels, find_sweeps, key_levels, liquidity_targets, pool_levels, swing_levels,
)
from ..detectors.pd_arrays import ZONE_COLS, all_pd_arrays
from ..detectors.structure import market_structure
from ..detectors.swings import find_swings

SETUP_COLS = ["signal_idx", "signal_time", "direction", "entry", "stop", "target", "risk",
              "killzone", "swept", "n_swept", "sweep_idx", "mss_idx", "mss_kind", "fvg_idx", "fvg_top", "fvg_bottom",
              "target_name", "planned_rr", "bias_h4", "bias_d1"]
BIAS_RULES = {"h4": "4h", "d1": "1D"}


@dataclass
class Detections:
    """Detector output for one symbol/timeframe, so several setup variants can reuse it."""
    df: pd.DataFrame
    sweeps: pd.DataFrame
    structure: pd.DataFrame
    fvgs: pd.DataFrame
    killzone: np.ndarray
    atr: np.ndarray
    bias: dict = field(default_factory=dict)   # 'h4' / 'd1' -> int array (1, -1, 0)
    targets: pd.DataFrame | None = None        # name, side, price, active_idx, dead_idx
    # filled by detect(full=True), used by confluence.engine:
    swing_sweeps: pd.DataFrame | None = None   # sweeps of ordinary swing points
    zones: pd.DataFrame | None = None          # FVGs + every PD array kind (detectors.pd_arrays format)
    ctx: pd.DataFrame | None = None            # detectors.context.context_features
    sessions: pd.DataFrame | None = None       # killzone, silver_bullet, macro, weekday columns


def detect(
    df: pd.DataFrame,
    swing_n: int = 3,
    reclaim_bars: int = 1,
    eq_tolerance_atr: float = 0.1,
    min_fvg_atr: float = 0.2,
    displacement_atr: float = 1.0,
    include_swing_sweeps: bool = False,
    target_swing_n: int = 12,
    htf_swing_n: int = 2,
    full: bool = False,
) -> Detections:
    """Run every detector once. target_swing_n: bars each side for the major swings used as targets.
    full=True also runs swing-point sweeps, all PD arrays and context (needed by confluence.engine)."""
    swings = find_swings(df, swing_n, swing_n)
    levels = [key_levels(df), pool_levels(equal_levels(df, swings, tolerance_atr=eq_tolerance_atr))]
    if include_swing_sweeps:
        levels.append(swing_levels(swings))
    levels = [lv for lv in levels if len(lv)]
    sweeps = find_sweeps(df, pd.concat(levels, ignore_index=True), reclaim_bars) if levels else pd.DataFrame()
    target_src = levels[:2] + [swing_levels(find_swings(df, target_swing_n, target_swing_n))]
    target_src = [t[["name", "side", "price", "active_idx", "expire_idx"]] for t in target_src if len(t)]
    structure = market_structure(df, swings, displacement_atr=displacement_atr)
    fvgs = find_fvgs(df, min_size_atr=min_fvg_atr)
    sessions = add_session_columns(df)
    det = Detections(
        df=df,
        sweeps=sweeps,
        structure=structure,
        fvgs=fvgs,
        killzone=sessions["killzone"].to_numpy(),
        atr=atr(df).to_numpy(),
        bias={k: htf_bias(df, rule, htf_swing_n) for k, rule in BIAS_RULES.items()},
        targets=liquidity_targets(df, pd.concat(target_src, ignore_index=True)) if target_src else None,
    )
    if full:
        det.swing_sweeps = find_sweeps(df, swing_levels(swings), reclaim_bars)
        fv = fvgs.assign(kind="fvg", mid=fvgs["ce"], mid_idx=fvgs["ce_idx"])
        arrays = all_pd_arrays(df, swings, structure, fvgs)
        det.zones = pd.concat([fv[ZONE_COLS], arrays], ignore_index=True)
        det.ctx = context_features(df)
        det.sessions = sessions[["killzone", "silver_bullet", "macro", "weekday"]]
    return det


def sweep_mss_fvg(
    det: Detections,
    killzones: tuple[str, ...] | None = ("london", "ny_am", "ny_pm"),
    entry_at: str = "edge",
    rr: float = 2.0,
    stop_buffer_atr: float = 0.1,
    max_bars_to_mss: int = 24,
    fvg_window: int = 3,
    require_sweep: bool = True,
    require_displacement: bool = True,
    allow_bos: bool = False,
    bias: str | None = None,
    target: str = "rr",
    min_rr: float = 1.5,
    max_rr: float = 10.0,
) -> pd.DataFrame:
    """Return one row per setup (at most one per MSS).

    killzones: allowed sessions for the signal bar, None = any time.
    entry_at: 'edge' (first touch of the FVG) or 'ce' (its midpoint).
    require_sweep: False drops step 1 and puts the stop beyond the extreme of the last
        max_bars_to_mss bars. Only meant for measuring what the sweep adds.
    allow_bos: also accept a break in the existing trend direction (a sweep inside a trend
        produces a BOS, not an MSS).
    bias: None, 'h4', 'd1' or 'h4+d1' (both must agree). Only trades in the bias direction.
    target: 'rr' (entry +/- rr x risk) or 'liquidity' (nearest valid opposing liquidity between
        min_rr and max_rr; setups without one are dropped).
    """
    if entry_at not in ("edge", "ce"):
        raise ValueError("entry_at must be 'edge' or 'ce'")
    if target not in ("rr", "liquidity"):
        raise ValueError("target must be 'rr' or 'liquidity'")
    if bias is not None:
        keys = bias.split("+")
        if not all(k in det.bias for k in keys):
            raise ValueError(f"bias must be built from {list(det.bias)}, got {bias!r}")
        bias_arr = combine(*(det.bias[k] for k in keys))
    if target == "liquidity" and det.targets is None:
        raise ValueError("no liquidity targets in these detections")
    zeros = np.zeros(len(det.df), dtype=int)
    b_h4, b_d1 = det.bias.get("h4", zeros), det.bias.get("d1", zeros)
    df = det.df
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    n = len(df)
    sweeps = det.sweeps
    if len(sweeps):
        sweeps = sweeps[sweeps["outcome"] == "sweep"]
    rows = []

    mss = det.structure if allow_bos else det.structure[det.structure["kind"] == "MSS"]
    if require_displacement:
        mss = mss[mss["displacement"].astype(bool)]

    for direction in ("bull", "bear"):
        bull = direction == "bull"
        fv = det.fvgs[det.fvgs["direction"] == direction]
        f_start, f_formed, f_touched = (fv[c].to_numpy() for c in ("start_idx", "formed_idx", "touched_idx"))
        f_top, f_bottom, f_ce = (fv[c].to_numpy() for c in ("top", "bottom", "ce"))
        if target == "liquidity":
            tg = det.targets[det.targets["side"] == ("high" if bull else "low")]
            t_price, t_act, t_dead = (tg[c].to_numpy() for c in ("price", "active_idx", "dead_idx"))
            t_name = tg["name"].to_numpy()
        if len(sweeps):
            sw = sweeps[sweeps["direction"] == direction]
            s_taken, s_known, s_ext = (sw[c].to_numpy() for c in ("taken_idx", "known_idx", "extreme"))
            s_name = sw["name"].to_numpy()
        else:
            s_taken = s_known = np.array([], dtype=int)
            s_ext, s_name = np.array([]), np.array([])

        sel = mss[mss["direction"] == direction]
        for m, m_kind in zip(sel["idx"].to_numpy(), sel["kind"].to_numpy()):
            m = int(m)
            recent = np.flatnonzero((s_known <= m) & (s_known >= m - max_bars_to_mss))
            if require_sweep and recent.size == 0:
                continue

            for sig in range(m, min(n, m + fvg_window + 1)):  # first bar at which everything is in place
                if require_sweep:
                    # a sweep only counts while its extreme has not been exceeded
                    if bull:
                        ok = [i for i in recent if l[s_taken[i]:sig + 1].min() >= s_ext[i]]
                    else:
                        ok = [i for i in recent if h[s_taken[i]:sig + 1].max() <= s_ext[i]]
                    if not ok:
                        break
                    begin = int(min(s_taken[i] for i in ok))
                    names = sorted({str(s_name[i]) for i in ok})
                else:
                    begin, names = max(0, m - max_bars_to_mss), []

                seg = l[begin:sig + 1] if bull else h[begin:sig + 1]
                ext_idx = begin + int(seg.argmin() if bull else seg.argmax())
                extreme = float(seg.min() if bull else seg.max())

                cand = np.flatnonzero((f_start >= ext_idx) & (f_formed <= sig)
                                      & ((f_touched < 0) | (f_touched > sig)))
                if cand.size == 0:
                    continue
                if killzones is not None and det.killzone[sig] not in killzones:
                    break
                if bias is not None and bias_arr[sig] != (1 if bull else -1):
                    break
                k = cand[np.argmax(f_formed[cand])]  # most recent gap = nearest to price
                entry = f_ce[k] if entry_at == "ce" else (f_top[k] if bull else f_bottom[k])
                buffer = stop_buffer_atr * det.atr[sig]
                stop = extreme - buffer if bull else extreme + buffer
                risk = entry - stop if bull else stop - entry
                if risk <= 0:
                    break
                if target == "rr":
                    tp, tp_name = (entry + rr * risk if bull else entry - rr * risk), f"{rr:g}R"
                else:
                    reward = (t_price - entry) if bull else (entry - t_price)
                    ok_t = np.flatnonzero((t_act <= sig) & (t_dead > sig)
                                          & (reward >= min_rr * risk) & (reward <= max_rr * risk))
                    if ok_t.size == 0:
                        break
                    j = ok_t[np.argmin(reward[ok_t])]  # nearest liquidity = most likely to be reached
                    tp, tp_name = float(t_price[j]), str(t_name[j])
                rows.append((sig, df.index[sig], direction, entry, stop, tp, risk,
                             det.killzone[sig], "+".join(names), len(names),
                             begin if require_sweep else -1, m, m_kind, int(f_formed[k]), f_top[k], f_bottom[k],
                             tp_name, abs(tp - entry) / risk, int(b_h4[sig]), int(b_d1[sig])))
                break

    out = pd.DataFrame(rows, columns=SETUP_COLS)
    return out.sort_values("signal_idx").reset_index(drop=True)
