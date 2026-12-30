"""Liquidity: key levels, equal highs/lows, and sweeps of them.

Every liquidity level is described by the same columns, so the sweep detector can treat a
previous-day high, an Asian-range low, a swing point or a pool of equal highs the same way:

  name        pdh, pdl, pwh, pwl, pmh, pml (month), pqh, pql (quarter), asia_high, asia_low, london_high, london_low, midnight_open,
              swing_high, swing_low, eqh, eql
  side        'high' (buy-side liquidity above), 'low' (sell-side below), 'open' (reference price only)
  price       the level
  source_idx  bar where the level was printed
  active_idx  first bar allowed to sweep it (the level is known at the close of active_idx - 1)
  expire_idx  last bar the level is still relevant, -1 = until the end of the data
  period      label of the day / week / session the level comes from ('' for swings and pools)

A level is "taken" by the first bar that trades beyond it. If a candle closes back on the original
side within `reclaim_bars` bars, that is a **sweep**. If not, it is a **break** (price accepted beyond the level).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.sessions import add_session_columns
from .common import atr, first_true

LEVEL_COLS = ["name", "side", "price", "source_idx", "active_idx", "expire_idx", "period"]
SESSION_RANGES = ("asia", "london")


# ---------------------------------------------------------------- key levels (time-based)

def _group_extremes(df: pd.DataFrame, labels: np.ndarray, mask: np.ndarray) -> pd.DataFrame:
    """Per label: first/last bar position, and position of the highest high / lowest low."""
    frame = pd.DataFrame({"label": labels, "pos": np.arange(len(df)),
                          "high": df["high"].to_numpy(), "low": df["low"].to_numpy()})
    frame = frame[mask]  # index stays = bar position, so idxmax/idxmin return positions
    g = frame.groupby("label", sort=True)
    out = pd.DataFrame({
        "first": g["pos"].min(),
        "last": g["pos"].max(),
        "hi_pos": g["high"].idxmax(),
        "lo_pos": g["low"].idxmin(),
    })
    return out.sort_values("first")


def _expire_after(last_positions: np.ndarray, k: int, lookback: int) -> int:
    """Last bar of the period `lookback` periods after period k, or -1 if the data ends first."""
    j = k + lookback
    return int(last_positions[j]) if j < len(last_positions) else -1


def key_levels(df: pd.DataFrame, lookback: int = 3, session_lookback: int = 1) -> pd.DataFrame:
    """Previous day / week / month / quarter highs and lows, Asian and London ranges, and the midnight open.

    lookback: a day/week level stays active for this many following days/weeks (sources: "up to 3").
    session_lookback: a session range stays active until the end of this many trading days
                      (1 = the rest of the day it formed on).
    Periods are skipped if they contain the first bar of the data (may be partial) or if no bar
    follows them yet (still forming).
    """
    s = add_session_columns(df)
    n = len(df)
    h, l, o = (df[k].to_numpy() for k in ("high", "low", "open"))
    all_bars = np.ones(n, dtype=bool)
    tday = s["trading_day"]
    day_labels = tday.dt.strftime("%Y-%m-%d").to_numpy()
    week_labels = tday.dt.to_period("W").astype(str).to_numpy()

    rows = []

    def emit(ext: pd.DataFrame, hi_name: str, lo_name: str, expire_of):
        last = ext["last"].to_numpy()
        for k, (label, r) in enumerate(ext.iterrows()):
            if r["first"] == 0 or r["last"] + 1 >= n:
                continue
            exp = expire_of(k, last, label)
            act = int(r["last"]) + 1
            rows.append((hi_name, "high", h[int(r.hi_pos)], int(r.hi_pos), act, exp, label))
            rows.append((lo_name, "low", l[int(r.lo_pos)], int(r.lo_pos), act, exp, label))

    days = _group_extremes(df, day_labels, all_bars)
    emit(days, "pdh", "pdl", lambda k, last, _: _expire_after(last, k, lookback))
    weeks = _group_extremes(df, week_labels, all_bars)
    emit(weeks, "pwh", "pwl", lambda k, last, _: _expire_after(last, k, lookback))
    for freq, hi_name, lo_name in (("M", "pmh", "pml"), ("Q", "pqh", "pql")):
        labels = tday.dt.to_period(freq).astype(str).to_numpy()
        emit(_group_extremes(df, labels, all_bars), hi_name, lo_name,
             lambda k, last, _: _expire_after(last, k, lookback))

    day_order = list(days.index)
    day_last = dict(zip(day_order, days["last"]))
    day_pos = {d: i for i, d in enumerate(day_order)}

    def session_expire(_k, _last, label):
        if label not in day_last:
            return -1
        j = day_pos[label] + session_lookback - 1
        return int(day_last[day_order[j]]) if j < len(day_order) else -1

    kz = s["killzone"].to_numpy()
    for sess in SESSION_RANGES:
        mask = kz == sess
        if mask.any():
            emit(_group_extremes(df, day_labels, mask), f"{sess}_high", f"{sess}_low", session_expire)

    # midnight open: first bar of each trading day at or after 00:00 NY
    ny = s["ny_time"]
    after_midnight = (ny.dt.tz_localize(None).dt.normalize() == tday).to_numpy()
    first_pos = pd.Series(np.arange(n))[after_midnight].groupby(day_labels[after_midnight]).min()
    for label, pos in first_pos.items():
        if pos == 0:
            continue
        rows.append(("midnight_open", "open", o[pos], int(pos), int(pos), session_expire(0, None, label), label))

    out = pd.DataFrame(rows, columns=LEVEL_COLS)
    return out.sort_values(["active_idx", "name"]).reset_index(drop=True)


# ---------------------------------------------------------------- equal highs / lows

def equal_levels(
    df: pd.DataFrame,
    swings: pd.DataFrame,
    tolerance_atr: float = 0.1,
    min_bars_apart: int = 3,
    max_bars_apart: int | None = None,
    atr_period: int = 14,
) -> pd.DataFrame:
    """Relative equal highs (EQH) / lows (EQL): pools of resting stops.

    Two swing highs are "equal" if their prices are within tolerance_atr x ATR of each other,
    they are at least min_bars_apart bars apart, and no high in between went more than the
    tolerance above them. More swings that line up later join the pool.

    One row per pool *state*: when a third swing joins, a new row is emitted with the updated
    level and touch count, and the previous row expires. That way every row only contains what
    was known at its formed_idx. Rows of the same pool share pool_id.
    Level = highest high of the members for EQH (stops sit above all of them), lowest low for EQL.
    """
    a = atr(df, atr_period).to_numpy()
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    rows = []
    pool_id = 0

    for kind in ("high", "low"):
        sign = 1.0 if kind == "high" else -1.0
        ext = h * sign if kind == "high" else l * sign  # work in "higher = further out" space
        sw = swings[swings["kind"] == kind].sort_values("idx")
        # candidates, as parallel arrays: level, index of last member, furthest price seen since then, id
        lev = np.empty(0)
        last = np.empty(0, dtype=int)
        seen = np.empty(0)
        cid = np.empty(0, dtype=int)
        members: dict[int, list[int]] = {}
        pools: dict[int, int] = {}  # candidate id -> pool_id, once it has 2+ members
        prev_j = 0
        next_id = 0
        for j, price, confirmed in zip(sw["idx"].to_numpy(), sw["price"].to_numpy(), sw["confirmed_idx"].to_numpy()):
            j, p = int(j), float(price) * sign
            tol = tolerance_atr * a[j]
            if lev.size:
                # furthest price between the previous swing and this one, for every candidate at once;
                # a candidate whose last member is newer than prev_j only sees bars after that member
                seg_max = ext[prev_j:j].max() if j > prev_j else -np.inf
                fresh = last >= prev_j
                if fresh.any():
                    for k in np.flatnonzero(fresh):
                        s = ext[last[k] + 1:j]
                        seen[k] = s.max() if s.size else -np.inf
                seen = np.where(fresh, seen, np.maximum(seen, seg_max))
                keep = seen <= lev + tol  # drop candidates that price traded clearly through
                lev, last, seen, cid = lev[keep], last[keep], seen[keep], cid[keep]
            prev_j = j

            gap = j - last
            ok = (gap >= min_bars_apart) & (np.abs(p - lev) <= tol)
            if max_bars_apart is not None:
                ok &= gap <= max_bars_apart
            if not ok.any():
                lev, last, seen, cid = (np.append(lev, p), np.append(last, j),
                                        np.append(seen, -np.inf), np.append(cid, next_id))
                members[next_id] = [j]
                next_id += 1
                continue

            cand = np.flatnonzero(ok)
            k = cand[np.argmin(np.abs(p - lev[cand]))]
            c = int(cid[k])
            members[c].append(j)
            lev[k] = max(lev[k], p)
            last[k] = j
            seen[k] = -np.inf
            if c not in pools:
                pools[c] = pool_id
                pool_id += 1
            rows.append({
                "pool_id": pools[c], "name": "eqh" if kind == "high" else "eql", "side": kind,
                "price": lev[k] * sign, "touches": len(members[c]),
                "member_idx": list(members[c]), "first_idx": members[c][0],
                "formed_idx": int(confirmed),
            })

    cols = ["pool_id", "name", "side", "price", "touches", "member_idx", "first_idx", "formed_idx", "expire_idx"]
    if not rows:
        return pd.DataFrame(columns=cols)
    out = pd.DataFrame(rows).sort_values(["pool_id", "formed_idx"]).reset_index(drop=True)
    nxt = out.groupby("pool_id")["formed_idx"].shift(-1)
    out["expire_idx"] = nxt.fillna(-1).astype(int)
    return out[cols].sort_values("formed_idx").reset_index(drop=True)


# ---------------------------------------------------------------- converters

def swing_levels(swings: pd.DataFrame) -> pd.DataFrame:
    """Every confirmed swing high/low as a liquidity level."""
    return pd.DataFrame({
        "name": "swing_" + swings["kind"],
        "side": swings["kind"],
        "price": swings["price"],
        "source_idx": swings["idx"],
        "active_idx": swings["confirmed_idx"] + 1,
        "expire_idx": -1,
        "period": "",
    })[LEVEL_COLS].reset_index(drop=True)


def pool_levels(pools: pd.DataFrame) -> pd.DataFrame:
    """Equal-high/low pools as liquidity levels (keeps pool_id and touches)."""
    out = pd.DataFrame({
        "name": pools["name"], "side": pools["side"], "price": pools["price"],
        "source_idx": pools["first_idx"], "active_idx": pools["formed_idx"] + 1,
        "expire_idx": pools["expire_idx"], "period": "",
        "pool_id": pools["pool_id"], "touches": pools["touches"],
    })
    return out.reset_index(drop=True)


# ---------------------------------------------------------------- sweeps

def find_sweeps(
    df: pd.DataFrame,
    levels: pd.DataFrame,
    reclaim_bars: int = 1,
    max_lookahead: int = 5000,
    atr_period: int = 14,
) -> pd.DataFrame:
    """For each level, find the first bar that trades beyond it and classify the result.

    reclaim_bars: how many bars (including the one that took the level) price has to close back
                  on the original side. 1 = the same candle must close back (a pure wick sweep).

    Output columns:
      taken_idx    bar that first traded beyond the level
      outcome      'sweep' (closed back), 'break' (did not), 'pending' (data ended inside the window)
      reclaim_idx  bar that closed back, -1 if not a sweep
      known_idx    bar at whose close the outcome is known (use only after this bar in backtests)
      direction    the reversal a sweep implies: high side swept -> 'bear', low side -> 'bull'
      extreme      furthest price reached beyond the level until known_idx (stop goes beyond this)
      depth_atr    (extreme - level) in ATRs
      age_bars     taken_idx - source_idx
    Levels with side 'open' are skipped. Extra columns on `levels` (pool_id, touches, ...) are kept.
    """
    h, l, c = (df[k].to_numpy() for k in ("high", "low", "close"))
    a = atr(df, atr_period).to_numpy()
    n = len(df)
    extra = [col for col in levels.columns if col not in LEVEL_COLS]
    rows = []

    for lv in levels.to_dict("records"):
        side = lv["side"]
        if side not in ("high", "low"):
            continue
        start = int(lv["active_idx"])
        if start >= n:
            continue
        end = min(n, start + max_lookahead)
        if lv["expire_idx"] >= 0:
            end = min(end, int(lv["expire_idx"]) + 1)
        if end <= start:
            continue
        price = lv["price"]
        hit = first_true(h[start:end] > price) if side == "high" else first_true(l[start:end] < price)
        if hit < 0:
            continue
        k = start + hit

        w_end = min(n, k + reclaim_bars)
        closes = c[k:w_end]
        back = first_true(closes < price) if side == "high" else first_true(closes > price)
        if back >= 0:
            outcome, reclaim, known = "sweep", k + back, k + back
        elif w_end - k < reclaim_bars:
            outcome, reclaim, known = "pending", -1, n - 1
        else:
            outcome, reclaim, known = "break", -1, w_end - 1

        if side == "high":
            extreme = h[k:known + 1].max()
            depth = extreme - price
        else:
            extreme = l[k:known + 1].min()
            depth = price - extreme
        row = {
            "name": lv["name"], "side": side, "level": price, "period": lv["period"],
            "source_idx": int(lv["source_idx"]), "taken_idx": k, "outcome": outcome,
            "reclaim_idx": reclaim, "known_idx": known,
            "direction": "bear" if side == "high" else "bull",
            "extreme": extreme, "depth_atr": depth / a[k] if a[k] > 0 else np.nan,
            "age_bars": k - int(lv["source_idx"]),
        }
        row.update({col: lv[col] for col in extra})
        rows.append(row)

    cols = ["name", "side", "level", "period", "source_idx", "taken_idx", "outcome", "reclaim_idx",
            "known_idx", "direction", "extreme", "depth_atr", "age_bars"] + extra
    out = pd.DataFrame(rows, columns=cols)
    for col in ("taken", "reclaim", "known"):
        out[f"{col}_time"] = [df.index[i] if i >= 0 else pd.NaT for i in out[f"{col}_idx"]]
    return out.sort_values("taken_idx").reset_index(drop=True)


# ---------------------------------------------------------------- SBR / RBS (polarity flips)

FLIP_COLS = ["name", "side", "level", "period", "break_idx", "away_idx", "touch_idx", "signal_idx",
             "direction", "kind", "extreme"]


def level_flips(
    df: pd.DataFrame,
    sweeps: pd.DataFrame,
    max_bars: int = 48,
    min_away_atr: float = 0.5,
    tolerance_atr: float = 0.1,
    confirm_bars: int = 3,
    atr_period: int = 14,
) -> pd.DataFrame:
    """Broken levels that price comes back to and rejects from the other side.

    RBS (resistance becomes support), bullish: a high-side level with outcome 'break' in `sweeps`
    (price closed above it and stayed), then
      1. price moves at least min_away_atr ATRs above the level (so the return is a real retest),
      2. within max_bars of the break, a low comes back to within tolerance_atr of the level (the touch),
      3. within confirm_bars of the touch, a candle closes back above the level -> signal at that close.
    Any close more than tolerance_atr back below the level before the signal cancels it (the break failed).
    SBR (support becomes resistance), bearish: the mirror image on low-side levels.
    Only the first retest of each break counts. ATR is taken at the break bar.

    extreme: the furthest price reached into the level from the touch to the signal (the stop goes beyond it).
    Everything is known at the close of signal_idx.
    """
    cols = FLIP_COLS
    if sweeps is None or sweeps.empty:
        return pd.DataFrame(columns=cols)
    brk = sweeps[sweeps["outcome"] == "break"]
    if brk.empty:
        return pd.DataFrame(columns=cols)
    h, l, c = (df[k].to_numpy() for k in ("high", "low", "close"))
    a = atr(df, atr_period).to_numpy()
    n = len(df)
    rows = []
    for b in brk.itertuples():
        k, L = int(b.known_idx), float(b.level)
        if not a[k] > 0:
            continue
        up = b.side == "high"  # a broken high -> RBS (bullish)
        s = 1 if up else -1
        away_d, tol = min_away_atr * a[k], tolerance_atr * a[k]
        away = touch = -1
        for j in range(k, min(n, k + max_bars + 1)):
            if j > k and (c[j] - L) * s < -tol:
                break  # closed back through: failed break
            if away < 0:
                if ((h[j] - L) if up else (L - l[j])) >= away_d:
                    away = j
                continue
            if touch < 0:
                if ((l[j] - L) if up else (L - h[j])) <= tol:
                    touch = j
                else:
                    continue
            if j - touch >= confirm_bars:
                break
            if (c[j] - L) * s > 0:
                seg = l[touch:j + 1] if up else h[touch:j + 1]
                rows.append((b.name, b.side, L, b.period, k, away, touch, j, "bull" if up else "bear",
                             "RBS" if up else "SBR", float(seg.min() if up else seg.max())))
                break
    return pd.DataFrame(rows, columns=cols).sort_values("signal_idx", kind="stable").reset_index(drop=True)


# ---------------------------------------------------------------- target windows

def liquidity_targets(df: pd.DataFrame, levels: pd.DataFrame, max_lookahead: int = 5000) -> pd.DataFrame:
    """Levels with the window in which they are a valid target: active_idx <= bar < dead_idx.

    dead_idx = first bar that trades through the level, or the bar after it expires.
    Levels not reached within max_lookahead bars are treated as stale after that.
    """
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    n = len(df)
    lv = levels[levels["side"].isin(["high", "low"])]
    dead = np.empty(len(lv), dtype=int)
    for k, (side, price, act, exp) in enumerate(lv[["side", "price", "active_idx", "expire_idx"]].itertuples(index=False)):
        act = int(act)
        end = min(n, act + max_lookahead)
        if exp >= 0:
            end = min(end, int(exp) + 1)
        hit = first_true(h[act:end] > price) if side == "high" else first_true(l[act:end] < price)
        dead[k] = act + hit if hit >= 0 else end
    out = lv[["name", "side", "price", "active_idx"]].reset_index(drop=True)
    out["dead_idx"] = dead
    return out[out["dead_idx"] > out["active_idx"]].reset_index(drop=True)
