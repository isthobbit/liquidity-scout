"""Candlestick charts with the detector output drawn on top (plotly).

build_chart() is shared by scripts/plot_detectors.py (interactive HTML) and the alert scanner (PNG snapshots).
Every layer is a legend entry, so in HTML it can be shown / hidden with a click.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from .data.sessions import add_session_columns
from .detectors.context import context_features, session_opens, session_projections
from .detectors.fvg import find_fvgs
from .detectors.liquidity import equal_levels, find_sweeps, key_levels, pool_levels, swing_levels
from .detectors.pd_arrays import all_pd_arrays
from .detectors.structure import market_structure
from .detectors.swings import find_swings

NY = "America/New_York"
BULL, BEAR = "#26a69a", "#ef5350"
KZ = {"asia": ("Asia", "rgba(120,120,255,0.07)"), "london": ("London", "rgba(255,200,0,0.07)"),
      "ny_am": ("NY AM", "rgba(0,200,255,0.07)"), "london_close": ("London close", "rgba(255,120,0,0.05)"),
      "ny_pm": ("NY PM", "rgba(200,0,255,0.06)")}
LEVELS = {  # family -> (label, colour, dash, level names)
    "pd": ("PDH / PDL", "#ff9800", "solid", ("pdh", "pdl")),
    "pw": ("PWH / PWL", "#e040fb", "solid", ("pwh", "pwl")),
    "pm": ("Month / quarter H/L", "#ff5252", "solid", ("pmh", "pml", "pqh", "pql")),
    "asia": ("Asia high / low", "#8c9eff", "dash", ("asia_high", "asia_low")),
    "london": ("London high / low", "#ffd740", "dash", ("london_high", "london_low")),
    "midnight": ("Midnight open", "#9e9e9e", "dot", ("midnight_open",)),
}
ZONES = {  # kind -> (label, bull rgb, bear rgb)
    "fvg": ("FVG", "38,166,154", "239,83,80"),
    "ob": ("Order block", "33,150,243", "255,152,0"),
    "breaker": ("Breaker", "0,229,255", "255,64,129"),
    "mitigation": ("Mitigation block", "139,195,74", "255,138,128"),
    "ifvg": ("Inverse FVG", "105,240,174", "255,110,64"),
    "bpr": ("BPR", "255,235,59", "255,235,59"),
    "vi": ("Volume imbalance", "128,222,234", "248,187,208"),
    "rejection": ("Rejection block", "186,104,200", "186,104,200"),
    "ote": ("OTE 62-79%", "255,215,0", "255,215,0"),
    "unicorn": ("Unicorn", "224,64,251", "224,64,251"),
    "ndog": ("NDOG", "189,189,189", "189,189,189"),
    "nwog": ("NWOG", "255,255,255", "255,255,255"),
}
LAYERS = ("kz", "structure", "levels", "eq", "sweeps", "swings", "fvg", "dr", "ipda", "proj", "opens", "macros")
PROJ = {"cbdr": "#80cbc4", "flout": "#b39ddb", "asia": "#9fa8da"}


def boxes(x0s, x1s, bottoms, tops):
    """x/y lists for many rectangles in one filled trace (None separates them)."""
    xs, ys = [], []
    for a, b, lo, hi in zip(x0s, x1s, bottoms, tops):
        xs += [a, b, b, a, a, None]
        ys += [lo, lo, hi, hi, lo, None]
    return xs, ys


def segments(x0s, x1s, ys):
    xs, yy = [], []
    for a, b, y in zip(x0s, x1s, ys):
        xs += [a, b, None]
        yy += [y, y, None]
    return xs, yy


def gaps(times: pd.Series, bar: pd.Timedelta) -> list[dict]:
    """Hide stretches with no candles (weekends, holidays), so the forex week's Sunday 17:00 NY open shows."""
    wall = pd.Series(pd.DatetimeIndex(times).tz_localize(None))
    jumps = wall.diff() > 3 * bar
    return [dict(bounds=[(a + bar).strftime("%Y-%m-%d %H:%M:%S"), b.strftime("%Y-%m-%d %H:%M:%S")])
            for a, b in zip(wall.shift()[jumps], wall[jumps])]


def price_format(price: float) -> str:
    return ".5f" if price < 20 else (".3f" if price < 500 else ".2f")


def build_chart(
    df: pd.DataFrame,
    symbol: str,
    tf: str,
    bars: int = 300,
    layers: set[str] | None = None,
    show: set[str] | None = None,
    until: str = "touch",
    max_box: int = 120,
    swing_n: int = 3,
    min_fvg_atr: float = 0.3,
    eq_tol: float = 0.1,
    reclaim: int = 1,
    swing_sweeps: bool = False,
    marks: dict | None = None,
    title: str | None = None,
    height: int = 850,
    pad_bars: int = 0,
) -> go.Figure:
    """Chart the last `bars` candles of df (earlier rows give the detectors context).

    layers / show: what is visible at first (others stay in the legend). See LAYERS and ZONES.
    marks: optional trade plan to draw: {"time": signal bar (UTC), "direction": "bull"/"bear",
           "entry", "stop", "target", "label"}.
    pad_bars: empty bars of room right of the last candle (alerts use it so the newest candle is not on the edge).
    """
    layers = {"kz", "structure", "levels", "sweeps"} if layers is None else set(layers)
    show = {"ob", "breaker"} if show is None else set(show)
    if "fvg" in show:
        layers.add("fvg")
    bars = min(bars, len(df))
    swings = find_swings(df, swing_n, swing_n)
    fvgs = find_fvgs(df, min_size_atr=min_fvg_atr)
    struct = market_structure(df, swings)
    zones = all_pd_arrays(df, swings, struct, fvgs)
    levels = key_levels(df)
    pools = equal_levels(df, swings, tolerance_atr=eq_tol)
    sweep_src = [lv for lv in [levels, pool_levels(pools)] + ([swing_levels(swings)] if swing_sweeps else []) if len(lv)]
    sweeps = find_sweeps(df, pd.concat(sweep_src, ignore_index=True), reclaim_bars=reclaim) if sweep_src else None
    if sweeps is None or sweeps.empty:
        sweeps = pd.DataFrame(columns=["name", "period", "level", "taken_idx", "side", "outcome", "direction", "extreme"])

    first, last = len(df) - bars, len(df) - 1
    view = add_session_columns(df.iloc[first:])
    t = df.index.tz_convert(NY)
    lo, hi = view["low"].min(), view["high"].max()
    if marks:
        lo = min(lo, marks["stop"], marks["target"], marks["entry"])
        hi = max(hi, marks["stop"], marks["target"], marks["entry"])
        if marks.get("level") is not None:
            lo, hi = min(lo, marks["level"]), max(hi, marks["level"])
    pad = (hi - lo) * 0.04

    def vis(on):
        return True if on else "legendonly"

    fig = go.Figure()

    # killzones: one shaded trace per session, spanning the price range
    kz = view["killzone"]
    blocks = (kz != kz.shift()).cumsum()
    spans = {k: [] for k in KZ}
    for _, grp in view.groupby(blocks):
        name = grp["killzone"].iloc[0]
        if name in spans:
            spans[name].append((grp["ny_time"].iloc[0], grp["ny_time"].iloc[-1]))
    for k, (label, colour) in KZ.items():
        if spans[k]:
            xs, ys = boxes([a for a, _ in spans[k]], [b for _, b in spans[k]],
                           [lo - pad] * len(spans[k]), [hi + pad] * len(spans[k]))
            fig.add_trace(go.Scatter(x=xs, y=ys, fill="toself", fillcolor=colour, mode="none", name=label,
                                     legendgroup="kz", legendgrouptitle_text="Killzones",
                                     hoverinfo="name", visible=vis("kz" in layers)))

    fig.add_trace(go.Candlestick(x=view["ny_time"], open=view.open, high=view.high, low=view.low,
                                 close=view.close, name=symbol, increasing_line_color=BULL,
                                 decreasing_line_color=BEAR, increasing_fillcolor=BULL,
                                 decreasing_fillcolor=BEAR, line_width=1))

    # zones (FVG + PD arrays)
    fv = fvgs.assign(kind="fvg", mid=fvgs["ce"], mid_idx=fvgs["ce_idx"])
    all_zones = pd.concat([fv[zones.columns.intersection(fv.columns)], zones], ignore_index=True)
    all_zones = all_zones[(all_zones.formed_idx >= first) & (all_zones.formed_idx <= last)]
    stop_col = "touched_idx" if until == "touch" else "invalidated_idx"
    for kind, (label, bull_rgb, bear_rgb) in ZONES.items():
        on = kind in show or (kind == "fvg" and "fvg" in layers)
        for direction, rgb in (("bull", bull_rgb), ("bear", bear_rgb)):
            z = all_zones[(all_zones.kind == kind) & (all_zones.direction == direction)]
            if z.empty:
                continue
            start = z.start_idx.clip(lower=first).astype(int)
            stop = z[stop_col].where(z[stop_col] >= 0, last)
            stop = pd.concat([stop, z.formed_idx + 1], axis=1).max(axis=1)  # at least to the bar after it's known
            stop = pd.concat([stop, start + max_box, pd.Series(last, index=z.index)], axis=1).min(axis=1)
            xs, ys = boxes(t[start], t[stop.astype(int)], z.bottom, z.top)
            fig.add_trace(go.Scatter(
                x=xs, y=ys, fill="toself", fillcolor=f"rgba({rgb},0.25)", mode="lines",
                line=dict(color=f"rgba({rgb},0.8)", width=1), name=f"{label} {direction}",
                legendgroup=kind, legendgrouptitle_text="Zones" if kind == "fvg" else None,
                hoveron="fills", hoverinfo="name", visible=vis(on)))

    # structure
    st = struct[struct.idx >= first]
    for kind in ("BOS", "MSS"):
        for direction, colour in (("bull", BULL), ("bear", BEAR)):
            e = st[(st.kind == kind) & (st.direction == direction)]
            if e.empty:
                continue
            xs, ys = segments(t[e.swing_idx.clip(lower=first)], t[e.idx], e.level)
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=f"{kind} {direction}", legendgroup="structure",
                                     legendgrouptitle_text="Structure",
                                     line=dict(color=colour, width=1.5 if kind == "MSS" else 1,
                                               dash="solid" if kind == "MSS" else "dot"),
                                     hoverinfo="skip", visible=vis("structure" in layers)))
            fig.add_trace(go.Scatter(x=t[e.idx], y=e.level, mode="text", text=[kind] * len(e),
                                     textposition="top center" if direction == "bull" else "bottom center",
                                     textfont=dict(size=9, color=colour), legendgroup="structure",
                                     showlegend=False, hoverinfo="skip", visible=vis("structure" in layers)))

    # key levels: from when they are known until taken / expired
    taken = {(r.name, r.period, r.level): r.taken_idx for r in sweeps.itertuples()}
    for fam, (label, colour, dash, names) in LEVELS.items():
        lv = levels[levels.name.isin(names) & (levels.active_idx <= last)]
        x0s, x1s, ys, lx, ly, lt = [], [], [], [], [], []
        for r in lv.itertuples():
            stop = min(taken.get((r.name, r.period, r.price), last), r.expire_idx if r.expire_idx >= 0 else last)
            if stop < first:
                continue
            a = max(int(r.active_idx), first)
            x0s.append(t[a]); x1s.append(t[int(stop)]); ys.append(r.price)
            lx.append(t[a]); ly.append(r.price); lt.append(r.name.replace("_", " ").upper())
        if not ys:
            continue
        xs, yy = segments(x0s, x1s, ys)
        fig.add_trace(go.Scatter(x=xs, y=yy, mode="lines", name=label, legendgroup=f"lv_{fam}",
                                 legendgrouptitle_text="Levels" if fam == "pd" else None,
                                 line=dict(color=colour, width=1, dash=dash), hoverinfo="skip",
                                 visible=vis("levels" in layers)))
        fig.add_trace(go.Scatter(x=lx, y=ly, mode="text", text=lt, textposition="top right",
                                 textfont=dict(size=9, color=colour), legendgroup=f"lv_{fam}", showlegend=False,
                                 hoverinfo="skip", visible=vis("levels" in layers)))

    # equal highs / lows
    if len(pools):
        pl = pools.drop_duplicates("pool_id", keep="last")
        pl = pl[pl.member_idx.map(lambda m: m[-1] >= first)]
        if len(pl):
            xs, ys = segments(t[[max(m[0], first) for m in pl.member_idx]], t[[m[-1] for m in pl.member_idx]],
                              pl.price)
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name="Equal highs / lows", legendgroup="eq",
                                     line=dict(color="#18ffff", width=2), hoverinfo="skip",
                                     visible=vis("eq" in layers)))
            fig.add_trace(go.Scatter(x=t[[m[-1] for m in pl.member_idx]], y=pl.price, mode="text",
                                     text=[f"{n.upper()} x{k}" for n, k in zip(pl.name, pl.touches)],
                                     textposition=["top right" if s == "high" else "bottom right" for s in pl.side],
                                     textfont=dict(size=9, color="#18ffff"), legendgroup="eq", showlegend=False,
                                     hoverinfo="skip", visible=vis("eq" in layers)))

    # sweeps
    sv = sweeps[sweeps.taken_idx >= first].drop_duplicates(["taken_idx", "side", "outcome"])
    for outcome, sym, size in (("sweep", "x", 10), ("break", "circle-open", 7)):
        e = sv[sv.outcome == outcome]
        if e.empty:
            continue
        fig.add_trace(go.Scatter(
            x=t[e.taken_idx.astype(int)], y=e.extreme, mode="markers",
            name="Sweep (closed back)" if outcome == "sweep" else "Break (accepted)",
            legendgroup="sweeps", legendgrouptitle_text="Liquidity" if outcome == "sweep" else None,
            marker=dict(symbol=sym, size=size, color=[BEAR if d == "bear" else BULL for d in e.direction],
                        line=dict(width=1.5)),
            text=[f"{n} {o} at {lv:.5g}" for n, o, lv in zip(e.name, e.outcome, e.level)], hoverinfo="text",
            visible=vis("sweeps" in layers)))

    # context: dealing range, IPDA ranges (step lines over time)
    ctx = context_features(df).iloc[first:]
    xt = view["ny_time"]
    for col, label, colour, dash, layer in (
            ("dr_high", "Dealing range (H1) high", "#90a4ae", "solid", "dr"),
            ("dr_eq", "Dealing range equilibrium", "#90a4ae", "dot", "dr"),
            ("dr_low", "Dealing range (H1) low", "#90a4ae", "solid", "dr"),
            ("ipda20_high", "IPDA 20-day high", "#f48fb1", "dash", "ipda"),
            ("ipda20_low", "IPDA 20-day low", "#f48fb1", "dash", "ipda"),
            ("ipda60_high", "IPDA 60-day high", "#ce93d8", "dash", "ipda"),
            ("ipda60_low", "IPDA 60-day low", "#ce93d8", "dash", "ipda")):
        y = (ctx["dr_high"] + ctx["dr_low"]) / 2 if col == "dr_eq" else ctx[col]
        fig.add_trace(go.Scatter(x=xt, y=y, mode="lines", line=dict(color=colour, width=1, dash=dash, shape="hv"),
                                 name=label, legendgroup=layer,
                                 legendgrouptitle_text="Context" if col == "dr_high" else None, hoverinfo="name+y",
                                 visible=vis(layer in layers)))

    # projections and opens (lines from when known to end of their day)
    for table, kind in ((session_projections(df), "proj"), (session_opens(df), "opens")):
        if table.empty:
            continue
        table = table[(table.active_idx <= last) & ((table.expire_idx >= first) | (table.expire_idx < 0))]
        groups = table.groupby(table.name.str.split("_").str[0]) if kind == "proj" else table.groupby("name")
        for key, g in groups:
            x0s = t[g.active_idx.clip(lower=first)]
            x1s = t[g.expire_idx.where(g.expire_idx >= 0, last).clip(upper=last)]
            xs, ys = segments(x0s, x1s, g.price)
            colour = PROJ.get(key, "#bdbdbd")
            label = f"{key.upper()} range + SD" if kind == "proj" else key.replace("ny", "NY ").replace("_open", " open")
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=colour, width=1, dash="dot"),
                                     name=label, legendgroup=f"{kind}_{key}", hoverinfo="skip",
                                     visible=vis(kind in layers)))
            fig.add_trace(go.Scatter(x=list(x1s), y=g.price, mode="text",
                                     text=[n.split("_", 1)[1].upper() if kind == "proj" else "" for n in g.name],
                                     textposition="middle left", textfont=dict(size=8, color=colour),
                                     legendgroup=f"{kind}_{key}", showlegend=False, hoverinfo="skip",
                                     visible=vis(kind in layers)))

    # macros
    mac = view["macro"]
    mblocks = (mac != mac.shift()).cumsum()
    mspans = [(g["ny_time"].iloc[0], g["ny_time"].iloc[-1]) for _, g in view.groupby(mblocks) if g["macro"].iloc[0]]
    if mspans:
        xs, ys = boxes([a for a, _ in mspans], [b for _, b in mspans], [lo - pad] * len(mspans), [hi + pad] * len(mspans))
        fig.add_trace(go.Scatter(x=xs, y=ys, fill="toself", fillcolor="rgba(255,255,255,0.05)", mode="none",
                                 name="Macros", legendgroup="kz", hoverinfo="name", visible=vis("macros" in layers)))

    # swings
    sw = swings[swings.idx >= first]
    for kind, sym, colour in (("high", "triangle-down", BEAR), ("low", "triangle-up", BULL)):
        s = sw[sw.kind == kind]
        fig.add_trace(go.Scatter(x=t[s.idx], y=s.price, mode="markers", name=f"Swing {kind}s", legendgroup="swings",
                                 marker=dict(symbol=sym, size=6, color=colour), hoverinfo="skip",
                                 visible=vis("swings" in layers)))

    x_end = view["ny_time"].iloc[-1]
    bar = pd.Series(df.index[-50:]).diff().median() if len(df) > 2 else pd.Timedelta("5min")
    x_end = x_end + bar * max(pad_bars, max(10, bars // 8) if marks else 0)  # room on the right
    if marks:
        x0 = pd.Timestamp(marks["time"]).tz_convert(NY)
        for key, colour, dash in (("entry", "#ffffff", "solid"), ("stop", BEAR, "dash"), ("target", BULL, "dash")):
            y = marks[key]
            fig.add_trace(go.Scatter(x=[x0, x_end], y=[y, y], mode="lines+text", name=f"Plan {key}",
                                     legendgroup="plan", legendgrouptitle_text="Plan" if key == "entry" else None,
                                     line=dict(color=colour, width=2, dash=dash),
                                     text=["", f"{key} {y:{price_format(hi)}}"], textposition="top left",
                                     textfont=dict(size=11, color=colour), hoverinfo="name+y"))
        if marks.get("level") is not None:  # the broken level of an SBR / RBS
            xl = max(pd.Timestamp(marks["level_from"]).tz_convert(NY), view["ny_time"].iloc[0])
            fig.add_trace(go.Scatter(x=[xl, x_end], y=[marks["level"]] * 2, mode="lines+text",
                                     name="Broken level", legendgroup="plan",
                                     line=dict(color="#ffd740", width=2, dash="dot"),
                                     text=[f"{marks.get('level_label', '')} {marks['level']:{price_format(hi)}}", ""],
                                     textposition="top right", textfont=dict(size=11, color="#ffd740"),
                                     hoverinfo="name+y"))
        fig.add_trace(go.Scatter(x=[x0], y=[marks["entry"]], mode="markers", showlegend=False, hoverinfo="skip",
                                 marker=dict(symbol="triangle-up" if marks["direction"] == "bull" else "triangle-down",
                                             size=14, color=BULL if marks["direction"] == "bull" else BEAR,
                                             line=dict(color="white", width=1))))

    fig.update_layout(
        title=title or f"{symbol} {tf}, New York time  ·  click legend entries to show / hide",
        template="plotly_dark", height=height, hovermode="closest", xaxis_rangeslider_visible=False,
        plot_bgcolor="#131722", paper_bgcolor="#131722", legend=dict(groupclick="toggleitem", font=dict(size=11)),
        xaxis=dict(range=[view["ny_time"].iloc[0], x_end], showgrid=False, rangebreaks=gaps(view["ny_time"], bar)),
        yaxis=dict(range=[lo - pad, hi + pad], gridcolor="rgba(255,255,255,0.06)", side="right",
                   tickformat=price_format(hi)),
        margin=dict(l=20, r=60, t=50, b=30))
    return fig


def save_png(fig: go.Figure, path: Path, width: int = 1400, height: int = 800, legend: bool = False) -> Path:
    """Static snapshot (needs the kaleido package). Legend hidden by default: it is not clickable in a PNG."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig = go.Figure(fig).update_layout(showlegend=legend, height=height)
    fig.write_image(path, width=width, height=height, scale=1)
    return path
