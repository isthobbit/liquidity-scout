# ICT Analyzer — Build Plan

Goal: a tool that scans forex pairs and metals (XAUUSD, EURGBP, EURUSD, GBPUSD, ...),
detects ICT / Smart Money setups, scores how many concepts line up (confluence),
and sends buy/sell setups with entry, stop and targets.

Ground rule: **no combination of concepts is assumed to be profitable until the backtester
shows it on data it wasn't tuned on.** The app's real value is turning a discretionary
method into precise rules and measuring which combinations actually work, per pair and per session.

---

## 1. Architecture

```
 Price data (MT5 / OANDA)            
        │  candles M1 → D1           
        ▼                            
 [data]        store as parquet, resample timeframes, session tagging (NY time)
        │
        ▼
 [detectors]   one module per ICT concept → outputs zones / events with timestamps
        │
        ▼
 [confluence]  combine detector outputs into setups, score each one
        │
        ├──► [backtest]  replay history, simulate fills, spread, slippage → stats per setup type
        │
        ▼
 [signals]     live setups that pass the score threshold → entry / SL / TP1 / TP2
        │
        ▼
 [delivery]    Telegram bot first → web dashboard with chart overlays later
```

Stack: Python (pandas/numpy) for the engine. Telegram bot for alerts. Later a web dashboard
(FastAPI + TradingView Lightweight Charts), which also works on a phone as a PWA, so a native
mobile app isn't needed.

## 2. Detectors (the ICT concepts to codify)

Each one needs an exact, testable definition written in `docs/strategy-rules.md` before coding.
Use the PDFs in `../` (the Forex folder) as the source.

| Group | Concept | Output |
|---|---|---|
| Structure | Swing highs/lows (fractal, N-bar) | swing points |
| | BOS, MSS / CHoCH (with displacement) | structure events + direction |
| | Dealing range, premium / discount (50%) | range + equilibrium |
| Liquidity | Equal highs / lows, BSL / SSL | liquidity pools |
| | PDH/PDL, PWH/PWL, Asian range, London H/L, midnight open | key levels |
| | Liquidity sweep / raid (wick through + close back) | sweep events |
| | IRL → ERL draw on liquidity | target levels |
| PD arrays | Fair value gap (FVG), inverse FVG, BPR | gap zones |
| | Order block, breaker block, mitigation block | zones |
| | Unicorn (breaker + FVG overlap) | zone |
| | OTE (62–79% fib of the displacement leg) | entry zone |
| Time | Killzones: Asia, London, NY AM, NY PM | session tag |
| | Silver Bullet windows (3–4, 10–11, 14–15 NY) | time filter |
| | Power of 3 / AMD on daily and session | phase label |
| Intermarket | SMT divergence (EURUSD vs GBPUSD, XAUUSD vs XAGUSD, vs DXY) | divergence events |
| Patterns | Turtle Soup (false breakout of prior high/low) | reversal event |
| | MMXM (market maker buy/sell model) | model stage |
| Bias | HTF bias from D1/H4 structure + draw on liquidity | bullish / bearish / neutral |

## 3. Confluence engine

A setup = **bias + liquidity event + PD array entry + time filter**, e.g.
"D1 bullish → SSL swept in London killzone → MSS on M5 with displacement → entry at FVG inside OTE in discount".

Scoring, in stages:
1. **Rule-based start:** a checklist of required items plus optional bonus items. Simple and explainable.
2. **Measured weights:** backtest each concept on its own and in combinations; weight by measured
   expectancy (average R per trade), not by how good it sounds.
3. **Combination search:** test combinations of 2–5 concepts per pair/session using walk-forward
   (tune on period A, test on unseen period B, roll forward). Keep only combos that hold up out of sample.
4. **Optional ML ranking (later):** gradient boosting on detector features to rank setups.
   Only if stages 1–3 have produced enough trades to learn from.

Avoiding fooling yourself: with many combinations, some will look great by chance. Require a minimum
trade count (e.g. 100+), out-of-sample confirmation, and realistic spread (gold spreads widen a lot at
rollover and news).

### 3a. Model library + context selection ("the model that fits the situation")

There is no single fixed model. Each ICT model is coded as its own **setup template**, all built from the
same detectors, and the system learns which template works in which conditions:

| Template | Core sequence |
|---|---|
| Silver Bullet | inside SB window → liquidity taken → FVG in direction of draw → target nearest liquidity |
| 2022 model | HTF bias → sweep of session/old high-low → MSS with displacement → FVG entry → ERL target |
| Judas swing / PO3 | false move from midnight/session open against bias → reversal → continuation |
| Unicorn | breaker block overlapping an FVG after a sweep |
| Turtle Soup | false break of prior day/week/session high-low → reclaim → reversal |
| OTE continuation | trending HTF → retrace into 62–79% of the displacement leg in discount/premium |
| SMT reversal | correlated pair fails to confirm a new high/low at a key level → MSS |
| MMXM | full market maker buy/sell model stages on HTF |

**Context** is described by a few measurable features at signal time: session/killzone, HTF trend vs range
(structure + ATR), volatility regime, distance to HTF liquidity, day of week, news proximity.

The backtester records every template trigger with its context. Results are then grouped by
template × pair × context, so the scanner can say e.g. "on XAUUSD in NY AM with HTF trending, OTE continuation
has the best measured expectancy; Turtle Soup has been negative here". When several templates trigger at once,
the one with the best out-of-sample record in the current context wins, and agreement between templates raises the score.

## 4. Signal output

Each alert contains: pair, direction, timeframe, entry zone, stop (beyond the sweep / OB),
TP1 (internal liquidity), TP2 (external liquidity), R:R, score, which concepts fired,
historical win rate and expectancy for that setup type, and a chart snapshot.
Optional filter: skip setups near high-impact news (economic calendar feed).

## 5. Phases

| Phase | Deliverable | Done when |
|---|---|---|
| 0. Rules | `strategy-rules.md` with exact definitions for each concept | every concept has a yes/no test |
| 1. Data | MT5 download of M1–D1 for chosen pairs, 2+ years, stored as parquet | data loads and resamples |
| 2. Core detectors | swings, BOS/MSS, FVG, OB, liquidity pools, sweeps, killzones | drawn correctly on a Plotly chart you check by eye |
| 3. Backtester | trade simulator with spread/slippage, R-based stats | reproduces a handful of hand-checked trades |
| 4. Advanced detectors | OTE, breaker, unicorn, SMT, turtle soup, PO3, silver bullet | same as phase 2 |
| 5. Confluence + search | scoring + walk-forward combo search | report of best combos per pair/session |
| 6. Live alerts | scanner on a schedule + Telegram bot | alerts arrive on demo, logged for comparison |
| 7. Forward test | 1–3 months on demo, compare live vs backtest | results within reason of backtest |
| 8. Dashboard | web UI with chart overlays, journal, stats | usable on desktop + phone |
| 9. (Optional) | auto-execution on MT5 demo, then small live size | only after phase 7 holds up |

## 6. Folder layout

```
ict-analyzer/
  docs/            PLAN.md, strategy-rules.md
  data/raw         downloaded candles (not committed)
  data/processed   resampled / feature data
  notebooks/       exploration, visual checks of detectors
  src/ict_analyzer/
    data/          loaders (MT5), resampling, session tagging
    detectors/     one file per concept
    confluence/    setup builder + scoring
    backtest/      simulator + metrics + walk-forward
    signals/       live scanner
    delivery/      telegram bot, later web API
  tests/
  reference/       notes / extracts from the ICT PDFs
```

## 7. Decisions

- Data source: **MT5** (already in use).
- Starting pairs: **XAUUSD, EURUSD, GBPUSD** (EURUSD/GBPUSD give an SMT pair).
- Model: **no fixed model**; model library + context selection (section 3a).
- Timeframes: M1/M5 entries, M15/H1 structure, H4/D1 bias.

## 8. Progress

- [x] Project scaffold, plan
- [x] MT5 loader (`src/ict_analyzer/data/mt5_loader.py`) + `scripts/download.py`
- [x] Session tagging + resampling aligned to 17:00 NY (`data/sessions.py`)
- [x] Detectors: swings, FVG (with touch / CE / invalidation), BOS / MSS with displacement
- [x] Chart check: `scripts/plot_detectors.py`
- [x] Liquidity (`detectors/liquidity.py`): PDH/PDL, PWH/PWL, Asian/London ranges, midnight open,
      equal highs/lows, sweeps vs breaks; drawn by `plot_detectors.py`
- [ ] Check liquidity detectors by eye on real MT5 data
- [x] First setup: sweep -> MSS -> FVG in a killzone (`confluence/setups.py`)
- [x] Basic backtester (`backtest/simulator.py`, `backtest/metrics.py`) + `scripts/backtest.py`,
      with a 70/30 train/holdout split. Built before the remaining detectors so each new one can be measured
- [x] Baseline run 2026-12-28 (train only; spreads 0.30 / 0.0001 / 0.00012): 10-14 trades per pair, no edge.
      Larger variants: gold ~0R, EURUSD -0.2R, GBPUSD -0.3 to -0.45R per trade (clearly negative)
- [x] More history: Max bars = Unlimited, `download.py --full --years 8`. Broker has M5 from 2019, but with a
      hole Dec 2019 - Mar 2020, so backtests start 2020-04-01 (train ~Apr 2020 - Dec 2024, holdout after)
- [x] HTF bias filter (`detectors/bias.py`, H4 / D1 / both), liquidity targets, MSS-or-BOS option
- [x] Run 2026-12-28 on 4.7 years train: baseline ~85-100 trades per pair; gold -0.19R, EURUSD/GBPUSD +0.03R.
      No variant is positive beyond luck. Consistent on all 3 pairs: requiring a sweep helps, swing-point
      sweeps hurt, FVG edge beats CE, liquidity targets slightly better than 2R. Bias: mixed, cuts trades by 50-75%
- [x] Pooled + walk-forward (`backtest/walkforward.py`, `scripts/research.py`), 2026-12-28, train period only.
      16 settings (bias x target x MSS/BOS), 3 pairs pooled. Best in-sample: bias H4+D1, 2R, MSS/BOS +0.14R (103 trades).
      Walk-forward (pick on earlier years, trade 2022/2023/2024): -0.09R on 68 trades vs baseline -0.11R.
      Spread costs ~7-8% of risk (~0.06R/trade); without any costs the baseline is still ~0R.
      Conclusion: this template as defined has no edge that survives out of sample.
- [ ] Check detectors by eye against the user's own chart reading (definitions may differ from how they trade it)
- [x] Full ICT catalog from PDFs + online sources: `docs/ict-catalog.md` (concepts, models, build order)
- [x] Catalog step 1: PD arrays (`detectors/pd_arrays.py`): OB + mean threshold, breaker, mitigation, IFVG, BPR,
      volume imbalance, rejection block, OTE, NDOG/NWOG; on the chart via `plot_detectors.py --show`
- [ ] Check PD arrays by eye (output/*_ob-breaker-mitigation-ote.html)
- [x] Catalog step 2 (`detectors/context.py`): H1 dealing range + premium/discount, IPDA 20/40/60, daily candle
      bias, draw on liquidity, CBDR / flout / Asia SD projections, 08:30 / 09:30 opens; sessions: macros,
      London close, weekday; key levels: month / quarter. `research.py --context` splits trades by them.
      First look (sweep+MSS/BOS+FVG, 406 trades pooled): no split beats luck. IPDA-20 discount longs /
      premium shorts +0.07R vs -0.12R against; trading toward the nearer liquidity was WORSE (-0.15R vs +0.10R)
- [x] Catalog step 3: setup engine (`confluence/engine.py`, reproduces the original setup exactly) + 10 models
      (`confluence/models.py`), market orders in the simulator, `scripts/model_library.py` (cached detections).
      Run 2026-12-28, train only, pooled 3 pairs, 34 model x variant combinations:
      - losing beyond luck on every pair: Silver Bullet (-0.17R), Turtle Soup (-0.20 to -0.35R), OTE (-0.13R),
        IFVG (-0.16R), Judas/PO3 (-0.14R)
      - best: Breaker (+0.07 to +0.13R, 282 trades) and Unicorn (+0.13 to +0.20R, 168 trades, positive on all 3 pairs)
      - walk-forward: Unicorn +0.20R (61 trades), Breaker +0.16R (145 trades); library pick = Unicorn every year.
        Neither beats luck yet (ranges include 0)
- [x] More data for Breaker / Unicorn: 16 symbols x M5/M15, train only (run 2026-12-28).
      The 13 new symbols are a fresh test, since the leads were picked on XAUUSD/EURUSD/GBPUSD:
      - M5, 13 new symbols: Breaker -0.16R (943 trades), Unicorn -0.19R (553). Both lose beyond luck
      - M15, 13 new symbols: Breaker -0.19R (749), Unicorn -0.18R (436)
      - with spread added back, the new symbols are still about -0.04 to -0.11R, so cost isn't the only problem
      - walk-forward over all 16 symbols: M5 -0.21R (615 trades), M15 -0.17R (439)
      - conclusion: the earlier +0.1-0.2R on 3 pairs was selection luck. Neither model goes to the holdout.
        Holdout still untouched.
- [x] Slower base, H1/H4 + daily bias (`scripts/htf_study.py`): setups on H1/H4 built from M15, filled on M15,
      16 symbols, 24 configs per timeframe (FVG/OB/OTE x sweep x 2R/liq x daily bias/none), train only.
      Run 2026-12-28:
      - H1: every config between -0.03 and -0.10R (1000-4400 trades each); walk-forward -0.11R (899 trades)
      - H4: best +0.02R, most slightly negative; walk-forward -0.09R (521 trades), can't be told from break-even
      - the D1 structure bias does NOT help: d1 -0.07 vs none -0.06 (H1), -0.06 vs -0.04 (H4)
      - before costs everything is about 0R (H1 0.00, H4 -0.01 to -0.03); spread is 3-7% of risk instead of 12%+
      - context splits (IPDA 20/60 premium/discount, daily candle bias, draw on liquidity, killzone): none beats luck
      - conclusion: slower timeframes cut the cost drag, but the entries themselves have no edge
- [x] Backtester sanity check (`scripts/sanity_check.py`, D1 from M15, 16 symbols, train only, 2026-12-28):
      - cheat (peeks 5 days ahead): +0.57R, 745 trades, 16/16 pairs up -> the simulator credits real edges
      - random direction: -0.03R (-0.01R before costs), consistent with 0 -> no hidden bias, costs charged right
      - 55-day breakout, 2R target: -0.15R (464); Donchian 55/20 trailing exit: -0.31R (337, ~21 trades/pair)
        Code spot-checked (USDJPY 2022 +7.9R incl. a +7.1R trade). 2020-2024 was a poor stretch for simple FX
        trend following outside 2022, and the sample is small, so this does not point to a bug
      - conclusion: the pipeline is sound; the ICT results (about 0R before costs) are real, not an artefact
- [x] Charting and alert assistant (2026-12-28), information for discretionary decisions, not signals:
      `charts.py` (shared chart builder; plot_detectors uses it), `signals/scanner.py` (setup / sweep / shift
      alerts + context checklist, closed candles only), `delivery/telegram.py` (Bot API over HTTPS),
      `scripts/run_alerts.py` (live loop, --dry-run, --replay, --test, --find-chat), `config/alerts.toml`.
      Read-only on MT5. Tests: one long scan == scanning with data cut at each alert (no lookahead),
      de-duplication across restarts, token never in errors. Waits when MT5 serves stale candles after connect.
- [x] SBR / RBS (2026-12-30): `detectors/liquidity.level_flips` (same-timeframe levels), `confluence/flips.py`
      (H4 levels broken by an H4 close, retest rejected on M5/M15 with a down/up candle, stop outside the
      level zone), `confluence/patterns.engulfing`, engine `setup='flip'` with optional OB-at-level and
      engulfing confirmation; 9 models. Prompted by the user's live gold trade (H4 equal lows ~3568 broken
      29 Dec, retested 30 Dec 00:20 NY) - the H4 model reproduces it. Backtest, 16 symbols, train only:
      - same-timeframe SBR/RBS: -0.34 to -0.65R, 0 pairs up (tiny stops, spread eats them);
        + OB / + engulfing: -0.16 to -0.37R
      - H4 SBR/RBS: M15 -0.14R (6771 trades), M5 -0.15R; before costs +0.01R (break-even)
        + engulfing -0.13R, + OB -0.16R, + OB + engulfing -0.11R (894; 6 pairs up)
      - walk-forward: M15 best -0.09R (h4 + OB + engulfing, 651 trades, range includes 0), library -0.21R;
        M5 library -0.19R
      - gold alone (picked after the fact): H4 SBR M15 +0.08R over 409 (range -0.06 to +0.22), M5 +0.01R
      - conclusion: no edge across pairs; gold slightly positive but within luck. Kept as an alert, not a signal.
- [ ] Telegram: user creates the bot (BotFather) and fills TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID in .env
- [ ] Catalog step 4: SMT (needs XAGUSD, DXY proxy), Venom
- [ ] Order blocks, breakers, OTE: keep each only if it improves on the baseline
