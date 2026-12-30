# ICT catalog: every concept and model, as code

The full list of ICT concepts and entry models this project aims to cover, with a codable definition for each.
Sources: the PDFs in `../` plus online references (listed at the bottom), researched 2026-12-28.

**Caution:** ICT has no written rulebook. Online definitions come from community write-ups and indicator
vendors, and they often disagree. Where they do, both readings are listed under **Variants** and become
backtest options. No source found any independent study showing an ICT setup has an edge. One vendor test of
"FVG retest in the NY AM killzone with a trend filter" on GBPUSD 2016-2026 lost money, matching our own
first results.

Status: **built** = coded and tested; **todo** = not yet. File names refer to `src/ict_analyzer/`.

---

## A. Building blocks (detectors)

### Structure
| Concept | Definition used | Variants | Status |
|---|---|---|---|
| Swing high / low | high above N bars each side (confirmed N bars later) | N per timeframe | built `detectors/swings.py` |
| BOS / MSS (CHoCH) | close through latest unbroken swing; with trend = BOS, against = MSS; displacement = body >= 1 ATR | wick vs close; displacement size | built `detectors/structure.py` |
| Displacement | candle(s) with body >= X ATR, usually leaving an FVG | X; single candle vs run of candles | built (flag on breaks, FVG body filter) |
| Dealing range, premium / discount | range = latest swing high to swing low; above 50% = premium, below = discount | which swings (entry TF vs HTF) | built `detectors/context.py` (H1 swings, `dr_pos`) |
| Equilibrium | 50% of the dealing range | | built `detectors/context.py` |
| Inducement (IDM) | first minor swing inside a pullback, swept before price reaches the PD array | | todo |

### Liquidity
| Concept | Definition used | Variants | Status |
|---|---|---|---|
| BSL / SSL, swing liquidity | stops above swing highs / below swing lows | | built `detectors/liquidity.py` |
| Equal highs / lows | 2+ swings within 0.1 ATR | tolerance | built |
| PDH/PDL, PWH/PWL | previous forex day (17:00 NY) / week extremes | lookback 1 vs 3 | built |
| Session highs / lows | Asia 20:00-00:00, London 02:00-05:00 | Asia 19:00 start; add NY AM range | built (Asia, London) |
| Midnight open, NY open (08:30 / 09:30) | first price at that time; reference for PO3 and premium/discount of the day | | built (midnight in `liquidity.py`, 08:30 / 09:30 in `context.py`) |
| Monthly / quarterly highs-lows | previous month / quarter extremes | | built `detectors/liquidity.py` (pmh/pml, pqh/pql) |
| IPDA data ranges | highest high / lowest low of last 20, 40, 60 trading days | | built `detectors/context.py` |
| Liquidity sweep / raid | trade through a level, close back within N bars | N; min depth | built |
| Liquidity void / vacuum | large one-directional candle range with little overlap (several consecutive FVGs) | | todo |
| IRL / ERL | internal = FVGs inside the dealing range; external = its swing high/low | | partly (targets use external liquidity) |

### PD arrays (zones)
| Concept | Definition used | Variants | Status |
|---|---|---|---|
| Fair value gap (BISI / SIBI) | 3-candle gap: low3 > high1 (bull) | min size; displacement on candle 2 | built `detectors/fvg.py` |
| Consequent encroachment (CE) | 50% of an FVG | | built |
| Inverse FVG (IFVG) | FVG that price closes through; flips to the opposite direction | wick vs close | built `detectors/pd_arrays.py` |
| Balanced price range (BPR) | overlap of a bullish and a bearish FVG | overlap of FVG + IFVG only | built `detectors/pd_arrays.py` (any 2 opposite FVGs within 20 bars) |
| Volume imbalance | consecutive candles whose bodies don't overlap but wicks do | min size (default 0.05 ATR) | built `detectors/pd_arrays.py` |
| Opening gaps: NDOG / NWOG | daily: last close of the forex day to the next day's first open; weekly: Friday close to the week's first open | | built `detectors/pd_arrays.py` |
| Order block | last opposite-colour candle before a displacement that breaks structure (bull OB = last down candle) | must leave an FVG; body vs full range | built `detectors/pd_arrays.py` |
| Mean threshold | 50% of an order block's body | | built `detectors/pd_arrays.py` |
| Breaker block | OB that fails (closed through), then acts the other way; in the classic version the move that failed it first swept liquidity | sweep required or not | built `detectors/pd_arrays.py` (`swept` column; breaker = swept) |
| Mitigation block | like a breaker, but with no liquidity sweep (failure swing, lower high / higher low) | | built `detectors/pd_arrays.py` |
| Rejection block | wick zone at a swept high/low: from the extreme body to the wick tip | min wick size (default 0.5 ATR) | built `detectors/pd_arrays.py` |
| Propulsion block | candle that trades into an earlier OB, respects it and drives away; becomes a new OB | | todo |
| Unicorn | breaker overlapping an FVG in the same direction | | todo |
| OTE | 62-79% retracement of the displacement leg (sweet spot 70.5%) | measure from wick or body | built `detectors/pd_arrays.py` (wicks, fixed at the break bar) |

### Time
| Concept | Definition used (NY time) | Variants | Status |
|---|---|---|---|
| Killzones | Asia 20:00-00:00, London 02:00-05:00, NY AM 07:00-10:00, NY PM 13:30-16:00 | | built `data/sessions.py` (plus London close 10:00-12:00) |
| Silver Bullet windows | 03:00-04:00, 10:00-11:00, 14:00-15:00 | | built (tagged) |
| Macros | 02:33-03:00, 04:03-04:30, 08:50-09:10, 09:50-10:10, 10:50-11:10, 11:50-12:10, 13:10-13:40, 15:15-15:45 | | built `data/sessions.py` (`macro` column) |
| CBDR | 14:00-20:00 range; projections in multiples of its height | use Asia when CBDR is too wide (>40 pips) | built `detectors/context.py` (range `size` kept for the filter) |
| Flout | 15:00-00:00 range (wider fallback) | boundaries vary by source | built `detectors/context.py` |
| Standard-deviation projections | range height x 1, 2, 2.5, 4 added beyond the range (targets / reversal areas) | anchor CBDR, Asia, or the manipulation leg | built `detectors/context.py` (CBDR, flout, Asia; 1/2/2.5/3/4) |
| Day of week | Mon-Fri tag (of the forex day) | | built `data/sessions.py` |
| Weekly profiles | classic Tuesday low/high, Wednesday reversal, consolidation Thursday reversal, seek & destroy Friday | | todo (as labels, measured after the fact) |
| News | high-impact releases (8:30, 10:00) | needs an economic-calendar feed | todo |

### Intermarket
| Concept | Definition used | Status |
|---|---|---|
| SMT divergence | at the same time, one correlated market makes a new swing high/low and the other does not (EURUSD vs GBPUSD; XAUUSD vs XAGUSD; vs DXY inverted) | todo (needs aligned data: XAGUSD, DXY or a DXY proxy) |

### Bias
| Concept | Definition used | Status |
|---|---|---|
| HTF structure bias | latest H4 / D1 BOS-MSS direction | built `detectors/bias.py` |
| Draw on liquidity | nearest untaken HTF liquidity above and below (PDH/PDL, PWH/PWL, month, quarter, equal highs/lows); `draw` = the nearer side | built `detectors/context.py` |
| Premium / discount bias | buy only in discount of the HTF dealing range / IPDA range, sell only in premium | built `detectors/context.py` (as positions; filter in models) |
| Daily candle bias | previous day closed above PDH -> bullish; swept PDL and closed back inside -> bullish; mirror for bearish | built `detectors/context.py` |
| Power of 3 / AMD | open -> manipulation against the bias (Judas) -> distribution with it; anchors midnight open (daily) or 09:30 (intraday) | todo |
| Quarterly shift | price reaching a 60-day IPDA extreme | todo |

---

## B. Entry models (templates)

Each model is a sequence of the building blocks above. Every model gets judged the same way: pooled over pairs,
then walk-forward (`scripts/research.py`).

| Model | Sequence | Needs | Status |
|---|---|---|---|
| Sweep -> MSS -> FVG (2022 model core) | sweep of key liquidity -> MSS with displacement -> FVG entry -> 2R / liquidity target | | built `confluence/models.py` (`2022_model`); no edge out of sample |
| 2022 model (full) | above + HTF bias + premium/discount + target = opposing ERL | dealing range, draw on liquidity | todo |
| Silver Bullet | inside an SB window: liquidity taken -> FVG toward the draw -> target nearest liquidity (min ~10 pips FX) | | built `confluence/models.py` |
| Judas swing / PO3 | false move from midnight (or session) open against bias, sweeps Asia/London level -> MSS -> continuation | PO3, bias | built `confluence/models.py` (`judas_po3`) |
| Unicorn | sweep -> breaker overlapping FVG -> entry in the overlap | OB, breaker | built `confluence/models.py` |
| Breaker model | sweep -> MSS -> retrace into the breaker | OB, breaker | built `confluence/models.py` |
| Order block model | HTF bias -> retrace into an unmitigated OB in discount/premium -> LTF MSS | OB, premium/discount | todo (asia_sweep uses OB entries) |
| OTE model | displacement leg -> retrace into 62-79% (with FVG/OB there) -> continuation | OTE | built `confluence/models.py` (with H4 trend) |
| Turtle Soup | false break of prior day/week/session high-low that closes back -> reversal entry | | built `confluence/models.py` (market entry) |
| London close reversal | 10:00-12:00 NY: reversal of the London/NY move after sweeping its extreme | | built `confluence/models.py` |
| Asia range sweep (from your PDF) | Asian range forms -> London sweeps one side -> entry at OB/FVG -> target other side | OB | built `confluence/models.py` |
| CBDR / Asia projections | trade reversals at 2-2.5 SD projections of CBDR/Asia | CBDR, SD | todo |
| Venom (2025) | 08:00-09:30 NY range -> sweep around 09:30 -> BPR or engulfing entry -> other side | BPR | todo (made for NQ; test on gold/FX NY session) |
| SMT reversal | SMT divergence at a key level -> MSS -> FVG | SMT | todo |
| IFVG model | sweep -> FVG against the move is closed through (IFVG) -> entry on retest | IFVG | built `confluence/models.py` |
| MMXM (buy / sell model) | original consolidation -> run into HTF PD array (+SMT) -> smart money reversal -> re-accumulation -> completion at the consolidation's opposite side | most blocks | todo (last; most subjective) |
| Weekly profile / One Shot One Kill | one weekly trade aligned with the expected weekly profile and 20-week range | weekly profiles, IPDA | todo (few trades: hard to test) |

**Not coded:** setups that depend on discretion (reading "narrative"), news events without a calendar feed, and
index-only details (NQ/ES opening-range rules) unless they translate to gold and FX.

---

## C. Build order

1. **PD array batch** (done 2026-12-28, except propulsion blocks and Unicorn, which come with the models): order blocks, mean threshold, breakers, mitigation, IFVG, BPR, volume imbalance,
   rejection blocks, OTE, NDOG/NWOG. Chart-checkable, unlocks most models.
2. **Context batch** (done 2026-12-28; weekly profiles, PO3 and quarterly shift come with the models): dealing range + premium/discount, IPDA 20/40/60, daily candle bias, draw on liquidity,
   macros, CBDR/flout + SD projections, NY 08:30/09:30 opens, day of week.
3. **Models batch 1** (done 2026-12-28; results in PLAN.md): Silver Bullet, Turtle Soup, Unicorn, Breaker, OTE, IFVG, Judas/PO3, Asia sweep, London close.
4. **Data + models batch 2:** download XAGUSD and a DXY proxy -> SMT; Venom; CBDR projections.
5. **Model library run:** every model x pair x session in one walk-forward report; context selection (PLAN 3a).
6. **Last:** MMXM, weekly profiles.

---

## Sources (online)
- [ICT abbreviations (innercircletrader.net)](https://innercircletrader.net/tutorials/ict-abbreviations/)
- [ICT and SMC glossary, 80 terms (FXNX)](https://fxnx.com/en/blog/ict-smc-glossary-80-trading-terms-defined)
- [SIBI / BISI (TradingFinder)](https://tradingfinder.com/education/forex/ict-sibi-bisi)
- [Glossary of ICT terms (BabyPips forum)](https://forums.babypips.com/t/a-glossary-of-ict-terms-and-abbreviations/48377/2)
- [Model 2022](https://www.luxalgo.com/library/concept/model-2022/), [Silver Bullet](https://www.luxalgo.com/library/concept/silver-bullet.md), [ICT session ranges / CBDR / flout](https://www.luxalgo.com/library/concept/ict-session-ranges.md), [ICT macros](https://www.luxalgo.com/library/concept/ict-macros.md), [Rejection block](https://www.luxalgo.com/library/concept/rejection-block/), [Propulsion block](https://www.luxalgo.com/library/concept/propulsion-block/), [One shot one kill](https://www.luxalgo.com/library/concept/one-shot-one-kill/) (LuxAlgo library)
- [ICT Concepts indicator: OB, breaker, IFVG, BPR (LuxAlgo, TradingView)](https://in.tradingview.com/script/ib4uqBJx-ICT-Concepts-LuxAlgo/)
- [Range projections / CBDR standard deviations (TFO, TradingView)](https://www.tradingview.com/script/5mCuGUSR-Range-Projections-TFO/)
- [Power of three / AMD anchors](https://x10hop.pages.dev/concepts/power-three)
- [ICT Venom model (innercircletrader.net)](https://innercircletrader.net/tutorials/ict-venom-trading-model-2025/), [Venom model (FX Replay)](https://www.fxreplay.com/strategies/icts-2025-venom-model)
- [IPDA data range indicator (FibAlgo, TradingView)](https://www.tradingview.com/script/bQrEwSDq-FibAlgo-ICT-IPDA-Data-Range/), [ICT weekly profiles (TradingView)](https://www.tradingview.com/chart/GC1!/vVKtluBi-Master-ICT-Weekly-Profiles)
- [Market maker model, buy and sell (Equiti)](https://www.equiti.com/jo-en/news/trading-ideas/market-maker-model-ict-buy-sell-models/), [MMXM indicator stages (LuxAlgo)](https://www.luxalgo.com/library/indicator/4eQPT3aC-mmxm-ict-market-maker-model-po3-choch-csid-fvg/)
- [SMT divergence (TradingView)](https://in.tradingview.com/script/8FyXyvXM-SMT-Divergence-ICT/)
- [Kill zone FVG backtest on GBPUSD (Backtrex)](https://backtrex.com/en/backtests/ict-kill-zone-fvg-gbp-usd)
