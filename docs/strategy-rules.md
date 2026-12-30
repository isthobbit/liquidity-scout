# Strategy Rules (exact definitions)

Each concept must be written so a computer can answer yes/no. Fill these in from the PDFs
in the Forex folder before coding the detector. All times in New York time.

Template:

```
## <Concept>
Source: <pdf + page>
Inputs: <timeframe, parameters>
Definition: <exact candle conditions>
Valid until: <when the zone/event expires or is invalidated>
Output: <what the detector returns>
Open questions: <ambiguities to test both ways in backtest>
```

---

## Swing high / low
Source:
Inputs: timeframe, N (bars each side, default 2–3)
Definition: high[i] > high of the N bars before and after it (mirror for lows).
Valid until: taken out by price.
Output: (time, price, type)
Open questions: N per timeframe?

## Fair Value Gap (bullish)
Source:
Inputs: timeframe, min gap size (pips or ATR fraction)
Definition: low[candle 3] > high[candle 1]; gap = [high1, low3].
Valid until: fully filled / closed through (decide: wick fill vs body close).
Output: (time, top, bottom, direction, consequent encroachment = midpoint)
Open questions: minimum size? must candle 2 be displacement (body > X × ATR)?

## Market Structure Shift
Source:
Definition:
Open questions: body close vs wick through the swing? displacement required?

## Order Block
Source:
Definition:

## Key levels (time-based liquidity)
Source: the-ict-handbook (Triton) "previous session / day / week high-low, look back up to 3 intervals";
LIQUIDITY IN THE FOREX MARKET (Asian range highs/lows as targets for London/NY)
Inputs: any intraday timeframe; lookback (days/weeks, default 3); session_lookback (days, default 1)
Definition:
- PDH / PDL: highest high / lowest low of a forex day (17:00 → 17:00 NY).
- PWH / PWL: same for the forex week.
- Asian range: high / low of 20:00–00:00 NY (belongs to the trading day that starts at 17:00).
- London range: high / low of 02:00–05:00 NY.
- Midnight open: open of the first bar at or after 00:00 NY (reference price, not liquidity).
Known: at the close of the last bar of the period (usable from the next bar).
Valid until: taken out, or after `lookback` further periods (session ranges: end of the trading day).
Skipped: the period holding the first bar of the data (may be partial) and the period still forming.
Output: name, side (high/low/open), price, source_idx, active_idx, expire_idx, period
Open questions: Asia 19:00–00:00 or 20:00–00:00? Is lookback 1 better than 3? Add NY AM range?

## Equal highs / lows (relative equal)
Source: the-ict-handbook (Triton) "3 types of liquidity pools: regular, relative equal highs/lows, ranges"
Inputs: swings (N per side), tolerance (default 0.1 × ATR), min bars apart (default 3), optional max bars apart
Definition: two or more swing highs within the tolerance of each other, with no high between them more
than the tolerance above. Level = the highest member (stops sit above all of them); mirror for lows.
Known: when the swing completing the pool is confirmed. A third touch creates a new row (new level, touches = 3)
and the older row expires, so no row uses information from the future.
Output: pool_id, name (eqh/eql), side, price, touches, member_idx, first_idx, formed_idx, expire_idx
Open questions: tolerance in ATR vs fixed pips (gold vs FX)? Do 3+ touches matter more than 2?

## Liquidity sweep / raid
Source: Trader Zed "liquidity sweep + react to HTF PD array, then displacement";
the-ict-handbook "wait for a sweep below the lows and a bounce higher, wait for MSS, enter on FVG/OB"
Inputs: any level set (key levels, equal highs/lows, swing points); reclaim_bars (default 1)
Definition: the first bar after the level is known that trades beyond it (high > level, or low < level) takes it.
- Sweep: a candle closes back on the original side within `reclaim_bars` bars (1 = the same candle).
- Break: it does not; price has been accepted beyond the level.
A swept high implies a bearish reversal, a swept low a bullish one.
Known: at the close of the reclaim bar (sweep) or at the end of the reclaim window (break).
Output: level, taken_idx, outcome, reclaim_idx, known_idx, direction, extreme (stop goes beyond it), depth_atr, age_bars
Open questions: reclaim 1 bar vs 2–3? Minimum / maximum depth in ATR? Sweep on entry TF or on M15/H1?
Note: on a random walk ~70% of taken levels look like sweeps, so a sweep alone has no edge; it only matters
when combined with bias, time and an MSS (to be measured in the backtester).

## Killzones
London: 02:00–05:00 · NY AM: 07:00–10:00 · NY PM: 13:30–16:00 · Asia: 20:00–00:00
Silver Bullet: 03:00–04:00, 10:00–11:00, 14:00–15:00

---

# Setups

## Sweep -> MSS -> FVG (bullish; bearish is the mirror image)
Inputs: entry timeframe (M5), killzones (London, NY AM, NY PM), entry (FVG edge or CE), target (default 2R)
Definition:
1. A low-side key level or equal lows is swept (optional: ordinary swing lows too).
2. Within 24 bars, a bullish MSS with displacement (body >= 1 ATR), and the sweep's low is still intact.
3. A bullish FVG (>= 0.2 ATR) formed after the low, at most 3 bars after the MSS, not yet traded back into.
4. The bar completing 1-3 is inside a killzone.
Entry: limit at the FVG edge (or CE), open for 24 bars, cancelled if the target is reached first.
Stop: 0.1 ATR beyond the sweep's extreme. Closed at market after 288 bars.
Target: fixed multiple of risk, or (`target=liquidity`) the nearest opposing liquidity still untaken at the
signal: key levels, equal highs/lows, or major swings (12 bars each side), between 1.5R and 10R; no target = no trade.
HTF bias (optional): direction of the latest close-based BOS/MSS on H4 and/or D1 (swings 2 bars each side),
built from the entry candles; an HTF break counts only once its HTF candle has closed.
MSS or BOS (optional): also accept a break in the existing trend direction after the sweep.
Output: one row per setup, at most one per MSS
Open questions: all numbers above are starting guesses. MSS only, or BOS after a sweep too (a wick sweep in an
uptrend never flips structure, so it produces a BOS)? Killzone on the sweep or on the signal? HTF bias?

<!-- Add: Breaker, Mitigation, IFVG, BPR, OTE, Unicorn, SMT, Turtle Soup, PO3/AMD, MMXM, IRL/ERL, HTF bias -->
