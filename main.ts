/**
 * TrendPullback: a slow, selective cbBTC paper-trading bot for make.fun's
 * bars-replay/v1 harness (Race a BTC trading bot live for 24 hours).
 *
 * Protocol: the harness sends one hello, then one batch per minute (each
 * batch carries the bar that just closed, the fills of the previous batch's
 * orders and the account), then done. The bot answers every batch with
 * exactly one reply echoing its seq and carrying its orders. Orders decided
 * on a batch fill at the next bar's open, so every signal below is computed
 * on closed bars only. No network, no wall clock, no files outside the repo,
 * no randomness: two runs on the same bars produce the same orders.
 *
 * Strategy (built from the dev window's own statistics: 1-minute returns
 * ~7 bps stdev, 60-minute moves ~56 bps stdev, round trip ~26 bps in fees,
 * slippage and impact, so a trade must catch a move well above 26 bps):
 *   - Trend filter: only buy while EMA12 is above EMA50 (a rising market).
 *   - Entry A, breakout: the close makes a new 60-bar high.
 *   - Entry B, pullback bounce: the close crosses back above EMA12 from
 *     below while still above EMA26.
 *   - Entry C, deep dip: the close sits 60+ bps under EMA26 with RSI(14)
 *     under 42 while EMA50 is still rising; a smaller size.
 *   - Exit: take profit +200 bps, stop loss -90 bps, a trailing stop once
 *     the trade is +100 bps up (give back at most 80 bps from the peak),
 *     and a 720-bar time stop. No trend-break exit: EMA12/EMA26 crosses
 *     fire on noise and cut winners at a loss (measured on the dev
 *     window: the exit cost $16.64 of PnL).
 *   - Risk: at most one open position, full equity per trade; entries stop
 *     for the rest of the window once equity drawdown from its peak passes
 *     12%; no new entries after bar 1150 (a trade opened in the last fifth
 *     of the window has too little time to reach its target and is
 *     flattened at a loss after fees).
 *   - Bar guardrail: if no trade has happened by bar 1100, one small
 *     mean-reversion trade is allowed so the entry still meets the race
 *     window's minimum-1-trade bar instead of ranking below every entry
 *     that meets it.
 */

import { runBars } from './vendor/makefun-bars.ts';
import type { BarsState, Batch, OrderInput } from './vendor/makefun-bars.ts';

const SYMBOL = 'CBBTC';

// --- tuning constants (basis points unless noted) ---
const TAKE_PROFIT_BPS = 200;
const STOP_LOSS_BPS = 90;
const TRAIL_TRIGGER_BPS = 100;
const TRAIL_GIVEBACK_BPS = 80;
const MAX_HOLD_BARS = 720;
const COOLDOWN_BARS = 20;
const HISTORY_BARS = 120;
const HIGH_WINDOW = 60;
const BREAKOUT_MARGIN_BPS = 0; // close must clear the 60-bar high by this much
const ENTRY_FRACTION_BPS = 10000; // 100% of equity on breakout / pullback entries
const DIP_FRACTION_BPS = 4000; // 40% of equity on a deep-dip entry
const FALLBACK_FRACTION_BPS = 2000; // 20% of equity on the late-window fallback
const DIP_TRIGGER_BPS = 60;
const RSI_DIP_MAX = 42;
const RSI_FALLBACK_MAX = 45;
const MAX_DD_STOP_BPS = 1200; // stop entering after a 12% equity drawdown
const STOP_ENTRY_SEQ = 1150;
const FALLBACK_SEQ = 1100;
const MAX_SLIPPAGE_BPS = 200;
const RSI_PERIOD = 14;

class Strategy {
  closes: number[] = [];
  lastBarT: number | null = null;
  ema12: number | null = null;
  ema26: number | null = null;
  ema50: number | null = null;
  ema100: number | null = null;
  ema50Prev10: number | null = null;
  avgGain: number | null = null;
  avgLoss: number | null = null;
  rsiSeed: [number, number][] = [];
  rsi = 50;
  entryPrice: number | null = null;
  entrySeq = -1;
  peakRetBps = 0;
  peakEquity = 0n;
  tradesStarted = 0;
  lastSellSeq = -1e9;
  halted = false;

  emaStep(prev: number, price: number, period: number): number {
    const k = 2 / (period + 1);
    return price * k + prev * (1 - k);
  }

  updateBar(close: number): void {
    const prevClose = this.closes.length > 0 ? this.closes[this.closes.length - 1] : null;
    this.closes.push(close);
    if (this.ema12 === null) {
      this.ema12 = this.ema26 = this.ema50 = this.ema100 = close;
    } else {
      this.ema12 = this.emaStep(this.ema12, close, 12);
      this.ema26 = this.emaStep(this.ema26, close, 26);
      this.ema50 = this.emaStep(this.ema50, close, 50);
      this.ema100 = this.emaStep(this.ema100, close, 100);
    }
    // RSI(14), Wilder smoothing over raw price changes.
    if (prevClose !== null) {
      const change = close - prevClose;
      const gain = change > 0 ? change : 0;
      const loss = change < 0 ? -change : 0;
      if (this.avgGain === null) {
        this.rsiSeed.push([gain, loss]);
        if (this.rsiSeed.length >= RSI_PERIOD) {
          this.avgGain = this.rsiSeed.reduce((s, p) => s + p[0], 0) / RSI_PERIOD;
          this.avgLoss = this.rsiSeed.reduce((s, p) => s + p[1], 0) / RSI_PERIOD;
        }
      } else {
        this.avgGain = (this.avgGain * (RSI_PERIOD - 1) + gain) / RSI_PERIOD;
        this.avgLoss = (this.avgLoss * (RSI_PERIOD - 1) + loss) / RSI_PERIOD;
      }
      if (this.avgGain !== null && this.avgLoss !== null) {
        if (this.avgLoss === 0) {
          this.rsi = this.avgGain > 0 ? 100 : 50;
        } else {
          const rs = this.avgGain / this.avgLoss;
          this.rsi = 100 - 100 / (1 + rs);
        }
      }
    }
  }

  ready(): boolean {
    return this.closes.length >= HISTORY_BARS;
  }

  high60Prev(): number | null {
    const window = this.closes.slice(-HIGH_WINDOW - 1, -1);
    return window.length === 0 ? null : Math.max(...window);
  }

  emaAt(index: number, period: number): number {
    const k = 2 / (period + 1);
    let e = this.closes[0];
    for (let i = 1; i <= index; i++) e = this.closes[i] * k + e * (1 - k);
    return e;
  }

  ema50Rising(): boolean {
    if (this.closes.length < 11 || this.ema50 === null || this.ema50Prev10 === null) return false;
    return this.ema50 > this.ema50Prev10;
  }

  applyFills(batch: Batch, seq: number): void {
    for (const fill of batch.fills) {
      if (fill.symbol !== SYMBOL || fill.status !== 'filled') continue;
      if (fill.side === 'buy') {
        this.entryPrice = Number(fill.price);
        this.entrySeq = seq;
        this.peakRetBps = 0;
        this.tradesStarted += 1;
      } else if (fill.side === 'sell') {
        this.entryPrice = null;
        this.lastSellSeq = seq;
      }
    }
  }

  decide(state: BarsState, batch: Batch): OrderInput[] {
    let bar = null;
    for (const b of batch.bars) {
      if (b.symbol === SYMBOL) {
        bar = b;
        break;
      }
    }
    if (bar === null) return [];
    if (this.lastBarT === bar.t) return [];
    this.lastBarT = bar.t;
    const close = Number(bar.c);
    const prevClose = this.closes.length > 0 ? this.closes[this.closes.length - 1] : null;
    const prevEma12 = this.ema12;
    this.updateBar(close);
    if (this.closes.length > 11) {
      // EMA50 ten bars ago, kept as a plain snapshot for the rising check.
      this.ema50Prev10 = this.emaAt(this.closes.length - 11, 50);
    }
    // Warm-up bars build history only: any order decided on one is rejected
    // by the harness, so never order during warm-up.
    if (state.warmingUp) return [];

    const holding = state.positions.get(SYMBOL);
    const hasPosition = holding !== undefined && holding.qty > 0n;

    // Equity drawdown guard.
    if (this.peakEquity === 0n) this.peakEquity = state.equity;
    else if (state.equity > this.peakEquity) this.peakEquity = state.equity;
    if (this.peakEquity > 0n) {
      const ddBps = Number(((this.peakEquity - state.equity) * 10000n) / this.peakEquity);
      if (ddBps > MAX_DD_STOP_BPS) this.halted = true;
    }

    if (hasPosition) return this.exitOrders(state, close);
    if (!this.ready() || this.halted) return [];
    if (state.seq >= STOP_ENTRY_SEQ) return [];
    if (state.seq - this.lastSellSeq < COOLDOWN_BARS) return [];
    return this.entryOrders(state, close, prevClose, prevEma12);
  }

  entryOrders(state: BarsState, close: number, prevClose: number | null, prevEma12: number | null): OrderInput[] {
    const uptrend = this.ema12 !== null && this.ema50 !== null && this.ema12 > this.ema50;
    let sizeBps: number | null = null;
    const highPrev = this.high60Prev();
    // A: breakout to a new 60-bar high in an uptrend, clearing it by a margin.
    if (uptrend && highPrev !== null && close >= (highPrev * (10000 + BREAKOUT_MARGIN_BPS)) / 10000) {
      sizeBps = ENTRY_FRACTION_BPS;
    } else if (
      // B: pullback bounce back above EMA12, still above EMA26.
      uptrend &&
      prevClose !== null &&
      prevEma12 !== null &&
      prevClose < prevEma12 &&
      this.ema12 !== null &&
      this.ema26 !== null &&
      close > this.ema12 &&
      close > this.ema26
    ) {
      sizeBps = ENTRY_FRACTION_BPS;
    } else if (
      // C: deep dip under EMA26 with a washed-out RSI, EMA50 rising.
      uptrend &&
      this.ema50Rising() &&
      this.ema26 !== null &&
      this.rsi < RSI_DIP_MAX &&
      Math.trunc(((this.ema26 - close) * 10000) / this.ema26) >= DIP_TRIGGER_BPS
    ) {
      sizeBps = DIP_FRACTION_BPS;
    } else if (
      // D: late-window fallback so the entry still meets the 1-trade bar.
      state.seq >= FALLBACK_SEQ &&
      this.tradesStarted === 0 &&
      this.rsi < RSI_FALLBACK_MAX
    ) {
      sizeBps = FALLBACK_FRACTION_BPS;
    }
    if (sizeBps === null) return [];
    let notional = (state.equity * BigInt(sizeBps)) / 10000n;
    if (notional > state.cash) notional = state.cash;
    const room = state.weightRoom(SYMBOL);
    if (notional > room) notional = room;
    if (notional < 1_000_000n) return []; // below the $1 minimum notional
    return [{ side: 'buy', symbol: SYMBOL, notional_quote_units: notional, max_slippage_bps: MAX_SLIPPAGE_BPS }];
  }

  exitOrders(state: BarsState, close: number): OrderInput[] {
    const holding = state.positions.get(SYMBOL);
    if (holding === undefined || holding.qty <= 0n) return [];
    if (this.entryPrice === null) {
      // Position without a recorded fill (should not happen): use the
      // current close as the reference so the stops still function.
      this.entryPrice = close;
      this.entrySeq = state.seq;
      this.peakRetBps = 0;
    }
    const retBps = Math.trunc(((close - this.entryPrice) * 10000) / this.entryPrice);
    if (retBps > this.peakRetBps) this.peakRetBps = retBps;
    let sell = false;
    if (retBps >= TAKE_PROFIT_BPS) sell = true;
    else if (retBps <= -STOP_LOSS_BPS) sell = true;
    else if (this.peakRetBps >= TRAIL_TRIGGER_BPS && retBps <= this.peakRetBps - TRAIL_GIVEBACK_BPS) sell = true;
    else if (state.seq - this.entrySeq >= MAX_HOLD_BARS) sell = true;
    if (!sell) return [];
    return [{ side: 'sell', symbol: SYMBOL, qty: holding.qty, max_slippage_bps: MAX_SLIPPAGE_BPS }];
  }
}

const strategy = new Strategy();

// No top-level await: like the kit's baselines, the readline loop in runBars
// keeps the process alive until done.
runBars({
  onBatch(state, batch) {
    strategy.applyFills(batch, state.seq);
    return strategy.decide(state, batch);
  },
});
