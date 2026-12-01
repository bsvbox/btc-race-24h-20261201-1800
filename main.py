"""TrendPullback: a slow, selective cbBTC paper-trading bot for make.fun's
bars-replay/v1 harness (Race a BTC trading bot live for 24 hours).

Protocol: the harness sends one hello, then one batch per minute (each batch
carries the bar that just closed, the fills of the previous batch's orders
and the account), then done. The bot answers every batch with exactly one
reply echoing its seq and carrying its orders. Orders decided on a batch fill
at the next bar's open, so every signal below is computed on closed bars
only. No network, no wall clock, no files outside the repo, no randomness:
two runs on the same bars produce the same orders.

Strategy (built from the dev window's own statistics: 1-minute returns
~7 bps stdev, 60-minute moves ~56 bps stdev, round trip ~26 bps in fees,
slippage and impact, so a trade must catch a move well above 26 bps):
  * Trend filter: only buy while EMA12 is above EMA50 (a rising market).
  * Entry A, breakout: the close makes a new 60-bar high.
  * Entry B, pullback bounce: the close crosses back above EMA12 from below
    while still above EMA26.
  * Entry C, deep dip: the close sits 60+ bps under EMA26 with RSI(14)
    under 42 while EMA50 is still rising; a smaller size.
  * Exit: take profit +180 bps, stop loss -90 bps, a trailing stop once the
    trade is +100 bps up (give back at most 80 bps from the peak), a
    trend-break exit when EMA12 falls under EMA26, and a 720-bar time stop.
  * Risk: at most one open position; entries stop for the rest of the window
    once equity drawdown from its peak passes 12%; no new entries after
    bar 1400 (an order on the last bars would fill and be flattened at a
    loss after fees).
  * Bar guardrail: if no trade has happened by bar 1100, one small
    mean-reversion trade is allowed so the entry still meets the race
    window's minimum-1-trade bar instead of ranking below every entry
    that meets it.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bars

SYMBOL = "CBBTC"

# --- tuning constants (basis points unless noted) ---
TAKE_PROFIT_BPS = 180
STOP_LOSS_BPS = 90
TRAIL_TRIGGER_BPS = 100
TRAIL_GIVEBACK_BPS = 80
MAX_HOLD_BARS = 720
COOLDOWN_BARS = 20
HISTORY_BARS = 120
HIGH_WINDOW = 60
ENTRY_FRACTION_BPS = 9000   # 90% of equity on breakout / pullback entries
DIP_FRACTION_BPS = 4000      # 40% of equity on a deep-dip entry
FALLBACK_FRACTION_BPS = 2000  # 20% of equity on the late-window fallback
DIP_TRIGGER_BPS = 60
RSI_DIP_MAX = 42
RSI_FALLBACK_MAX = 45
MAX_DD_STOP_BPS = 1200       # stop entering after a 12% equity drawdown
STOP_ENTRY_SEQ = 1400
FALLBACK_SEQ = 1100
MAX_SLIPPAGE_BPS = 200
RSI_PERIOD = 14


class Strategy:
    """All state is plain data derived from the bars seen so far."""

    def __init__(self):
        self.closes = []          # raw close prices, one per bar
        self.last_bar_t = None
        self.ema12 = None
        self.ema26 = None
        self.ema50 = None
        self.ema100 = None
        self.ema50_prev10 = None
        self.avg_gain = None      # Wilder RSI state
        self.avg_loss = None
        self._rsi_seed = []       # first RSI_PERIOD changes, averaged once
        self.rsi = 50.0
        self.entry_price = None   # raw fill price of the open position
        self.entry_seq = -1
        self.peak_ret_bps = 0
        self.peak_equity = 0
        self.trades_started = 0
        self.last_sell_seq = -10 ** 9
        self.halted = False

    def _ema_step(self, prev, price, period):
        k = 2.0 / (period + 1)
        return price * k + prev * (1.0 - k)

    def update_bar(self, close):
        """Fold one closed bar into the indicators."""
        prev_close = self.closes[-1] if self.closes else None
        self.closes.append(close)
        if self.ema12 is None:
            self.ema12 = self.ema26 = self.ema50 = self.ema100 = float(close)
        else:
            self.ema12 = self._ema_step(self.ema12, close, 12)
            self.ema26 = self._ema_step(self.ema26, close, 26)
            self.ema50 = self._ema_step(self.ema50, close, 50)
            self.ema100 = self._ema_step(self.ema100, close, 100)
        # RSI(14), Wilder smoothing over raw price changes.
        if prev_close is not None:
            change = float(close - prev_close)
            gain = change if change > 0 else 0.0
            loss = -change if change < 0 else 0.0
            if self.avg_gain is None:
                self._rsi_seed.append((gain, loss))
                if len(self._rsi_seed) >= RSI_PERIOD:
                    self.avg_gain = sum(g for g, _ in self._rsi_seed) / RSI_PERIOD
                    self.avg_loss = sum(l for _, l in self._rsi_seed) / RSI_PERIOD
            else:
                self.avg_gain = (self.avg_gain * (RSI_PERIOD - 1) + gain) / RSI_PERIOD
                self.avg_loss = (self.avg_loss * (RSI_PERIOD - 1) + loss) / RSI_PERIOD
            if self.avg_gain is not None:
                if self.avg_loss == 0:
                    self.rsi = 100.0 if self.avg_gain > 0 else 50.0
                else:
                    rs = self.avg_gain / self.avg_loss
                    self.rsi = 100.0 - 100.0 / (1.0 + rs)
        return True

    # -- indicator helpers -------------------------------------------------
    def ready(self):
        return len(self.closes) >= HISTORY_BARS

    def high60_prev(self):
        """Highest close of the 60 bars before the latest one."""
        window = self.closes[-HIGH_WINDOW - 1:-1]
        return max(window) if window else None

    def ema50_rising(self):
        if len(self.closes) < 11:
            return False
        return self.ema50 > self.ema50_prev10 if self.ema50_prev10 else False

    # -- fills --------------------------------------------------------------
    def apply_fills(self, fills, seq):
        for fill in fills:
            if fill.get("symbol") != SYMBOL or fill.get("status") != "filled":
                continue
            if fill.get("side") == "buy":
                self.entry_price = int(fill["price"])
                self.entry_seq = seq
                self.peak_ret_bps = 0
                self.trades_started += 1
            elif fill.get("side") == "sell":
                self.entry_price = None
                self.last_sell_seq = seq

    # -- decisions ----------------------------------------------------------
    def decide(self, state, batch):
        bar = None
        for b in batch.get("bars", []):
            if b.get("symbol") == SYMBOL:
                bar = b
                break
        if bar is None:
            return []
        if self.last_bar_t == bar["t"]:
            return []
        self.last_bar_t = bar["t"]
        close = int(bar["c"])
        prev_close = self.closes[-1] if self.closes else None
        prev_ema12 = self.ema12
        self.update_bar(close)
        if len(self.closes) > 11:
            # EMA50 ten bars ago, kept as a plain snapshot for the rising check.
            self.ema50_prev10 = self._ema_at(len(self.closes) - 11, 50)
        # Warm-up bars build history only: any order decided on one is
        # rejected by the harness, so never order during warm-up.
        if state.warming_up:
            return []
        holding = state.positions.get(SYMBOL)
        has_position = holding is not None and holding.qty > 0

        # Equity drawdown guard.
        if self.peak_equity == 0:
            self.peak_equity = state.equity
        else:
            self.peak_equity = max(self.peak_equity, state.equity)
        if self.peak_equity > 0:
            dd_bps = (self.peak_equity - state.equity) * 10000 // self.peak_equity
            if dd_bps > MAX_DD_STOP_BPS:
                self.halted = True

        if has_position:
            return self._exit_orders(state, close)
        if not self.ready() or self.halted:
            return []
        if state.seq >= STOP_ENTRY_SEQ:
            return []
        if state.seq - self.last_sell_seq < COOLDOWN_BARS:
            return []
        return self._entry_orders(state, close, prev_close, prev_ema12)

    def _ema_at(self, index, period):
        """Recompute an EMA value at an earlier bar index (cheap: the
        history is at most 1440 bars)."""
        k = 2.0 / (period + 1)
        e = float(self.closes[0])
        for i in range(1, index + 1):
            e = self.closes[i] * k + e * (1.0 - k)
        return e

    def _entry_orders(self, state, close, prev_close, prev_ema12):
        uptrend = self.ema12 > self.ema50
        size_bps = None
        high_prev = self.high60_prev()
        # A: breakout to a new 60-bar high in an uptrend.
        if uptrend and high_prev is not None and close >= high_prev:
            size_bps = ENTRY_FRACTION_BPS
        # B: pullback bounce back above EMA12, still above EMA26.
        elif (
            uptrend
            and prev_close is not None
            and prev_ema12 is not None
            and prev_close < prev_ema12
            and close > self.ema12
            and close > self.ema26
        ):
            size_bps = ENTRY_FRACTION_BPS
        # C: deep dip under EMA26 with a washed-out RSI, EMA50 rising.
        elif (
            uptrend
            and self.ema50_rising()
            and self.rsi < RSI_DIP_MAX
            and (self.ema26 - close) * 10000 // self.ema26 >= DIP_TRIGGER_BPS
        ):
            size_bps = DIP_FRACTION_BPS
        # D: late-window fallback so the entry still meets the 1-trade bar.
        elif (
            state.seq >= FALLBACK_SEQ
            and self.trades_started == 0
            and self.rsi < RSI_FALLBACK_MAX
        ):
            size_bps = FALLBACK_FRACTION_BPS
        if size_bps is None:
            return []
        notional = state.equity * size_bps // 10000
        notional = min(notional, state.cash, state.weight_room(SYMBOL))
        if notional < 1_000_000:  # below the $1 minimum notional
            return []
        return [
            {
                "side": "buy",
                "symbol": SYMBOL,
                "notional_quote_units": notional,
                "max_slippage_bps": MAX_SLIPPAGE_BPS,
            }
        ]

    def _exit_orders(self, state, close):
        holding = state.positions.get(SYMBOL)
        if holding is None or holding.qty <= 0:
            return []
        if self.entry_price is None:
            # Position without a recorded fill (should not happen): use the
            # current close as the reference so the stops still function.
            self.entry_price = close
            self.entry_seq = state.seq
            self.peak_ret_bps = 0
        ret_bps = (close - self.entry_price) * 10000 // self.entry_price
        self.peak_ret_bps = max(self.peak_ret_bps, ret_bps)
        sell = False
        if ret_bps >= TAKE_PROFIT_BPS:
            sell = True
        elif ret_bps <= -STOP_LOSS_BPS:
            sell = True
        elif (
            self.peak_ret_bps >= TRAIL_TRIGGER_BPS
            and ret_bps <= self.peak_ret_bps - TRAIL_GIVEBACK_BPS
        ):
            sell = True
        elif self.ema12 < self.ema26 and ret_bps < 40:
            sell = True
        elif state.seq - self.entry_seq >= MAX_HOLD_BARS:
            sell = True
        if not sell:
            return []
        return [
            {
                "side": "sell",
                "symbol": SYMBOL,
                "qty": holding.qty,
                "max_slippage_bps": MAX_SLIPPAGE_BPS,
            }
        ]


_STRATEGY = Strategy()


def on_batch(state, batch):
    _STRATEGY.apply_fills(batch.get("fills", []), state.seq)
    return _STRATEGY.decide(state, batch)


if __name__ == "__main__":
    makefun_bars.run(on_batch)
