"""Strategy interface and reference strategies.

A strategy receives one candle at a time plus its current position side and
returns a ``Signal`` (or ``None`` to do nothing). Signals are executed by the
backtester at the *next* candle's open, so strategies can never act on
information from the future.

The three reference strategies cover the classic style spectrum:
trend-following (MACrossover), mean reversion (RSIReversion), and breakout
(DonchianBreakout). They are starting points for research, not finished edges.
"""
from __future__ import annotations

from dataclasses import dataclass

from .data import Candle
from .indicators import ATR, RSI, SMA, Donchian


@dataclass(frozen=True)
class Signal:
    """Desired position: +1 long, -1 short, 0 flat.

    ``stop_distance`` / ``tp_distance`` are price distances from the entry
    fill (e.g. 0.0020 = 20 pips on EURUSD); the backtester sizes the position
    off the stop distance.
    """

    direction: int
    stop_distance: float | None = None
    tp_distance: float | None = None


class Strategy:
    name = "strategy"

    def on_candle(self, candle: Candle, position: int) -> Signal | None:
        """Process one candle; ``position`` is the engine's current side (-1/0/+1)."""
        raise NotImplementedError


class MACrossover(Strategy):
    """Go long when the fast SMA crosses above the slow SMA, short on the inverse."""

    name = "ma_crossover"

    def __init__(self, fast: int = 20, slow: int = 50, atr_period: int = 14,
                 atr_stop: float = 2.0, atr_tp: float = 4.0):
        if fast >= slow:
            raise ValueError("fast period must be < slow period")
        self._fast = SMA(fast)
        self._slow = SMA(slow)
        self._atr = ATR(atr_period)
        self._atr_stop = atr_stop
        self._atr_tp = atr_tp
        self._prev_diff: float | None = None

    def on_candle(self, candle: Candle, position: int) -> Signal | None:
        atr = self._atr.update(candle)
        fast = self._fast.update(candle.close)
        slow = self._slow.update(candle.close)
        if fast is None or slow is None or atr is None:
            return None
        diff = fast - slow
        prev, self._prev_diff = self._prev_diff, diff
        if prev is None:
            return None
        if prev <= 0.0 < diff:
            return Signal(1, atr * self._atr_stop, atr * self._atr_tp)
        if prev >= 0.0 > diff:
            return Signal(-1, atr * self._atr_stop, atr * self._atr_tp)
        return None


class RSIReversion(Strategy):
    """Fade extremes: long when RSI is oversold, short when overbought, exit at midline."""

    name = "rsi_reversion"

    def __init__(self, period: int = 14, oversold: float = 30.0,
                 overbought: float = 70.0, exit_level: float = 50.0,
                 atr_period: int = 14, atr_stop: float = 3.0):
        self._rsi = RSI(period)
        self._atr = ATR(atr_period)
        self._oversold = oversold
        self._overbought = overbought
        self._exit = exit_level
        self._atr_stop = atr_stop

    def on_candle(self, candle: Candle, position: int) -> Signal | None:
        atr = self._atr.update(candle)
        rsi = self._rsi.update(candle.close)
        if rsi is None or atr is None:
            return None
        if position == 0:
            if rsi < self._oversold:
                return Signal(1, atr * self._atr_stop)
            if rsi > self._overbought:
                return Signal(-1, atr * self._atr_stop)
        elif position == 1 and rsi >= self._exit:
            return Signal(0)
        elif position == -1 and rsi <= self._exit:
            return Signal(0)
        return None


class DonchianBreakout(Strategy):
    """Enter on a close beyond the prior N-bar channel, exit on a midline cross."""

    name = "donchian_breakout"

    def __init__(self, period: int = 55, atr_period: int = 14, atr_stop: float = 2.5):
        self._channel = Donchian(period)
        self._atr = ATR(atr_period)
        self._atr_stop = atr_stop

    def on_candle(self, candle: Candle, position: int) -> Signal | None:
        atr = self._atr.update(candle)
        channel = self._channel.update(candle)
        if channel is None or atr is None:
            return None
        upper, lower = channel
        mid = (upper + lower) / 2.0
        if position == 0:
            if candle.close > upper:
                return Signal(1, atr * self._atr_stop)
            if candle.close < lower:
                return Signal(-1, atr * self._atr_stop)
        elif position == 1 and candle.close < mid:
            return Signal(0)
        elif position == -1 and candle.close > mid:
            return Signal(0)
        return None


STRATEGIES: dict[str, type[Strategy]] = {
    MACrossover.name: MACrossover,
    RSIReversion.name: RSIReversion,
    DonchianBreakout.name: DonchianBreakout,
}
