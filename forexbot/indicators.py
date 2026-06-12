"""Incremental technical indicators.

Each indicator is a small stateful object: call ``update(...)`` once per
candle and it returns the current value, or ``None`` until enough data has
been seen (the warm-up period). Incremental updates make the same code
usable for both backtesting and live trading.
"""
from __future__ import annotations

from collections import deque

from .data import Candle


class SMA:
    """Simple moving average over the last ``period`` values."""

    def __init__(self, period: int):
        if period < 1:
            raise ValueError("period must be >= 1")
        self.period = period
        self._window: deque[float] = deque(maxlen=period)
        self._sum = 0.0

    def update(self, value: float) -> float | None:
        if len(self._window) == self.period:
            self._sum -= self._window[0]
        self._window.append(value)
        self._sum += value
        if len(self._window) < self.period:
            return None
        return self._sum / self.period


class EMA:
    """Exponential moving average, seeded with the SMA of the first ``period`` values."""

    def __init__(self, period: int):
        if period < 1:
            raise ValueError("period must be >= 1")
        self.period = period
        self._k = 2.0 / (period + 1)
        self._seed = SMA(period)
        self._value: float | None = None

    def update(self, value: float) -> float | None:
        if self._value is None:
            self._value = self._seed.update(value)
        else:
            self._value += self._k * (value - self._value)
        return self._value


class RSI:
    """Wilder's Relative Strength Index on closing prices."""

    def __init__(self, period: int = 14):
        if period < 1:
            raise ValueError("period must be >= 1")
        self.period = period
        self._prev: float | None = None
        self._gains: list[float] = []
        self._losses: list[float] = []
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None

    def update(self, value: float) -> float | None:
        if self._prev is None:
            self._prev = value
            return None
        change = value - self._prev
        self._prev = value
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._avg_gain is None:
            self._gains.append(gain)
            self._losses.append(loss)
            if len(self._gains) < self.period:
                return None
            self._avg_gain = sum(self._gains) / self.period
            self._avg_loss = sum(self._losses) / self.period
        else:
            p = self.period
            self._avg_gain = (self._avg_gain * (p - 1) + gain) / p
            self._avg_loss = (self._avg_loss * (p - 1) + loss) / p
        if self._avg_loss == 0.0:
            return 100.0
        rs = self._avg_gain / self._avg_loss
        return 100.0 - 100.0 / (1.0 + rs)


class ATR:
    """Wilder's Average True Range, updated from full candles."""

    def __init__(self, period: int = 14):
        if period < 1:
            raise ValueError("period must be >= 1")
        self.period = period
        self._prev_close: float | None = None
        self._trs: list[float] = []
        self._value: float | None = None

    def update(self, candle: Candle) -> float | None:
        if self._prev_close is None:
            tr = candle.high - candle.low
        else:
            tr = max(
                candle.high - candle.low,
                abs(candle.high - self._prev_close),
                abs(candle.low - self._prev_close),
            )
        self._prev_close = candle.close
        if self._value is None:
            self._trs.append(tr)
            if len(self._trs) < self.period:
                return None
            self._value = sum(self._trs) / self.period
        else:
            self._value = (self._value * (self.period - 1) + tr) / self.period
        return self._value


class Donchian:
    """Donchian channel over the previous ``period`` candles (excluding the current one).

    ``update`` returns ``(upper, lower)`` computed from candles seen *before*
    this call, so a close above ``upper`` is a genuine breakout of prior bars.
    """

    def __init__(self, period: int = 20):
        if period < 1:
            raise ValueError("period must be >= 1")
        self.period = period
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)

    def update(self, candle: Candle) -> tuple[float, float] | None:
        if len(self._highs) == self.period:
            channel = (max(self._highs), min(self._lows))
        else:
            channel = None
        self._highs.append(candle.high)
        self._lows.append(candle.low)
        return channel
