"""Incremental technical indicators.

Each indicator is a small stateful object: call ``update(...)`` once per
candle and it returns the current value, or ``None`` until enough data has
been seen (the warm-up period). Incremental updates make the same code
usable for both backtesting and live trading.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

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


@dataclass
class Zone:
    """A supply or demand zone: the price band a large move originated from.

    ``kind`` is ``"demand"`` (a base under a rally — where buyers showed up) or
    ``"supply"`` (a base above a drop). ``touches`` counts how many candles have
    since traded back into the band; a zone with zero touches is *fresh*.
    """

    kind: str
    low: float
    high: float
    created: int
    touches: int = 0

    @property
    def mid(self) -> float:
        return (self.low + self.high) / 2.0

    def contains(self, price: float) -> bool:
        return self.low <= price <= self.high


class ZoneTracker:
    """Detect supply/demand zones and track their lifecycle, one candle at a time.

    A zone is a *base* — up to ``max_base`` quiet candles, each with a range of
    at most ``base_atr`` ATRs — that price then left in a hurry: the very next
    candle must have a body of at least ``impulse_atr`` ATRs and close clear of
    the base. The base's high/low is the band we expect price to react to when
    it returns, on the theory that the orders which caused the impulse were not
    all filled.

    ``update`` returns the zones that were already published *before* this
    candle, so a strategy can test the current candle against them without ever
    using information from the future. A zone dies when a candle closes through
    its far edge (demand broken by a close below its low, supply by a close
    above its high) or when it goes ``max_age`` candles without being resolved.
    """

    def __init__(self, max_base: int = 3, impulse_atr: float = 1.5,
                 base_atr: float = 0.8, atr_period: int = 14,
                 max_zones: int = 8, max_age: int = 500):
        if max_base < 1:
            raise ValueError("max_base must be >= 1")
        if max_zones < 1:
            raise ValueError("max_zones must be >= 1")
        if impulse_atr <= 0 or base_atr <= 0:
            raise ValueError("impulse_atr and base_atr must be > 0")
        self.max_base = max_base
        self.impulse_atr = impulse_atr
        self.base_atr = base_atr
        self.max_zones = max_zones
        self.max_age = max_age
        self._atr = ATR(atr_period)
        self._recent: deque[Candle] = deque(maxlen=max_base)
        self._zones: list[Zone] = []
        self._index = -1

    @property
    def zones(self) -> list[Zone]:
        """Currently live zones, oldest first."""
        return self._zones

    def update(self, candle: Candle) -> list[Zone]:
        self._index += 1
        atr = self._atr.update(candle)

        # Retire zones this candle closed through, and stale ones.
        self._zones = [z for z in self._zones if self._alive(z, candle)]
        published = list(self._zones)

        # A new zone is only published from the next candle on: this candle is
        # the impulse itself, and price has not had a chance to return yet.
        if atr is not None and atr > 0:
            zone = self._detect(candle, atr)
            if zone is not None:
                self._add(zone)
        self._recent.append(candle)
        return published

    # -- internals -----------------------------------------------------
    def _alive(self, zone: Zone, candle: Candle) -> bool:
        if self._index - zone.created > self.max_age:
            return False
        if zone.kind == "demand":
            return candle.close >= zone.low
        return candle.close <= zone.high

    def _detect(self, candle: Candle, atr: float) -> Zone | None:
        body = candle.close - candle.open
        if abs(body) < self.impulse_atr * atr:
            return None
        base = []
        for prev in reversed(self._recent):
            if prev.high - prev.low > self.base_atr * atr:
                break
            base.append(prev)
        if not base:
            return None
        low = min(c.low for c in base)
        high = max(c.high for c in base)
        if high <= low:
            return None
        # The impulse has to actually leave the base behind.
        if body > 0:
            if candle.close <= high:
                return None
            return Zone("demand", low, high, self._index)
        if candle.close >= low:
            return None
        return Zone("supply", low, high, self._index)

    def _add(self, zone: Zone) -> None:
        # A fresh zone supersedes any same-kind zone it overlaps.
        self._zones = [z for z in self._zones
                       if z.kind != zone.kind
                       or z.high < zone.low or z.low > zone.high]
        self._zones.append(zone)
        if len(self._zones) > self.max_zones:
            del self._zones[:len(self._zones) - self.max_zones]
