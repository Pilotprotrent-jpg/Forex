"""Strategy interface and reference strategies.

A strategy receives one candle at a time plus its current position side and
returns a ``Signal`` (or ``None`` to do nothing). Signals are executed by the
backtester at the *next* candle's open, so strategies can never act on
information from the future.

The reference strategies cover the classic style spectrum: trend-following
(MACrossover), mean reversion (RSIReversion), breakout (DonchianBreakout), and
supply/demand zone retests (SupplyDemandZones). They are starting points for
research, not finished edges.
"""
from __future__ import annotations

from dataclasses import dataclass

from .data import Candle
from .indicators import ATR, RSI, SMA, Donchian, Zone, ZoneTracker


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


class SupplyDemandZones(Strategy):
    """Buy the first return to a demand zone, sell the first return to supply.

    Supply/demand trading usually arrives wrapped in stories about
    institutional orders. The mechanical version is testable: find the quiet
    base a large impulse candle left behind (see ``ZoneTracker``), and bet that
    the first time price comes back to that band it turns. Only the *first*
    retest is taken — a zone that has already been worked through has, by this
    logic, had its unfilled orders absorbed.

    Risk is defined by the zone itself: the stop sits ``stop_buffer_atr`` ATRs
    beyond the far edge, and the target is ``reward_risk`` times that distance,
    so the trade either resolves at the stop or the take-profit. Retests that
    would need a stop wider than ``max_stop_atr`` ATRs are skipped rather than
    sized down, because a zone that far away is not the one price reacted to.
    """

    name = "supply_demand"

    def __init__(self, max_base: int = 3, impulse_atr: float = 1.5,
                 base_atr: float = 0.8, atr_period: int = 14,
                 max_zones: int = 8, max_age: int = 500,
                 stop_buffer_atr: float = 0.25, reward_risk: float = 2.0,
                 max_stop_atr: float = 4.0):
        if reward_risk <= 0:
            raise ValueError("reward_risk must be > 0")
        self._tracker = ZoneTracker(max_base=max_base, impulse_atr=impulse_atr,
                                    base_atr=base_atr, atr_period=atr_period,
                                    max_zones=max_zones, max_age=max_age)
        self._atr = ATR(atr_period)
        self._stop_buffer_atr = stop_buffer_atr
        self._reward_risk = reward_risk
        self._max_stop_atr = max_stop_atr

    @staticmethod
    def _traded_into(zone: Zone, candle: Candle) -> bool:
        """True when this candle reached into the zone without closing through it."""
        if zone.kind == "demand":
            return candle.low <= zone.high and candle.close >= zone.low
        return candle.high >= zone.low and candle.close <= zone.high

    def on_candle(self, candle: Candle, position: int) -> Signal | None:
        atr = self._atr.update(candle)
        zones = self._tracker.update(candle)
        if atr is None or atr <= 0:
            return None

        touched = [z for z in zones if self._traded_into(z, candle)]
        fresh = [z for z in touched if z.touches == 0]
        for zone in touched:
            zone.touches += 1
        if position != 0 or not fresh:
            return None

        zone = fresh[-1]  # the newest zone price is in
        buffer = self._stop_buffer_atr * atr
        if zone.kind == "demand":
            direction, stop_price = 1, zone.low - buffer
            stop_distance = candle.close - stop_price
        else:
            direction, stop_price = -1, zone.high + buffer
            stop_distance = stop_price - candle.close
        if stop_distance <= 0 or stop_distance > self._max_stop_atr * atr:
            return None
        return Signal(direction, stop_distance,
                      stop_distance * self._reward_risk)


STRATEGIES: dict[str, type[Strategy]] = {
    MACrossover.name: MACrossover,
    RSIReversion.name: RSIReversion,
    DonchianBreakout.name: DonchianBreakout,
    SupplyDemandZones.name: SupplyDemandZones,
}
