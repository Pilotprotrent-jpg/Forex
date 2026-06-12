"""Paper-trading loop: run a strategy against a live or simulated candle feed.

The same ``Strategy`` objects used in backtests plug in here unchanged. The
``Broker`` interface is the seam for connecting a real practice account
(e.g. the OANDA v20 REST API: poll ``/v3/instruments/{pair}/candles`` for the
feed and ``/v3/accounts/{id}/orders`` for execution). Always run on a demo /
practice account until a strategy has survived months of forward testing.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Protocol

from .data import Candle
from .strategies import Strategy


@dataclass
class BrokerPosition:
    side: int  # +1 long, -1 short, 0 flat
    units: float
    entry_price: float


class Broker(Protocol):
    def position(self) -> BrokerPosition: ...
    def market_order(self, side: int, units: float,
                     stop_price: float | None = None) -> None: ...
    def close_all(self) -> None: ...
    def equity(self) -> float: ...


class PaperBroker:
    """In-memory broker: fills market orders at the candle close it is fed."""

    def __init__(self, initial_equity: float = 10_000.0, spread: float = 0.0001):
        self._equity = initial_equity
        self._spread = spread
        self._pos = BrokerPosition(0, 0.0, 0.0)
        self._last_price = 0.0
        self.fills: list[str] = []

    def on_price(self, price: float) -> None:
        self._last_price = price

    def position(self) -> BrokerPosition:
        return self._pos

    def equity(self) -> float:
        unrealized = (self._pos.units
                      * (self._last_price - self._pos.entry_price)
                      * self._pos.side)
        return self._equity + unrealized

    def market_order(self, side: int, units: float,
                     stop_price: float | None = None) -> None:
        self.close_all()
        fill = self._last_price + side * self._spread / 2.0
        self._pos = BrokerPosition(side, units, fill)
        self.fills.append(f"open {'long' if side == 1 else 'short'} "
                          f"{units:.0f} @ {fill:.5f}")

    def close_all(self) -> None:
        if self._pos.side == 0:
            return
        fill = self._last_price - self._pos.side * self._spread / 2.0
        pnl = self._pos.units * (fill - self._pos.entry_price) * self._pos.side
        self._equity += pnl
        self.fills.append(f"close @ {fill:.5f} pnl {pnl:+.2f}")
        self._pos = BrokerPosition(0, 0.0, 0.0)


def run_paper_loop(
    strategy: Strategy,
    broker: PaperBroker,
    feed: Iterable[Candle],
    risk_per_trade: float = 0.01,
    default_stop: float = 0.0050,
    log: Callable[[str], None] = print,
) -> None:
    """Drive ``strategy`` over a candle feed, mirroring the backtester's logic.

    ``feed`` can be a list (replay), a generator polling a broker API, or a
    websocket wrapper — anything iterable that yields completed candles.
    """
    for candle in feed:
        broker.on_price(candle.close)
        side = broker.position().side
        signal = strategy.on_candle(candle, side)
        if signal is None or signal.direction == side:
            continue
        if signal.direction == 0:
            broker.close_all()
            log(f"{candle.time} flat | equity {broker.equity():.2f}")
            continue
        stop = signal.stop_distance or default_stop
        units = broker.equity() * risk_per_trade / stop
        broker.market_order(signal.direction, units,
                            stop_price=candle.close - signal.direction * stop)
        log(f"{candle.time} {'long' if signal.direction == 1 else 'short'} "
            f"{units:.0f} units | equity {broker.equity():.2f}")
