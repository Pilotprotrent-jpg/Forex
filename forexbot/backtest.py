"""Event-driven backtester with realistic costs and risk-based position sizing.

Execution model (deliberately conservative):
- Signals generated on a candle's close are filled at the NEXT candle's open,
  so there is no look-ahead.
- Every fill pays half the spread plus slippage; a round trip pays the full
  spread plus slippage twice.
- Stops and take-profits are evaluated against each candle's high/low; when
  both could have been hit inside one candle, the STOP is assumed to hit
  first (worst case).
- Position size = (equity * risk_per_trade) / stop_distance, capped by
  ``max_leverage`` — i.e. you risk a fixed fraction of equity per trade.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from .data import Candle
from .strategies import Signal, Strategy


@dataclass
class Trade:
    side: int  # +1 long, -1 short
    entry_time: datetime
    entry_price: float
    units: float
    exit_time: datetime | None = None
    exit_price: float | None = None
    pnl: float = 0.0
    reason: str = ""  # "signal", "stop", "take_profit", "end_of_data"


@dataclass
class _Position:
    side: int
    entry_price: float
    units: float
    stop_price: float | None
    tp_price: float | None
    trade: Trade


@dataclass
class BacktestResult:
    initial_equity: float
    final_equity: float
    trades: list[Trade]
    equity_curve: list[tuple[datetime, float]] = field(repr=False)

    @property
    def total_return(self) -> float:
        return self.final_equity / self.initial_equity - 1.0


class Backtester:
    def __init__(
        self,
        strategy: Strategy,
        initial_equity: float = 10_000.0,
        risk_per_trade: float = 0.01,
        spread: float = 0.0001,
        slippage: float = 0.00002,
        pip: float = 0.0001,
        default_stop_pips: float = 50.0,
        max_leverage: float = 30.0,
    ):
        self.strategy = strategy
        self.initial_equity = initial_equity
        self.risk_per_trade = risk_per_trade
        self.spread = spread
        self.slippage = slippage
        self.pip = pip
        self.default_stop = default_stop_pips * pip
        self.max_leverage = max_leverage

    # -- fills ---------------------------------------------------------
    def _fill(self, mid: float, side: int, entering: bool) -> float:
        """Worse-than-mid fill: cross half the spread plus slippage.

        Entering a long (or exiting a short) buys at the ask; the inverse
        sells at the bid.
        """
        buying = (side == 1) == entering
        adj = self.spread / 2.0 + self.slippage
        return mid + adj if buying else mid - adj

    # -- core loop -----------------------------------------------------
    def run(self, candles: list[Candle]) -> BacktestResult:
        equity = self.initial_equity
        pos: _Position | None = None
        pending: Signal | None = None
        trades: list[Trade] = []
        curve: list[tuple[datetime, float]] = []

        def close_position(price_mid: float, time: datetime, reason: str,
                           at_exact: float | None = None) -> None:
            nonlocal equity, pos
            assert pos is not None
            exit_price = at_exact if at_exact is not None else self._fill(
                price_mid, pos.side, entering=False)
            pnl = pos.units * (exit_price - pos.entry_price) * pos.side
            equity += pnl
            t = pos.trade
            t.exit_time, t.exit_price, t.pnl, t.reason = time, exit_price, pnl, reason
            pos = None

        def open_position(sig: Signal, mid: float, time: datetime) -> None:
            nonlocal pos
            entry = self._fill(mid, sig.direction, entering=True)
            stop_dist = sig.stop_distance if sig.stop_distance else self.default_stop
            units = (equity * self.risk_per_trade) / stop_dist
            units = min(units, equity * self.max_leverage / entry)
            if units <= 0:
                return
            stop_price = entry - sig.direction * stop_dist
            tp_price = (entry + sig.direction * sig.tp_distance
                        if sig.tp_distance else None)
            trade = Trade(side=sig.direction, entry_time=time,
                          entry_price=entry, units=units)
            trades.append(trade)
            pos = _Position(sig.direction, entry, units, stop_price, tp_price, trade)

        for candle in candles:
            # 1. Execute the signal from the previous close at this open.
            if pending is not None:
                if pos is not None and pos.side != pending.direction:
                    close_position(candle.open, candle.time, "signal")
                if pos is None and pending.direction != 0 and equity > 0:
                    open_position(pending, candle.open, candle.time)
                pending = None

            # 2. Intra-candle stop / take-profit (stop checked first: worst case).
            if pos is not None:
                stop_hit = pos.stop_price is not None and (
                    candle.low <= pos.stop_price if pos.side == 1
                    else candle.high >= pos.stop_price)
                if stop_hit:
                    fill = pos.stop_price - pos.side * self.slippage
                    close_position(candle.close, candle.time, "stop", at_exact=fill)
                else:
                    tp_hit = pos.tp_price is not None and (
                        candle.high >= pos.tp_price if pos.side == 1
                        else candle.low <= pos.tp_price)
                    if tp_hit:
                        close_position(candle.close, candle.time, "take_profit",
                                       at_exact=pos.tp_price)

            # 3. Mark to market.
            unrealized = (pos.units * (candle.close - pos.entry_price) * pos.side
                          if pos is not None else 0.0)
            curve.append((candle.time, equity + unrealized))

            # 4. Ask the strategy what it wants; queue for the next open.
            current_side = pos.side if pos is not None else 0
            sig = self.strategy.on_candle(candle, current_side)
            if sig is not None and sig.direction != current_side:
                pending = sig

        if pos is not None:
            last = candles[-1]
            close_position(last.close, last.time, "end_of_data")
            curve[-1] = (last.time, equity)

        return BacktestResult(
            initial_equity=self.initial_equity,
            final_equity=equity,
            trades=trades,
            equity_curve=curve,
        )
