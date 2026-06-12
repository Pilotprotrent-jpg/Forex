import unittest
from datetime import datetime, timedelta, timezone

from forexbot.backtest import Backtester
from forexbot.data import Candle, synthetic_candles
from forexbot.strategies import MACrossover, Signal, Strategy


def make_candles(closes, spread=0.0):
    candles = []
    t = datetime(2024, 1, 1, tzinfo=timezone.utc)
    prev = closes[0]
    for close in closes:
        candles.append(Candle(time=t, open=prev, high=max(prev, close) + spread,
                              low=min(prev, close) - spread, close=close))
        prev = close
        t += timedelta(minutes=1)
    return candles


class OneShotLong(Strategy):
    """Goes long once on the first candle, with an optional fixed stop."""

    def __init__(self, stop_distance=None):
        self.fired = False
        self.stop_distance = stop_distance

    def on_candle(self, candle, position):
        if not self.fired:
            self.fired = True
            return Signal(1, self.stop_distance)
        return None


class TestExecution(unittest.TestCase):
    def test_signal_fills_at_next_open_not_current_close(self):
        candles = make_candles([1.0, 1.1, 1.2, 1.3])
        engine = Backtester(OneShotLong(), spread=0.0, slippage=0.0)
        result = engine.run(candles)
        self.assertEqual(len(result.trades), 1)
        # Signal on candle 0 (close 1.0) must fill at candle 1's open (1.0),
        # and the entry time must be candle 1's time.
        self.assertEqual(result.trades[0].entry_time, candles[1].time)
        self.assertAlmostEqual(result.trades[0].entry_price, candles[1].open)

    def test_spread_and_slippage_make_long_entry_worse(self):
        candles = make_candles([1.0, 1.0, 1.0])
        engine = Backtester(OneShotLong(), spread=0.0002, slippage=0.00005)
        result = engine.run(candles)
        self.assertAlmostEqual(result.trades[0].entry_price, 1.0 + 0.00015)

    def test_stop_loss_loses_about_risk_per_trade(self):
        # Long at 1.0 with a 0.01 stop; price collapses through the stop.
        candles = make_candles([1.0, 1.0, 0.95, 0.95])
        engine = Backtester(OneShotLong(stop_distance=0.01), spread=0.0,
                            slippage=0.0, risk_per_trade=0.02,
                            initial_equity=10_000.0, max_leverage=100.0)
        result = engine.run(candles)
        trade = result.trades[0]
        self.assertEqual(trade.reason, "stop")
        self.assertAlmostEqual(trade.pnl, -200.0, places=4)  # 2% of 10k
        self.assertAlmostEqual(result.final_equity, 9_800.0, places=4)

    def test_open_position_closed_at_end_of_data(self):
        candles = make_candles([1.0, 1.0, 1.0])
        engine = Backtester(OneShotLong(), spread=0.0, slippage=0.0)
        result = engine.run(candles)
        self.assertEqual(result.trades[0].reason, "end_of_data")
        self.assertEqual(len(result.equity_curve), len(candles))

    def test_leverage_cap_limits_units(self):
        candles = make_candles([1.0, 1.0, 1.0])
        engine = Backtester(OneShotLong(stop_distance=0.0001), spread=0.0,
                            slippage=0.0, risk_per_trade=0.01,
                            initial_equity=10_000.0, max_leverage=30.0)
        result = engine.run(candles)
        # Uncapped sizing would be 10k * 0.01 / 0.0001 = 1,000,000 units;
        # the 30x cap allows only 300,000.
        self.assertAlmostEqual(result.trades[0].units, 300_000.0)


class TestStrategyIntegration(unittest.TestCase):
    def test_ma_crossover_trades_on_synthetic_trends(self):
        candles = synthetic_candles(n=3000, seed=7)
        engine = Backtester(MACrossover(fast=10, slow=30))
        result = engine.run(candles)
        self.assertGreater(len(result.trades), 5)
        self.assertGreater(result.final_equity, 0.0)
        # Every closed trade must exit at or after its entry.
        for trade in result.trades:
            if trade.exit_time is not None:
                self.assertGreaterEqual(trade.exit_time, trade.entry_time)

    def test_deterministic_for_same_seed(self):
        candles = synthetic_candles(n=2000, seed=3)
        a = Backtester(MACrossover()).run(candles)
        b = Backtester(MACrossover()).run(candles)
        self.assertEqual(a.final_equity, b.final_equity)
        self.assertEqual(len(a.trades), len(b.trades))


if __name__ == "__main__":
    unittest.main()
