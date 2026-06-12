import unittest
from datetime import datetime, timedelta, timezone

from forexbot.backtest import BacktestResult, Trade
from forexbot.metrics import compute_metrics, max_drawdown


def make_result(equities, trades=None):
    t0 = datetime(2024, 1, 1, tzinfo=timezone.utc)
    curve = [(t0 + timedelta(days=i), e) for i, e in enumerate(equities)]
    return BacktestResult(initial_equity=equities[0], final_equity=equities[-1],
                          trades=trades or [], equity_curve=curve)


def closed_trade(pnl):
    t = datetime(2024, 1, 1, tzinfo=timezone.utc)
    return Trade(side=1, entry_time=t, entry_price=1.0, units=1.0,
                 exit_time=t + timedelta(hours=1), exit_price=1.0, pnl=pnl)


class TestMaxDrawdown(unittest.TestCase):
    def test_known_drawdown(self):
        # Peak 120 -> trough 90 is a 25% drawdown.
        self.assertAlmostEqual(max_drawdown([100, 120, 90, 130]), 0.25)

    def test_monotonic_rise_has_zero_drawdown(self):
        self.assertEqual(max_drawdown([100, 110, 120]), 0.0)


class TestComputeMetrics(unittest.TestCase):
    def test_trade_stats(self):
        trades = [closed_trade(100.0), closed_trade(-50.0), closed_trade(100.0),
                  closed_trade(-50.0)]
        metrics = compute_metrics(make_result([10_000, 10_100], trades))
        self.assertAlmostEqual(metrics["win_rate"], 0.5)
        self.assertAlmostEqual(metrics["profit_factor"], 2.0)
        self.assertAlmostEqual(metrics["expectancy"], 25.0)
        self.assertEqual(metrics["num_trades"], 4)

    def test_total_return_and_drawdown(self):
        metrics = compute_metrics(make_result([10_000, 12_000, 9_000, 11_000]))
        self.assertAlmostEqual(metrics["total_return"], 0.10)
        self.assertAlmostEqual(metrics["max_drawdown"], 0.25)

    def test_flat_curve_has_zero_sharpe(self):
        metrics = compute_metrics(make_result([10_000, 10_000, 10_000]))
        self.assertEqual(metrics["sharpe"], 0.0)


if __name__ == "__main__":
    unittest.main()
