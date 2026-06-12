import unittest

from forexbot.backtest import Backtester
from forexbot.data import synthetic_candles
from forexbot.metrics import compute_metrics
from forexbot.report import render_report
from forexbot.strategies import MACrossover


class TestReport(unittest.TestCase):
    def test_renders_complete_html(self):
        result = Backtester(MACrossover(fast=10, slow=30)).run(
            synthetic_candles(n=2000, seed=7))
        html = render_report(result, compute_metrics(result),
                             title="Backtest: ma_crossover", subtitle="test run")
        self.assertTrue(html.startswith("<!DOCTYPE html>"))
        self.assertIn("</html>", html)
        for section in ("Equity curve", "Drawdown", "Trades",
                        "Backtest: ma_crossover", "<svg", "<table>"):
            self.assertIn(section, html)

    def test_escapes_untrusted_titles(self):
        result = Backtester(MACrossover(fast=10, slow=30)).run(
            synthetic_candles(n=500, seed=7))
        html = render_report(result, compute_metrics(result),
                             title="<script>alert(1)</script>")
        self.assertNotIn("<script>", html)


if __name__ == "__main__":
    unittest.main()
