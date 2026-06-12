import tempfile
import unittest

from forexbot.backtest import Backtester
from forexbot.dashboard import render_index, render_run_page
from forexbot.data import synthetic_candles
from forexbot.metrics import compute_metrics
from forexbot.store import (load_run, load_runs, record_from_backtest,
                            record_from_walk_forward, save_run)
from forexbot.strategies import MACrossover
from forexbot.validation import walk_forward


def backtest_record():
    result = Backtester(MACrossover(fast=10, slow=30)).run(
        synthetic_candles(n=1500, seed=7))
    return record_from_backtest("ma_crossover", {"fast": 10, "slow": 30},
                                "synthetic", result, compute_metrics(result))


def walk_forward_record():
    candles = synthetic_candles(n=2500, seed=11)
    wf = walk_forward(candles, MACrossover, {"fast": [10], "slow": [30, 60]},
                      train_size=1000, test_size=500)
    return record_from_walk_forward("ma_crossover",
                                    {"fast": [10], "slow": [30, 60]},
                                    "synthetic", wf)


class TestStore(unittest.TestCase):
    def test_save_and_load_roundtrip(self):
        record = backtest_record()
        with tempfile.TemporaryDirectory() as tmp:
            save_run(record, tmp)
            runs = load_runs(tmp)
            self.assertEqual(len(runs), 1)
            self.assertEqual(runs[0]["id"], record["id"])
            loaded = load_run(record["id"], tmp)
            self.assertEqual(loaded["metrics"], record["metrics"])

    def test_path_traversal_ids_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(load_run("../../etc/passwd", tmp))
            self.assertIsNone(load_run("a/b", tmp))

    def test_walk_forward_record_has_stitched_curve_and_folds(self):
        record = walk_forward_record()
        self.assertEqual(record["kind"], "walk_forward")
        self.assertGreater(len(record["folds"]), 0)
        self.assertGreater(len(record["equity_curve"]), 2)
        # Stitched curve must end at initial_equity * (1 + oos_return).
        expected = 10_000.0 * (1.0 + record["metrics"]["total_return"])
        self.assertAlmostEqual(record["equity_curve"][-1][1], expected,
                               places=4)

    def test_curve_is_downsampled(self):
        result = Backtester(MACrossover(fast=10, slow=30)).run(
            synthetic_candles(n=3000, seed=7))
        record = record_from_backtest("ma_crossover", {}, "synthetic",
                                      result, compute_metrics(result))
        self.assertLessEqual(len(record["equity_curve"]), 1000)
        # Endpoints are preserved.
        self.assertEqual(record["equity_curve"][-1][1],
                         result.equity_curve[-1][1])


class TestDashboardPages(unittest.TestCase):
    def test_empty_index(self):
        page = render_index([])
        self.assertIn("No runs recorded yet", page)

    def test_index_lists_runs_and_comparison(self):
        records = [backtest_record(), walk_forward_record()]
        page = render_index(records, selected_ids=[r["id"] for r in records])
        self.assertIn("ma_crossover", page)
        self.assertIn("Comparison", page)
        self.assertIn("walk-fwd OOS", page)
        for record in records:
            self.assertIn(f"/run/{record['id']}", page)

    def test_run_page_backtest(self):
        page = render_run_page(backtest_record())
        for needle in ("Equity curve", "Drawdown", "Trades", "ma_crossover"):
            self.assertIn(needle, page)

    def test_run_page_walk_forward_shows_folds(self):
        page = render_run_page(walk_forward_record())
        self.assertIn("Walk-forward folds", page)
        self.assertIn("OOS return", page)


if __name__ == "__main__":
    unittest.main()
