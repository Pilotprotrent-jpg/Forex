import unittest

from forexbot.data import synthetic_candles
from forexbot.strategies import MACrossover
from forexbot.validation import param_grid, walk_forward


class TestParamGrid(unittest.TestCase):
    def test_cartesian_product(self):
        combos = param_grid({"fast": [10, 20], "slow": [50, 100, 150]})
        self.assertEqual(len(combos), 6)
        self.assertIn({"fast": 10, "slow": 150}, combos)

    def test_empty_grid_yields_defaults(self):
        self.assertEqual(param_grid({}), [{}])


class TestWalkForward(unittest.TestCase):
    def test_fold_layout_and_no_overlap_with_training(self):
        candles = synthetic_candles(n=3500, seed=11)
        result = walk_forward(
            candles, MACrossover,
            grid={"fast": [10], "slow": [30, 60]},
            train_size=1000, test_size=500,
        )
        # (3500 - 1000 - 500) / 500 + 1 = 5 folds
        self.assertEqual(len(result.folds), 5)
        for fold in result.folds:
            self.assertEqual(fold.test_start, fold.train_start + 1000)
            self.assertEqual(fold.test_end, fold.test_start + 500)
            self.assertIn(fold.best_params["slow"], (30, 60))
        summary = result.summary()
        self.assertEqual(summary["folds"], 5)
        self.assertIsInstance(summary["oos_return"], float)

    def test_too_little_data_yields_no_folds(self):
        candles = synthetic_candles(n=100, seed=1)
        result = walk_forward(candles, MACrossover, grid={},
                              train_size=1000, test_size=500)
        self.assertEqual(result.folds, [])


if __name__ == "__main__":
    unittest.main()
