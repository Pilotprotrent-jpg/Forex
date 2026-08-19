#!/usr/bin/env python3
"""Run a backtest or walk-forward analysis from the command line.

Examples:
    python scripts/run_backtest.py --strategy ma_crossover --synthetic 5000
    python scripts/run_backtest.py --strategy donchian_breakout --csv data/EURUSD_M1.csv
    python scripts/run_backtest.py --strategy ma_crossover --synthetic 8000 --walk-forward
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from forexbot.backtest import Backtester
from forexbot.data import load_csv, synthetic_candles
from forexbot.metrics import compute_metrics, format_metrics
from forexbot.report import save_report
from forexbot.store import (record_from_backtest, record_from_walk_forward,
                            save_run)
from forexbot.strategies import STRATEGIES
from forexbot.validation import walk_forward

WF_GRIDS = {
    "ma_crossover": {"fast": [10, 20, 30], "slow": [50, 100, 150]},
    "rsi_reversion": {"period": [7, 14], "oversold": [20.0, 30.0],
                      "overbought": [70.0, 80.0]},
    "donchian_breakout": {"period": [20, 55, 100]},
    "supply_demand": {"impulse_atr": [1.2, 1.5, 2.0],
                      "reward_risk": [1.5, 2.0, 3.0]},
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--strategy", choices=sorted(STRATEGIES), default="ma_crossover")
    parser.add_argument("--csv", help="path to OHLC csv (time,open,high,low,close[,volume])")
    parser.add_argument("--synthetic", type=int, default=5000, metavar="N",
                        help="generate N synthetic candles when no --csv is given")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--equity", type=float, default=10_000.0)
    parser.add_argument("--risk", type=float, default=0.01,
                        help="fraction of equity risked per trade")
    parser.add_argument("--spread", type=float, default=0.0001)
    parser.add_argument("--no-save", action="store_true",
                        help="don't record this run for the dashboard")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--report", metavar="PATH",
                        help="write a self-contained HTML report (open it in a browser)")
    parser.add_argument("--walk-forward", action="store_true",
                        help="run walk-forward optimization instead of a single backtest")
    parser.add_argument("--train", type=int, default=2000, help="walk-forward train window")
    parser.add_argument("--test", type=int, default=1000, help="walk-forward test window")
    args = parser.parse_args()

    candles = load_csv(args.csv) if args.csv else synthetic_candles(
        n=args.synthetic, seed=args.seed)
    source = args.csv or f"synthetic ({len(candles)} candles, seed {args.seed})"
    print(f"Data:     {source}")
    print(f"Strategy: {args.strategy}\n")

    engine_kwargs = dict(initial_equity=args.equity, risk_per_trade=args.risk,
                         spread=args.spread)

    if args.walk_forward:
        result = walk_forward(candles, STRATEGIES[args.strategy],
                              WF_GRIDS[args.strategy], train_size=args.train,
                              test_size=args.test, engine_kwargs=engine_kwargs)
        for fold in result.folds:
            print(f"fold [{fold.test_start}:{fold.test_end}] "
                  f"params={fold.best_params} "
                  f"train_sharpe={fold.train_metrics['sharpe']:.2f} "
                  f"OOS_return={fold.test_metrics['total_return'] * 100:.2f}% "
                  f"OOS_sharpe={fold.test_metrics['sharpe']:.2f}")
        print("\nOut-of-sample summary (the numbers that matter):")
        for key, value in result.summary().items():
            print(f"  {key}: {value:.4f}" if isinstance(value, float) else f"  {key}: {value}")
        if not args.no_save:
            path = save_run(record_from_walk_forward(
                args.strategy, WF_GRIDS[args.strategy], source, result,
                initial_equity=args.equity), args.results_dir)
            print(f"\nRun recorded for the dashboard: {path}")
    else:
        engine = Backtester(STRATEGIES[args.strategy](), **engine_kwargs)
        result = engine.run(candles)
        metrics = compute_metrics(result)
        print(format_metrics(metrics))
        if args.report:
            save_report(args.report, result, metrics,
                        title=f"Backtest: {args.strategy}", subtitle=source)
            print(f"\nHTML report written to {args.report}")
        if not args.no_save:
            path = save_run(record_from_backtest(
                args.strategy, {}, source, result, metrics), args.results_dir)
            print(f"Run recorded for the dashboard: {path}")
        print("\nNote: a single in-sample backtest proves nothing on its own —"
              "\nrerun with --walk-forward before trusting any result.")


if __name__ == "__main__":
    main()
