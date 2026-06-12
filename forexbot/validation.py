"""Walk-forward optimization: the honesty layer.

Any strategy can look brilliant on the data it was tuned on. Walk-forward
analysis repeatedly optimizes parameters on a training window and then
evaluates them on the unseen window that follows — the out-of-sample (OOS)
results are the only numbers worth believing.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

from .backtest import Backtester, Trade
from .data import Candle
from .metrics import compute_metrics
from .strategies import Strategy


def param_grid(grid: dict[str, list]) -> list[dict]:
    """Expand {'fast': [10, 20], 'slow': [50]} into a list of param dicts."""
    if not grid:
        return [{}]
    keys = list(grid)
    return [dict(zip(keys, combo)) for combo in itertools.product(*grid.values())]


@dataclass
class Fold:
    train_start: int
    test_start: int
    test_end: int
    best_params: dict
    train_metrics: dict
    test_metrics: dict
    test_trades: list[Trade] = field(repr=False, default_factory=list)
    test_curve: list = field(repr=False, default_factory=list)


@dataclass
class WalkForwardResult:
    folds: list[Fold]

    @property
    def oos_return(self) -> float:
        """Compound return across all out-of-sample windows."""
        total = 1.0
        for fold in self.folds:
            total *= 1.0 + fold.test_metrics["total_return"]
        return total - 1.0

    @property
    def oos_trades(self) -> list[Trade]:
        return [t for fold in self.folds for t in fold.test_trades]

    def summary(self) -> dict:
        trades = self.oos_trades
        wins = [t for t in trades if t.pnl > 0]
        gross_profit = sum(t.pnl for t in wins)
        gross_loss = -sum(t.pnl for t in trades if t.pnl <= 0)
        return {
            "folds": len(self.folds),
            "oos_return": self.oos_return,
            "oos_trades": len(trades),
            "oos_win_rate": len(wins) / len(trades) if trades else 0.0,
            "oos_profit_factor": (gross_profit / gross_loss) if gross_loss > 0
                                  else (float("inf") if gross_profit > 0 else 0.0),
            "avg_oos_sharpe": (
                sum(f.test_metrics["sharpe"] for f in self.folds) / len(self.folds)
                if self.folds else 0.0
            ),
        }


def _run(strategy_cls: type[Strategy], params: dict, candles: list[Candle],
         engine_kwargs: dict):
    engine = Backtester(strategy_cls(**params), **engine_kwargs)
    result = engine.run(candles)
    return result, compute_metrics(result)


def walk_forward(
    candles: list[Candle],
    strategy_cls: type[Strategy],
    grid: dict[str, list],
    train_size: int,
    test_size: int,
    step: int | None = None,
    objective: str = "sharpe",
    engine_kwargs: dict | None = None,
) -> WalkForwardResult:
    """Rolling optimize-then-test over ``candles``.

    For each fold: pick the params with the best ``objective`` on the
    ``train_size`` window, then run them once on the following ``test_size``
    window. Strategies are constructed fresh for every run so no state leaks.
    """
    if train_size < 1 or test_size < 1:
        raise ValueError("train_size and test_size must be >= 1")
    engine_kwargs = engine_kwargs or {}
    combos = param_grid(grid)
    step = step or test_size
    folds: list[Fold] = []

    start = 0
    while start + train_size + test_size <= len(candles):
        train = candles[start:start + train_size]
        test = candles[start + train_size:start + train_size + test_size]

        best_params, best_metrics, best_score = None, None, float("-inf")
        for params in combos:
            _, m = _run(strategy_cls, params, train, engine_kwargs)
            if m[objective] > best_score:
                best_params, best_metrics, best_score = params, m, m[objective]

        test_result, test_metrics = _run(strategy_cls, best_params, test,
                                         engine_kwargs)
        folds.append(Fold(
            train_start=start,
            test_start=start + train_size,
            test_end=start + train_size + test_size,
            best_params=best_params,
            train_metrics=best_metrics,
            test_metrics=test_metrics,
            test_trades=test_result.trades,
            test_curve=test_result.equity_curve,
        ))
        start += step

    return WalkForwardResult(folds=folds)
