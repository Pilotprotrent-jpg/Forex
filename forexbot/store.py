"""Persist backtest runs as JSON records so the dashboard can browse them.

Every run (single backtest or walk-forward) becomes one JSON file under
``results/`` — a permanent research log of what was tested and how it did.
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone

from .backtest import BacktestResult, Trade
from .validation import WalkForwardResult

DEFAULT_RESULTS_DIR = "results"
MAX_CURVE_POINTS = 1000
MAX_TRADES = 200
_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _downsample(seq: list, max_points: int = MAX_CURVE_POINTS) -> list:
    if len(seq) <= max_points:
        return list(seq)
    step = (len(seq) - 1) / (max_points - 1)
    return [seq[round(i * step)] for i in range(max_points)]


def _curve_json(curve) -> list:
    return [[t.isoformat(), e] for t, e in _downsample(curve)]


def _trades_json(trades: list[Trade]) -> tuple[list[dict], int]:
    closed = [t for t in trades if t.exit_time is not None]
    return [
        {
            "entry_time": t.entry_time.isoformat(),
            "side": t.side,
            "entry_price": t.entry_price,
            "exit_price": t.exit_price,
            "pnl": t.pnl,
            "reason": t.reason,
        }
        for t in closed[-MAX_TRADES:]
    ], len(closed)


def record_from_backtest(strategy: str, params: dict, source: str,
                         result: BacktestResult, metrics: dict) -> dict:
    created = datetime.now(timezone.utc)
    trades, total = _trades_json(result.trades)
    return {
        "id": f"{created:%Y%m%d-%H%M%S%f}-{strategy}",
        "created": created.isoformat(),
        "kind": "backtest",
        "strategy": strategy,
        "params": params,
        "source": source,
        "metrics": metrics,
        "equity_curve": _curve_json(result.equity_curve),
        "trades": trades,
        "total_trades": total,
    }


def record_from_walk_forward(strategy: str, grid: dict, source: str,
                             wf: WalkForwardResult,
                             initial_equity: float = 10_000.0) -> dict:
    created = datetime.now(timezone.utc)
    summary = wf.summary()

    # Stitch fold OOS curves into one compounded out-of-sample equity curve.
    curve: list = []
    running = initial_equity
    for fold in wf.folds:
        if not fold.test_curve:
            continue
        scale = running / fold.test_curve[0][1]
        curve.extend((t, e * scale) for t, e in fold.test_curve)
        running = curve[-1][1]

    oos_trades = wf.oos_trades
    metrics = {
        "total_return": summary["oos_return"],
        "final_equity": running,
        "sharpe": summary["avg_oos_sharpe"],
        "max_drawdown": max(
            (f.test_metrics["max_drawdown"] for f in wf.folds), default=0.0),
        "win_rate": summary["oos_win_rate"],
        "profit_factor": summary["oos_profit_factor"],
        "num_trades": summary["oos_trades"],
        "expectancy": (sum(t.pnl for t in oos_trades) / len(oos_trades)
                       if oos_trades else 0.0),
    }
    trades, total = _trades_json(oos_trades)
    return {
        "id": f"{created:%Y%m%d-%H%M%S%f}-{strategy}-wf",
        "created": created.isoformat(),
        "kind": "walk_forward",
        "strategy": strategy,
        "params": {"grid": grid},
        "source": source,
        "metrics": metrics,
        "equity_curve": _curve_json(curve),
        "trades": trades,
        "total_trades": total,
        "folds": [
            {
                "test_start": f.test_start,
                "test_end": f.test_end,
                "params": f.best_params,
                "train_sharpe": f.train_metrics["sharpe"],
                "oos_return": f.test_metrics["total_return"],
                "oos_sharpe": f.test_metrics["sharpe"],
            }
            for f in wf.folds
        ],
    }


def save_run(record: dict, results_dir: str = DEFAULT_RESULTS_DIR) -> str:
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, f"{record['id']}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(record, fh)
    return path


def load_runs(results_dir: str = DEFAULT_RESULTS_DIR) -> list[dict]:
    if not os.path.isdir(results_dir):
        return []
    runs = []
    for name in os.listdir(results_dir):
        if not name.endswith(".json"):
            continue
        try:
            with open(os.path.join(results_dir, name), encoding="utf-8") as fh:
                runs.append(json.load(fh))
        except (json.JSONDecodeError, OSError):
            continue
    runs.sort(key=lambda r: r.get("created", ""), reverse=True)
    return runs


def load_run(run_id: str,
             results_dir: str = DEFAULT_RESULTS_DIR) -> dict | None:
    if not _ID_RE.match(run_id):  # reject path traversal attempts
        return None
    path = os.path.join(results_dir, f"{run_id}.json")
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)
