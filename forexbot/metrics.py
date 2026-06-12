"""Performance metrics computed from a BacktestResult."""
from __future__ import annotations

import math
from statistics import median

from .backtest import BacktestResult

SECONDS_PER_YEAR = 365.25 * 24 * 3600


def _periods_per_year(curve) -> float:
    """Estimate sampling frequency from the median candle spacing."""
    if len(curve) < 2:
        return 252.0
    gaps = [
        (curve[i + 1][0] - curve[i][0]).total_seconds()
        for i in range(len(curve) - 1)
    ]
    gap = median(g for g in gaps if g > 0)
    return SECONDS_PER_YEAR / gap


def max_drawdown(equity: list[float]) -> float:
    """Largest peak-to-trough decline as a fraction (0.25 = -25%)."""
    peak = -math.inf
    worst = 0.0
    for value in equity:
        peak = max(peak, value)
        if peak > 0:
            worst = max(worst, (peak - value) / peak)
    return worst


def compute_metrics(result: BacktestResult,
                    periods_per_year: float | None = None) -> dict:
    curve = result.equity_curve
    equity = [v for _, v in curve]
    ppy = periods_per_year or _periods_per_year(curve)

    returns = [
        equity[i + 1] / equity[i] - 1.0
        for i in range(len(equity) - 1)
        if equity[i] > 0
    ]
    n = len(returns)
    mean_r = sum(returns) / n if n else 0.0
    var = sum((r - mean_r) ** 2 for r in returns) / (n - 1) if n > 1 else 0.0
    std = math.sqrt(var)
    downside = [r for r in returns if r < 0]
    dvar = sum(r * r for r in downside) / n if n else 0.0
    dstd = math.sqrt(dvar)

    sharpe = (mean_r / std) * math.sqrt(ppy) if std > 0 else 0.0
    sortino = (mean_r / dstd) * math.sqrt(ppy) if dstd > 0 else 0.0

    closed = [t for t in result.trades if t.exit_time is not None]
    wins = [t for t in closed if t.pnl > 0]
    losses = [t for t in closed if t.pnl <= 0]
    gross_profit = sum(t.pnl for t in wins)
    gross_loss = -sum(t.pnl for t in losses)

    years = 0.0
    if len(curve) >= 2:
        years = (curve[-1][0] - curve[0][0]).total_seconds() / SECONDS_PER_YEAR
    cagr = (
        (result.final_equity / result.initial_equity) ** (1.0 / years) - 1.0
        if years > 0 and result.final_equity > 0 else 0.0
    )

    return {
        "total_return": result.total_return,
        "cagr": cagr,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_drawdown(equity),
        "num_trades": len(closed),
        "win_rate": len(wins) / len(closed) if closed else 0.0,
        "profit_factor": (gross_profit / gross_loss) if gross_loss > 0
                          else (math.inf if gross_profit > 0 else 0.0),
        "expectancy": (sum(t.pnl for t in closed) / len(closed)) if closed else 0.0,
        "final_equity": result.final_equity,
    }


def format_metrics(metrics: dict) -> str:
    pct = lambda v: f"{v * 100:.2f}%"
    pf = metrics["profit_factor"]
    rows = [
        ("Final equity", f"{metrics['final_equity']:.2f}"),
        ("Total return", pct(metrics["total_return"])),
        ("CAGR", pct(metrics["cagr"])),
        ("Sharpe", f"{metrics['sharpe']:.2f}"),
        ("Sortino", f"{metrics['sortino']:.2f}"),
        ("Max drawdown", pct(metrics["max_drawdown"])),
        ("Trades", str(metrics["num_trades"])),
        ("Win rate", pct(metrics["win_rate"])),
        ("Profit factor", "inf" if math.isinf(pf) else f"{pf:.2f}"),
        ("Expectancy/trade", f"{metrics['expectancy']:.2f}"),
    ]
    width = max(len(k) for k, _ in rows)
    return "\n".join(f"{k:<{width}}  {v}" for k, v in rows)
