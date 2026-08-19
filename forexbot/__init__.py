"""forexbot: a zero-dependency forex strategy research and trading framework.

Core pieces:
- data:        Candle type, CSV loading, synthetic data generation
- indicators:  incremental technical indicators (SMA, EMA, RSI, ATR, Donchian,
               supply/demand zone tracking)
- strategies:  Strategy interface and reference strategies
- backtest:    event-driven backtester with spread/slippage and risk sizing
- metrics:     performance statistics (Sharpe, drawdown, win rate, ...)
- validation:  walk-forward optimization and out-of-sample evaluation
- paper:       paper-trading loop skeleton and broker interface
"""

__version__ = "0.1.0"
