# Forex — strategy research & trading bot framework

A zero-dependency Python framework for researching, validating, and
paper-trading forex strategies. Everything runs on the standard library
(Python 3.10+), so it works anywhere with no installs.

## A straight word about edge

The goal of this project is to find a real, durable edge. To get there it has
to be built on what is actually true about markets:

- **Nobody — including the best hedge funds — predicts every minute.** Top
  quant funds win with small statistical edges (think 51–55% on well-chosen
  bets), brutal cost control, and risk management that keeps them alive long
  enough for the edge to compound.
- **Minute-level FX is mostly noise plus spread.** A strategy that ignores
  spread and slippage will look amazing in a backtest and lose money live.
  This backtester charges you the spread on every trade on purpose.
- **The #1 killer of retail algos is overfitting.** Any strategy can be tuned
  to look perfect on past data. The only numbers worth believing are
  **out-of-sample** results — which is why walk-forward validation is a core
  module here, not an afterthought.

The edge this framework gives you is *process*: test ideas fast, with honest
costs, and let the out-of-sample data kill bad strategies before they cost
real money.

## Quick start

```bash
# Single backtest on synthetic data (demo)
python scripts/run_backtest.py --strategy ma_crossover --synthetic 5000

# Open the research dashboard in your browser (every run above is recorded)
python scripts/dashboard.py        # then visit http://127.0.0.1:8000

# Generate a visual HTML report (open the file in any browser)
python scripts/run_backtest.py --strategy ma_crossover --synthetic 5000 --report report.html

# The real workflow: walk-forward optimization, judged out-of-sample
python scripts/run_backtest.py --strategy ma_crossover --synthetic 8000 --walk-forward

# Supply/demand zone retests
python scripts/run_backtest.py --strategy supply_demand --synthetic 8000 --walk-forward

# On real data (CSV with columns: time,open,high,low,close[,volume])
python scripts/run_backtest.py --strategy donchian_breakout --csv data/EURUSD_M1.csv

# Run the test suite
python -m unittest discover -s tests
```

Free historical FX data sources to put in `data/`: Dukascopy (tick-level),
HistData.com (M1 bars), or your broker's practice API (e.g. OANDA v20).

## What's here

| Module | Purpose |
|---|---|
| `forexbot/data.py` | `Candle` type, CSV loader, seeded synthetic data generator |
| `forexbot/indicators.py` | Incremental SMA, EMA, RSI, ATR, Donchian, supply/demand `ZoneTracker` — same code for backtest & live |
| `forexbot/strategies.py` | `Strategy` interface + 4 reference strategies (trend, mean-reversion, breakout, supply/demand) |
| `forexbot/backtest.py` | Event-driven backtester: next-open fills, spread + slippage, stop-first intra-candle logic, risk-based sizing with a leverage cap |
| `forexbot/metrics.py` | Sharpe, Sortino, max drawdown, win rate, profit factor, expectancy, CAGR |
| `forexbot/validation.py` | Walk-forward optimization with out-of-sample reporting |
| `forexbot/report.py` | Self-contained HTML reports: equity curve, drawdown, metric cards, trade log |
| `forexbot/store.py` | JSON research log: every backtest/walk-forward run saved under `results/` |
| `forexbot/dashboard.py` | Local web dashboard (`scripts/dashboard.py`): browse runs, view details, overlay equity curves to compare strategies |
| `forexbot/paper.py` | Paper-trading loop + `Broker` interface for wiring a practice account |

### Supply and demand zones

`supply_demand` turns the usual institutional-order-flow story into something
testable. `ZoneTracker` marks a **zone** wherever price left a quiet *base* in a
hurry: up to `max_base` candles each ranging less than `base_atr` ATRs, followed
immediately by a candle whose body spans at least `impulse_atr` ATRs and closes
clear of the base. A base under a rally is **demand**, a base above a drop is
**supply**, and the base's high/low is the band price is expected to react to on
its way back.

The strategy takes only the **first** retest of a zone — after that the zone has,
by this logic, had its unfilled orders absorbed. Risk comes from the zone itself:
the stop sits `stop_buffer_atr` ATRs beyond the far edge and the target is
`reward_risk` times that distance, so every trade resolves at its stop or its
take-profit. A zone dies when a candle closes through its far edge, or after
`max_age` candles.

Zones are strictly historical: they are built from candles that have already
closed, and a zone is not visible to the strategy until the candle *after* the
impulse that created it.

Because the trigger is rare, expect a low trade count — on synthetic data it
lands well under the ~100 out-of-sample trades the checklist below asks for.
Feed it real data over a long period before drawing any conclusion.

### Anti-lookahead guarantees

- Signals computed on a candle's close fill at the **next** candle's open.
- Donchian channels exclude the current candle.
- When a stop and take-profit both fall inside one candle, the **stop** is
  assumed to hit first (worst case).
- Supply/demand zones are published one candle after the impulse that forms
  them, so a zone can never be traded on the bar that created it.
- Walk-forward constructs a fresh strategy per run so no state leaks between
  train and test windows.

## Writing your own strategy

```python
from forexbot.strategies import Strategy, Signal
from forexbot.indicators import EMA, ATR

class MyIdea(Strategy):
    name = "my_idea"

    def __init__(self):
        self._ema = EMA(100)
        self._atr = ATR(14)

    def on_candle(self, candle, position):
        ema = self._ema.update(candle.close)
        atr = self._atr.update(candle)
        if ema is None or atr is None:
            return None
        if position == 0 and candle.close > ema:
            return Signal(1, stop_distance=2 * atr)   # long, 2-ATR stop
        if position == 1 and candle.close < ema:
            return Signal(0)                          # go flat
        return None
```

Register it in `STRATEGIES` in `forexbot/strategies.py` and it's available to
the CLI, the backtester, walk-forward, and the paper trader.

### The discipline checklist for any new idea

1. Backtest with realistic spread for your pair and timeframe.
2. Run walk-forward. If out-of-sample profit factor < ~1.2 or results flip
   sign between folds, the idea is probably noise — discard it.
3. Check trade count: fewer than ~100 OOS trades means the stats are not
   significant yet.
4. Paper trade it forward for weeks before risking a cent.
5. Never risk more than 1–2% of equity per trade. Survival precedes profit.

## Roadmap

- [ ] Real data ingestion scripts (Dukascopy / HistData download + cleaning)
- [ ] Session & time-of-day filters (London/NY overlap is where FX moves)
- [ ] Multi-pair portfolio backtests with correlation-aware risk
- [ ] Monte Carlo trade-reshuffling for drawdown confidence intervals
- [ ] ML feature pipeline with purged walk-forward CV (the only honest way to ML a market)
- [ ] OANDA v20 practice-account broker implementation for live paper trading

## Disclaimer

This is research software. Forex trading carries substantial risk of loss;
most retail FX traders lose money. Nothing here is financial advice, and no
backtest — however good — guarantees future results.
