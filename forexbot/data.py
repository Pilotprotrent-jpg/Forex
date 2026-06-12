"""Candle data structures, CSV loading, and synthetic data generation."""
from __future__ import annotations

import csv
import math
import random
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone


@dataclass(frozen=True)
class Candle:
    time: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0


def load_csv(path: str, time_format: str | None = None) -> list[Candle]:
    """Load candles from a CSV with columns: time, open, high, low, close[, volume].

    ``time`` may be a unix epoch (seconds) or an ISO-8601 string, unless an
    explicit ``time_format`` (strptime style) is given. Rows are sorted by time.
    """
    candles: list[Candle] = []
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            raw = row["time"].strip()
            if time_format:
                t = datetime.strptime(raw, time_format)
            else:
                try:
                    t = datetime.fromtimestamp(float(raw), tz=timezone.utc)
                except ValueError:
                    t = datetime.fromisoformat(raw)
            if t.tzinfo is None:
                t = t.replace(tzinfo=timezone.utc)
            candles.append(
                Candle(
                    time=t,
                    open=float(row["open"]),
                    high=float(row["high"]),
                    low=float(row["low"]),
                    close=float(row["close"]),
                    volume=float(row.get("volume") or 0.0),
                )
            )
    candles.sort(key=lambda c: c.time)
    return candles


def synthetic_candles(
    n: int = 5000,
    start_price: float = 1.1000,
    seed: int = 42,
    minutes: int = 1,
    sigma: float = 0.0004,
    regime_length: int = 400,
    drift: float = 0.00008,
    start_time: datetime | None = None,
) -> list[Candle]:
    """Generate seeded random-walk candles with alternating trend regimes.

    Useful for demos and tests: deterministic for a given seed, and the
    regime drift gives trend-following strategies something to latch onto.
    This is NOT a substitute for real market data.
    """
    rng = random.Random(seed)
    t = start_time or datetime(2024, 1, 1, tzinfo=timezone.utc)
    step = timedelta(minutes=minutes)
    price = start_price
    candles: list[Candle] = []
    for i in range(n):
        direction = 1 if (i // regime_length) % 2 == 0 else -1
        ret = direction * drift + rng.gauss(0.0, sigma)
        new_price = price * math.exp(ret)
        o, c = price, new_price
        wick = abs(rng.gauss(0.0, sigma)) * price * 0.5
        candles.append(
            Candle(
                time=t,
                open=o,
                high=max(o, c) + wick,
                low=min(o, c) - wick,
                close=c,
                volume=float(rng.randint(50, 500)),
            )
        )
        price = new_price
        t += step
    return candles
