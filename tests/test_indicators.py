import unittest
from datetime import datetime, timezone

from forexbot.data import Candle
from forexbot.indicators import ATR, EMA, RSI, SMA, Donchian


def candle(o, h, l, c, i=0):
    return Candle(time=datetime(2024, 1, 1, 0, i, tzinfo=timezone.utc),
                  open=o, high=h, low=l, close=c)


class TestSMA(unittest.TestCase):
    def test_warmup_then_exact_values(self):
        sma = SMA(3)
        self.assertIsNone(sma.update(1.0))
        self.assertIsNone(sma.update(2.0))
        self.assertAlmostEqual(sma.update(3.0), 2.0)
        self.assertAlmostEqual(sma.update(6.0), 11.0 / 3.0)


class TestEMA(unittest.TestCase):
    def test_seeded_with_sma_then_smooths(self):
        ema = EMA(3)  # k = 0.5
        self.assertIsNone(ema.update(1.0))
        self.assertIsNone(ema.update(2.0))
        self.assertAlmostEqual(ema.update(3.0), 2.0)
        self.assertAlmostEqual(ema.update(4.0), 3.0)  # 2 + 0.5 * (4 - 2)


class TestRSI(unittest.TestCase):
    def test_all_gains_is_100(self):
        rsi = RSI(5)
        result = None
        for value in range(1, 10):
            result = rsi.update(float(value))
        self.assertEqual(result, 100.0)

    def test_alternating_is_near_50(self):
        rsi = RSI(4)
        values = [10.0, 11.0, 10.0, 11.0, 10.0, 11.0, 10.0, 11.0]
        result = None
        for value in values:
            result = rsi.update(value)
        self.assertTrue(35.0 < result < 65.0)


class TestATR(unittest.TestCase):
    def test_simple_ranges(self):
        atr = ATR(2)
        self.assertIsNone(atr.update(candle(1.0, 1.2, 0.8, 1.0)))  # TR = 0.4
        # TR = max(0.2, |1.2-1.0|, |1.0-1.0|) = 0.2 -> ATR = 0.3
        self.assertAlmostEqual(atr.update(candle(1.0, 1.2, 1.0, 1.1)), 0.3)


class TestDonchian(unittest.TestCase):
    def test_excludes_current_candle(self):
        dc = Donchian(2)
        self.assertIsNone(dc.update(candle(1.0, 1.5, 0.5, 1.0)))
        self.assertIsNone(dc.update(candle(1.0, 1.4, 0.6, 1.0)))
        # Channel covers the two PRIOR candles, not this 2.0-high one.
        upper, lower = dc.update(candle(1.0, 2.0, 0.4, 1.0))
        self.assertAlmostEqual(upper, 1.5)
        self.assertAlmostEqual(lower, 0.5)


if __name__ == "__main__":
    unittest.main()
