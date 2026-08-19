import unittest
from datetime import datetime, timedelta, timezone

from forexbot.backtest import Backtester
from forexbot.data import Candle, synthetic_candles
from forexbot.indicators import Zone, ZoneTracker
from forexbot.strategies import SupplyDemandZones

START = datetime(2024, 1, 1, tzinfo=timezone.utc)


def candle(o, h, l, c, i=0):
    return Candle(time=START + timedelta(minutes=i), open=o, high=h, low=l, close=c)


def flat(price, n, start=0, spread=0.1):
    """``n`` quiet candles hovering around ``price``."""
    return [candle(price, price + spread, price - spread, price, start + i)
            for i in range(n)]


def warmup(price=100.0, n=20):
    """Enough quiet candles to seed the 14-period ATR (ATR settles at 0.2)."""
    return flat(price, n)


def feed(tracker, candles):
    published = []
    for c in candles:
        published = tracker.update(c)
    return published


class TestZoneTracker(unittest.TestCase):
    def test_impulse_leaves_a_demand_zone_behind(self):
        tracker = ZoneTracker(max_base=2, impulse_atr=1.5, base_atr=1.0)
        candles = warmup()
        # Two quiet base candles, then a big up candle that closes clear of them.
        candles += flat(100.0, 2, start=20)
        candles += [candle(100.0, 102.0, 99.9, 101.8, 22)]
        feed(tracker, candles)

        self.assertEqual(len(tracker.zones), 1)
        zone = tracker.zones[0]
        self.assertEqual(zone.kind, "demand")
        self.assertAlmostEqual(zone.low, 99.9)
        self.assertAlmostEqual(zone.high, 100.1)

    def test_impulse_down_makes_a_supply_zone(self):
        tracker = ZoneTracker(max_base=2, impulse_atr=1.5, base_atr=1.0)
        candles = warmup()
        candles += flat(100.0, 2, start=20)
        candles += [candle(100.0, 100.1, 98.0, 98.2, 22)]
        feed(tracker, candles)

        self.assertEqual(len(tracker.zones), 1)
        self.assertEqual(tracker.zones[0].kind, "supply")

    def test_zone_is_published_only_from_the_next_candle(self):
        tracker = ZoneTracker(max_base=2, impulse_atr=1.5, base_atr=1.0)
        candles = warmup() + flat(100.0, 2, start=20)
        feed(tracker, candles)
        # The impulse candle itself sees no zone: it is the one creating it.
        self.assertEqual(tracker.update(candle(100.0, 102.0, 99.9, 101.8, 22)), [])
        published = tracker.update(candle(101.8, 102.0, 101.5, 101.6, 23))
        self.assertEqual(len(published), 1)

    def test_quiet_impulse_creates_nothing(self):
        tracker = ZoneTracker(max_base=2, impulse_atr=1.5, base_atr=1.0)
        feed(tracker, warmup() + flat(100.0, 5, start=20))
        self.assertEqual(tracker.zones, [])

    def test_impulse_without_a_quiet_base_creates_nothing(self):
        tracker = ZoneTracker(max_base=2, impulse_atr=1.5, base_atr=1.0)
        candles = warmup()
        # A wide-range candle right before the impulse: no base to mark.
        candles += [candle(100.0, 101.0, 99.0, 100.0, 20),
                    candle(100.0, 102.0, 99.9, 101.8, 21)]
        feed(tracker, candles)
        self.assertEqual(tracker.zones, [])

    def test_close_through_the_far_edge_kills_the_zone(self):
        tracker = ZoneTracker(max_base=2, impulse_atr=1.5, base_atr=1.0)
        candles = warmup() + flat(100.0, 2, start=20)
        candles += [candle(100.0, 102.0, 99.9, 101.8, 22),
                    candle(101.8, 101.9, 100.0, 100.2, 23)]
        feed(tracker, candles)
        self.assertEqual(len(tracker.zones), 1)
        # A close below the zone low means demand failed.
        tracker.update(candle(100.2, 100.3, 99.0, 99.2, 24))
        self.assertEqual(tracker.zones, [])

    def test_zone_expires_with_age(self):
        tracker = ZoneTracker(max_base=2, impulse_atr=1.5, base_atr=1.0, max_age=3)
        candles = warmup() + flat(100.0, 2, start=20)
        candles += [candle(100.0, 102.0, 99.9, 101.8, 22)]
        feed(tracker, candles)
        self.assertEqual(len(tracker.zones), 1)
        feed(tracker, flat(101.8, 3, start=23))
        self.assertEqual(len(tracker.zones), 1)
        tracker.update(candle(101.8, 101.9, 101.7, 101.8, 26))
        self.assertEqual(tracker.zones, [])

    def test_only_max_zones_are_kept(self):
        tracker = ZoneTracker(max_base=1, impulse_atr=1.5, base_atr=1.0, max_zones=2)
        candles = warmup()
        price, i = 100.0, 20
        for _ in range(4):
            candles += flat(price, 1, start=i)
            candles += [candle(price, price + 2.0, price - 0.1, price + 1.8, i + 1)]
            price += 1.8
            i += 2
        feed(tracker, candles)
        self.assertEqual(len(tracker.zones), 2)

    def test_zone_helpers(self):
        zone = Zone("demand", 1.0, 2.0, created=0)
        self.assertAlmostEqual(zone.mid, 1.5)
        self.assertTrue(zone.contains(1.5))
        self.assertFalse(zone.contains(2.5))

    def test_rejects_bad_parameters(self):
        with self.assertRaises(ValueError):
            ZoneTracker(max_base=0)
        with self.assertRaises(ValueError):
            ZoneTracker(max_zones=0)
        with self.assertRaises(ValueError):
            ZoneTracker(impulse_atr=0.0)


class TestSupplyDemandStrategy(unittest.TestCase):
    def _retest_sequence(self):
        """Warm-up, base, up-impulse, then a pullback into the zone."""
        candles = warmup() + flat(100.0, 2, start=20)
        candles += [candle(100.0, 102.0, 99.9, 101.8, 22),
                    candle(101.8, 101.9, 100.5, 100.6, 23),
                    candle(100.6, 100.7, 100.0, 100.05, 24)]
        return candles

    def _run(self, strategy, candles, position=0):
        return [strategy.on_candle(c, position) for c in candles]

    def test_buys_the_first_retest_of_a_demand_zone(self):
        strategy = SupplyDemandZones(max_base=2, impulse_atr=1.5, base_atr=1.0,
                                     stop_buffer_atr=0.5, reward_risk=2.0)
        signals = self._run(strategy, self._retest_sequence())
        entry = signals[-1]
        self.assertIsNotNone(entry)
        self.assertEqual(entry.direction, 1)
        # Stop sits below the zone low (99.9) by 0.5 ATR (ATR ~ 0.2 -> ~0.1).
        self.assertGreater(entry.stop_distance, 100.05 - 99.9)
        self.assertAlmostEqual(entry.tp_distance, entry.stop_distance * 2.0)

    def test_second_retest_is_ignored(self):
        strategy = SupplyDemandZones(max_base=2, impulse_atr=1.5, base_atr=1.0)
        candles = self._retest_sequence()
        candles += [candle(100.05, 100.8, 100.0, 100.7, 25),
                    candle(100.7, 100.8, 100.0, 100.05, 26)]
        signals = self._run(strategy, candles)
        self.assertIsNotNone(signals[-3])   # the first retest fires
        self.assertIsNone(signals[-1])      # the zone is no longer fresh

    def test_no_signal_while_a_position_is_open(self):
        strategy = SupplyDemandZones(max_base=2, impulse_atr=1.5, base_atr=1.0)
        signals = self._run(strategy, self._retest_sequence(), position=1)
        self.assertTrue(all(s is None for s in signals))

    def test_skips_retests_needing_an_oversized_stop(self):
        strategy = SupplyDemandZones(max_base=2, impulse_atr=1.5, base_atr=1.0,
                                     max_stop_atr=0.1)
        signals = self._run(strategy, self._retest_sequence())
        self.assertTrue(all(s is None for s in signals))

    def test_sells_the_first_retest_of_a_supply_zone(self):
        strategy = SupplyDemandZones(max_base=2, impulse_atr=1.5, base_atr=1.0)
        candles = warmup() + flat(100.0, 2, start=20)
        candles += [candle(100.0, 100.1, 98.0, 98.2, 22),
                    candle(98.2, 99.5, 98.1, 99.4, 23),
                    candle(99.4, 100.05, 99.3, 99.95, 24)]
        signals = self._run(strategy, candles)
        entry = signals[-1]
        self.assertIsNotNone(entry)
        self.assertEqual(entry.direction, -1)
        self.assertGreater(entry.stop_distance, 0.0)

    def test_rejects_bad_reward_risk(self):
        with self.assertRaises(ValueError):
            SupplyDemandZones(reward_risk=0.0)

    def test_runs_end_to_end_through_the_backtester(self):
        candles = synthetic_candles(n=3000, seed=7)
        result = Backtester(SupplyDemandZones()).run(candles)
        self.assertGreater(len(result.trades), 0)
        for trade in result.trades:
            self.assertIn(trade.side, (-1, 1))
            self.assertIsNotNone(trade.exit_time)


if __name__ == "__main__":
    unittest.main()
