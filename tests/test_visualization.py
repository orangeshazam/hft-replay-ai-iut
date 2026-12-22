"""Checks for the replay's training-only price illustration and test windows."""

import math
import unittest

from hft.features import FeatureRow
from hft.visualization import projected_price, training_class_moves, valid_test_observations


class VisualizationTests(unittest.TestCase):
    def test_price_projection_excludes_holdout_moves(self):
        rows = []
        for segment, start_seconds, end_price in (
            ("down", 0, 99.0),
            ("flat", 10, 100.0),
            ("up", 20, 101.0),
            ("test", 30, 200.0),
        ):
            for offset in range(5):
                rows.append(FeatureRow(
                    time_ns=int((start_seconds + offset * 0.25) * 1_000_000_000),
                    segment_id=segment,
                    mid=end_price if offset == 4 else 100.0,
                    values=(),
                ))
        metadata = {
            "horizon_seconds": 1,
            "interval_ms": 250,
            "threshold_bps": 0.1,
            "split_bounds_ns": {"train": [0, 22_000_000_000]},
        }
        moves = training_class_moves(rows, metadata)
        self.assertLess(moves[0], 0)
        self.assertEqual(moves[1], 0)
        self.assertAlmostEqual(moves[2], 10_000 * math.log(101 / 100))
        self.assertAlmostEqual(projected_price(100, 2, moves), 101)

    def test_observations_have_full_history_and_outcome_inside_test(self):
        rows = [FeatureRow(i * 250_000_000, "continuous", 100.0, ()) for i in range(160)]
        metadata = {
            "horizon_seconds": 3,
            "interval_ms": 250,
            "sequence_steps": 21,
            "split_bounds_ns": {"test": [20_000_000_000, 40_000_000_000]},
        }
        observations = valid_test_observations(rows, metadata)
        self.assertEqual(observations, [140])
        self.assertEqual(rows[observations[0] + 12].time_ns, 38_000_000_000)


if __name__ == "__main__":
    unittest.main()
