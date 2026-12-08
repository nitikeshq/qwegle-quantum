import unittest

from qwegle_quantum import BooleanEvent, QuantumAnalytics, QuantumSampler


class QuantumCircuitTests(unittest.TestCase):
    def test_overlapping_clauses_set_the_flag_once(self):
        sampler = QuantumSampler()
        # (x1 AND x2) OR (x1 AND NOT x3). The shared branch counts once.
        hits = sampler.sample(((1, 2), (1, -3)), shots=8192, seed=79)
        self.assertAlmostEqual(hits / 8192, 3 / 8, delta=0.024)

    def test_conditional_and_direct_circuits_cover_the_same_exact_value(self):
        event = BooleanEvent(3, ((1,), (-1, 2, 3)))
        analytics = QuantumAnalytics()
        direct = analytics.estimate_rate(event, max_splits=0, tolerance=0.04, seed=19)
        partitioned = analytics.estimate_rate(event, max_splits=1, tolerance=0.04, seed=19)
        self.assertGreater(partitioned.shots, 0)
        self.assertLess(partitioned.shots, direct.shots)
        for result in (direct, partitioned):
            self.assertLessEqual(result.lower, 0.625)
            self.assertGreaterEqual(result.upper, 0.625)


if __name__ == "__main__":
    unittest.main()
