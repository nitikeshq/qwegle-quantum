import json
import math
import unittest
from fractions import Fraction

from qwegle_quantum import BooleanEvent, Cell, ClassicalSampler, PartitionCertificate, QuantumAnalytics


class ScriptedSampler:
    def __init__(self, hits):
        self.hits = iter(hits)
        self.calls = []

    def sample(self, clauses, *, shots, seed):
        self.calls.append((clauses, shots))
        return next(self.hits)


class AnalyticsTests(unittest.TestCase):
    def setUp(self):
        self.event = BooleanEvent(3, ((1,), (-1, 2, 3)))
        self.certificate = PartitionCertificate(
            (Cell((1,), True), Cell((-1,), None))
        )

    def test_verify_serialized_certificate_and_count_exact_small_case(self):
        encoded = json.loads(json.dumps(self.certificate.to_dict()))
        verified = PartitionCertificate.from_dict(encoded).verify(self.event)
        self.assertEqual(verified.accepted_mass, Fraction(1, 2))
        self.assertEqual(verified.unresolved_mass, Fraction(1, 2))
        self.assertEqual(verified.unresolved[0][1].clauses, ((2, 3),))
        self.assertEqual(sum(self.event.matches(i) for i in range(8)), 5)

    def test_verifier_rejects_missing_duplicate_overlapping_and_false_leaves(self):
        bad = [
            (Cell((1,), True),),
            (Cell((1,), True), Cell((1,), True)),
            (Cell((), None), Cell((1,), True), Cell((-1,), None)),
            (Cell((1,), False), Cell((-1,), None)),
            (Cell((1,), True), Cell((-2,), None)),
        ]
        for cells in bad:
            with self.subTest(cells=cells), self.assertRaises(ValueError):
                PartitionCertificate(cells).verify(self.event)

    def test_measurement_combines_exact_and_sampled_mass(self):
        sampler = ScriptedSampler([64])
        result = QuantumAnalytics(sampler=sampler).estimate_rate(
            self.event, certificate=self.certificate
        )
        self.assertEqual(result.probability, 0.625)
        self.assertEqual(result.shots, 256)
        self.assertEqual(sampler.calls, [(((2, 3),), 256)])
        radius = 0.5 * math.sqrt(math.log(40) / (2 * 256))
        self.assertAlmostEqual(result.upper, 0.625 + radius)
        self.assertEqual(result.decide(0.5), "at_or_above")
        self.assertEqual(result.decide(0.625), "undetermined")
        self.assertEqual(result.decide(0.9), "below")
        self.assertLessEqual(result.count_interval[0], 5)
        self.assertGreaterEqual(result.count_interval[1], 5)

    def test_structural_bound_can_replace_sampling(self):
        sampler = ScriptedSampler([])
        result = QuantumAnalytics(sampler=sampler).estimate_rate(
            self.event, certificate=self.certificate, tolerance=0.25
        )
        self.assertEqual((result.lower, result.upper, result.shots), (0.5, 1.0, 0))
        self.assertFalse(sampler.calls)

    def test_requested_tolerance_holds_with_unequal_partition_weights(self):
        event = BooleanEvent(4, ((1, 2), (-1, 3, 4)))
        certificate = PartitionCertificate(
            (Cell((1, 2), True), Cell((1, -2), False), Cell((-1,), None))
        )
        estimate = QuantumAnalytics(sampler=ClassicalSampler()).estimate_rate(
            event, certificate=certificate, tolerance=0.04
        )
        self.assertLessEqual(estimate.upper - estimate.lower, 0.08 + 1e-12)

    def test_every_strategy_yields_a_valid_certificate(self):
        analytics = QuantumAnalytics(sampler=ClassicalSampler())
        event = BooleanEvent(5, ((1, -2), (2, 4), (-3, 5), (1, 3, 4)))
        for strategy in ("frequency", "greedy", "learned"):
            certificate = analytics.plan(event, max_splits=10, strategy=strategy)
            partition = certificate.verify(event)
            exact = Fraction(sum(event.matches(i) for i in range(32)), 32)
            self.assertLessEqual(partition.accepted_mass, exact)
            self.assertLessEqual(exact, partition.accepted_mass + partition.unresolved_mass)
