"""Classical certificates and finite-sample quantum or classical estimates."""

from collections import Counter, deque
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite, log, log1p, sqrt
from random import Random
from typing import Protocol

from .certificate import Cell, PartitionCertificate
from .model import LearnedSplitModel
from .predicate import BooleanEvent


class Sampler(Protocol):
    def sample(self, clauses: tuple[tuple[int, ...], ...], *, shots: int, seed: int) -> int: ...


class ClassicalSampler:
    """Independent uniform assignments, for comparison with the quantum circuit."""

    def sample(self, clauses: tuple[tuple[int, ...], ...], *, shots: int, seed: int) -> int:
        variables = sorted({abs(literal) for clause in clauses for literal in clause})
        positions = {variable: index + 1 for index, variable in enumerate(variables)}
        mapped = tuple(
            tuple(positions[abs(literal)] if literal > 0 else -positions[abs(literal)]
                  for literal in clause)
            for clause in clauses
        )
        event = BooleanEvent(max(1, len(variables)), mapped)
        rng = Random(seed)
        return sum(event.matches(rng.getrandbits(len(variables))) for _ in range(shots))


@dataclass(frozen=True)
class Measurement:
    path: tuple[int, ...]
    shots: int
    hits: int


@dataclass(frozen=True)
class Estimate:
    probability: float
    lower: float
    upper: float
    confidence: float
    certified_true_mass: Fraction
    unresolved_mass: Fraction
    measurements: tuple[Measurement, ...]
    certificate: PartitionCertificate
    n_bits: int

    @property
    def shots(self) -> int:
        return sum(item.shots for item in self.measurements)

    @property
    def count_interval(self) -> tuple[float, float]:
        """Endpoints scaled to the number of possible bit assignments."""
        return (self.lower * (2 ** self.n_bits), self.upper * (2 ** self.n_bits))

    def decide(self, threshold: float) -> str:
        """Decide whether the event probability is at least threshold."""
        if not isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("threshold must be between zero and one")
        if self.lower >= threshold:
            return "at_or_above"
        if self.upper < threshold:
            return "below"
        return "undetermined"


class QuantumAnalytics:
    """Plan, verify and estimate probabilities of Boolean events.

    The model only selects split variables. Every leaf is checked independently,
    and each unresolved condition is evaluated by the selected sampler.
    """

    def __init__(self, model: LearnedSplitModel | None = None, *, sampler: Sampler | None = None):
        self.model = model if model is not None else LearnedSplitModel.pretrained()
        if sampler is None:
            from .quantum import QuantumSampler

            sampler = QuantumSampler()
        self.sampler = sampler

    def plan(
        self, event: BooleanEvent, *, max_splits: int = 8, strategy: str = "learned"
    ) -> PartitionCertificate:
        """Build a breadth-first, disjoint partition before collecting any samples."""
        if type(max_splits) is not int or max_splits < 0:
            raise ValueError("max_splits must be a nonnegative integer")
        if strategy not in {"learned", "frequency", "greedy"}:
            raise ValueError("strategy must be learned, frequency, or greedy")

        pending = deque([((), event)])
        leaves = []
        splits = 0
        while pending:
            path, restricted = pending.popleft()
            if restricted.constant is not None or splits == max_splits:
                leaves.append(Cell(path, restricted.constant))
                continue
            if strategy == "learned":
                variable = self.model.choose(restricted.clauses)
                if variable not in restricted.variables:
                    raise ValueError("model proposed an invalid split variable")
            elif strategy == "frequency":
                counts = Counter(abs(literal) for clause in restricted.clauses for literal in clause)
                variable = min(counts, key=lambda value: (-counts[value], value))
            else:
                variable = min(
                    restricted.variables,
                    key=lambda value: (
                        sum(restricted.restrict(sign * value).constant is None for sign in (-1, 1)),
                        value,
                    ),
                )
            for literal in (-variable, variable):
                pending.append((path + (literal,), restricted.restrict(literal)))
            splits += 1
        return PartitionCertificate(tuple(leaves))

    def estimate_rate(
        self,
        event: BooleanEvent,
        *,
        certificate: PartitionCertificate | None = None,
        max_splits: int = 8,
        strategy: str = "learned",
        confidence: float = 0.95,
        shots_per_leaf: int = 256,
        tolerance: float | None = None,
        seed: int = 0,
    ) -> Estimate:
        """Estimate the probability using a verified partition and fixed sample budgets.

        A tolerance, if supplied, sets the shot budgets per leaf for the requested
        half-width. Otherwise every unresolved leaf receives shots_per_leaf shots.
        The confidence assumes independent ideal samples under the specified event.
        """
        if not isfinite(confidence) or not 0 < confidence < 1:
            raise ValueError("confidence must be strictly between zero and one")
        if type(shots_per_leaf) is not int or shots_per_leaf < 1:
            raise ValueError("shots_per_leaf must be a positive integer")
        if certificate is None:
            certificate = self.plan(event, max_splits=max_splits, strategy=strategy)
        verified = certificate.verify(event)
        accepted = verified.accepted_mass
        unresolved = verified.unresolved_mass
        lower, upper = float(accepted), float(accepted + unresolved)
        estimate = (lower + upper) / 2
        observations = []
        budget = (
            (shots_per_leaf,) * len(verified.unresolved)
            if tolerance is None
            else verified.measurement_budget(tolerance=tolerance, confidence=confidence)
        )

        if any(budget):
            log_factor = log(2) - log1p(-confidence)
            rng = Random(seed)
            point = accepted
            variance_proxy = Fraction(0)
            for (cell, restricted), shots in zip(verified.unresolved, budget):
                hits = self.sampler.sample(restricted.clauses, shots=shots, seed=rng.getrandbits(32))
                if type(hits) is not int or not 0 <= hits <= shots:
                    raise ValueError("sampler returned an invalid hit count")
                observations.append(Measurement(cell.path, shots, hits))
                point += cell.mass * Fraction(hits, shots)
                variance_proxy += cell.mass ** 2 / shots

            estimate = float(point)
            radius = sqrt(log_factor * float(variance_proxy) / 2)
            lower, upper = max(lower, estimate - radius), min(upper, estimate + radius)

        return Estimate(
            estimate, lower, upper, confidence, accepted, unresolved, tuple(observations),
            certificate, event.n_bits,
        )
