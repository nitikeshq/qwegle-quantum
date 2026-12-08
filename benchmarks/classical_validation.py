"""Coverage and work counts for three DNF probability estimators.

Install qwegle-quantum, or set PYTHONPATH to its src directory, and run
`python benchmarks/classical_validation.py > benchmarks/classical_validation_results.json`.
The classical coverage estimator is the first-witness construction of
Karp, Luby and Madras (1989), with an additive Hoeffding budget here.
"""

from argparse import ArgumentParser
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import accumulate
import json
from math import ceil, isfinite, log, log1p, sqrt
from random import Random
from statistics import mean

from qwegle_quantum import BooleanEvent, QuantumAnalytics, QuantumSampler
from qwegle_quantum.model import _synthetic_formula


FORMULA_SEEDS = (202602, 202603)
TRIAL_SEED = 20771321
METHODS = ("iid_monte_carlo", "karp_luby_coverage", "certified_classical_partition", "certified_ideal_circuit")


@dataclass(frozen=True)
class Observation:
    estimate: float
    lower: float
    upper: float
    samples: int
    clause_checks: int | None


class CachedIdealSampler:
    """Reuse exact ideal-circuit flag probabilities across repeated trials."""

    def __init__(self):
        self.quantum = QuantumSampler()
        self.probabilities: dict[tuple[tuple[int, ...], ...], float] = {}

    def sample(self, clauses, *, shots: int, seed: int) -> int:
        if clauses not in self.probabilities:
            self.probabilities[clauses] = self.quantum.probability(clauses)
        probability = self.probabilities[clauses]
        rng = Random(seed)
        return sum(rng.random() < probability for _ in range(shots))


class CountedClassicalSampler:
    """Sample the same certified leaves classically and count predicate work."""

    def __init__(self):
        self.programs = {}
        self.clause_checks = 0

    def sample(self, clauses, *, shots: int, seed: int) -> int:
        if clauses not in self.programs:
            n_bits = max((abs(literal) for term in clauses for literal in term), default=0)
            self.programs[clauses] = n_bits, clause_masks(clauses)
        n_bits, masks = self.programs[clauses]
        rng = Random(seed)
        hits = 0
        for _ in range(shots):
            hit, checked = first_match(rng.getrandbits(n_bits), masks)
            hits += hit
            self.clause_checks += checked
        return hits


def clause_masks(clauses):
    return tuple(
        (
            sum(1 << (abs(literal) - 1) for literal in clause),
            sum(1 << (literal - 1) for literal in clause if literal > 0),
        )
        for clause in clauses
    )


def first_match(assignment: int, masks) -> tuple[bool, int]:
    for inspected, (mask, required) in enumerate(masks, start=1):
        if (assignment & mask) == required:
            return True, inspected
    return False, len(masks)


def hoeffding_width(samples: int, scale: float, log_factor: float) -> float:
    return scale * sqrt(log_factor / (2 * samples))


def iid_trial(n_bits: int, masks, samples: int, log_factor: float, seed: int) -> Observation:
    rng = Random(seed)
    hits = checks = 0
    for _ in range(samples):
        hit, inspected = first_match(rng.getrandbits(n_bits), masks)
        hits += hit
        checks += inspected
    estimate = hits / samples
    width = hoeffding_width(samples, 1.0, log_factor)
    return Observation(estimate, max(0.0, estimate - width), min(1.0, estimate + width), samples, checks)


def coverage_trial(n_bits: int, masks, weights, scale: float, samples: int, log_factor: float, seed: int) -> Observation:
    """Sample satisfying clause/assignment pairs, accepting only first witnesses."""
    rng = Random(seed)
    hits = checks = 0
    for _ in range(samples):
        selected = bisect_right(weights, rng.randrange(weights[-1]))
        mask, required = masks[selected]
        assignment = (rng.getrandbits(n_bits) & ~mask) | required
        # The sampled clause holds by construction, so only earlier clauses
        # need evaluation. Each satisfying assignment has one first witness.
        for index in range(selected):
            earlier_mask, earlier_required = masks[index]
            checks += 1
            if assignment & earlier_mask == earlier_required:
                break
        else:
            hits += 1
    estimate = scale * hits / samples
    width = hoeffding_width(samples, scale, log_factor)
    lower = min(1.0, max(0.0, estimate - width))
    upper = min(1.0, estimate + width)
    return Observation(estimate, lower, upper, samples, checks)


def summarize(result):
    observations, truth = zip(*result)
    errors = [observation.estimate - exact for observation, exact in result]
    passed = [observation.lower - 1e-14 <= exact <= observation.upper + 1e-14 for observation, exact in result]
    measured_passed = [covered for covered, observation in zip(passed, observations) if observation.samples]
    sample_counts = [observation.samples for observation in observations]
    clause_checks = [observation.clause_checks for observation in observations if observation.clause_checks is not None]
    return {
        "covered": sum(passed),
        "trials": len(truth),
        "empirical_coverage": mean(passed),
        "covered_when_sampled": sum(measured_passed),
        "trials_with_samples": len(measured_passed),
        "mean_interval_width": mean(observation.upper - observation.lower for observation in observations),
        "root_mean_squared_error": sqrt(mean(error * error for error in errors)),
        "mean_signed_error": mean(errors),
        "mean_samples_per_trial": mean(sample_counts),
        "min_samples_per_trial": min(sample_counts),
        "max_samples_per_trial": max(sample_counts),
        "mean_classical_clause_checks_per_trial": mean(clause_checks) if clause_checks else None,
    }


def benchmark(examples_per_seed: int, trials: int, max_splits: int, tolerance: float, confidence: float) -> dict:
    sampler = CachedIdealSampler()
    library = QuantumAnalytics(sampler=sampler)
    classical_sampler = CountedClassicalSampler()
    classical_library = QuantumAnalytics(sampler=classical_sampler)
    trial_rng = Random(TRIAL_SEED)
    classical_trial_rng = Random(TRIAL_SEED ^ 0x49534944)
    log_factor = log(2.0) - log1p(-confidence)
    iid_budget = ceil(log_factor / (2 * tolerance**2))
    outcomes = defaultdict(list)
    formulas = []
    for formula_seed in FORMULA_SEEDS:
        generation_rng = Random(formula_seed)
        for formula_index in range(examples_per_seed):
            clauses = _synthetic_formula(generation_rng)
            n_bits = max(abs(literal) for clause in clauses for literal in clause)
            event = BooleanEvent(n_bits, clauses)
            masks = clause_masks(event.clauses)
            exact_hits = checks = 0
            for assignment in range(1 << n_bits):
                matched, inspected = first_match(assignment, masks)
                if matched != event.matches(assignment):
                    raise AssertionError("the mask evaluator differs from the exact library predicate")
                exact_hits += matched
                checks += inspected
            exact = Fraction(exact_hits, 1 << n_bits)
            weights = tuple(accumulate(1 << (n_bits - len(term)) for term in event.clauses))
            scale = weights[-1] / (1 << n_bits)
            coverage_budget = max(1, ceil(log_factor * scale**2 / (2 * tolerance**2)))
            certificate = library.plan(event, max_splits=max_splits)
            verified = certificate.verify(event)
            allocations = verified.measurement_budget(tolerance=tolerance, confidence=confidence)
            active = [
                sampler.quantum.resources(restricted.clauses)
                for (_, restricted), shots in zip(verified.unresolved, allocations)
                if shots
            ]
            full_qubits, full_gates = sampler.quantum.resources(event.clauses)
            formulas.append({
                "seed": formula_seed,
                "index": formula_index,
                "n_bits": n_bits,
                "clauses": event.clauses,
                "exact_probability": str(exact),
                "exact_assignments": 1 << n_bits,
                "exact_clause_checks": checks,
                "clause_mass_sum": scale,
                "unresolved_mass": float(verified.unresolved_mass),
                "full_circuit_qubits": full_qubits,
                "full_circuit_logical_gates": full_gates,
                "active_leaf_circuits": len(active),
                "active_max_qubits": max((qubits for qubits, _ in active), default=0),
                "active_max_logical_gates": max((gates for _, gates in active), default=0),
            })
            for _ in range(trials):
                iid = iid_trial(n_bits, masks, iid_budget, log_factor, trial_rng.getrandbits(64))
                klm = coverage_trial(n_bits, masks, weights, scale, coverage_budget, log_factor, trial_rng.getrandbits(64))
                result = library.estimate_rate(event, certificate=certificate, tolerance=tolerance, confidence=confidence, seed=trial_rng.getrandbits(64))
                certified = Observation(result.probability, result.lower, result.upper, result.shots, None)
                prior_checks = classical_sampler.clause_checks
                classical_result = classical_library.estimate_rate(
                    event, certificate=certificate, tolerance=tolerance,
                    confidence=confidence, seed=classical_trial_rng.getrandbits(64),
                )
                classical_partition = Observation(
                    classical_result.probability, classical_result.lower, classical_result.upper,
                    classical_result.shots, classical_sampler.clause_checks - prior_checks,
                )
                assert classical_partition.samples == certified.samples
                for name, observation in zip(METHODS, (iid, klm, classical_partition, certified)):
                    if observation.upper - observation.lower > 2 * tolerance + 1e-12:
                        raise AssertionError(f"{name} produced an interval wider than the target")
                    outcomes[name].append((observation, float(exact)))

    measurable = [record for record in formulas if record["active_leaf_circuits"]]
    return {
        "settings": {
            "formula_seeds": FORMULA_SEEDS,
            "formula_examples_per_seed": examples_per_seed,
            "trial_seed": TRIAL_SEED,
            "independent_trials_per_formula": trials,
            "learned_max_splits": max_splits,
            "additive_tolerance": tolerance,
            "nominal_two_sided_confidence": confidence,
            "assumptions": "Fixed individual shot budgets; independent Bernoulli samples within and across leaves in the ideal model; equal independent input bits. Coverage rates are descriptive over the seeded synthetic trials.",
            "work_units": "IID samples are fresh full assignments; Karp–Luby samples are weighted clause/assignment proposals; certified samples are either classical residual assignments or ideal flag shots. A clause check tests one whole conjunction via masks. Counts exclude planning, preprocessing, oracle synthesis and simulator runtime; logical gates are before decomposition.",
            "coverage_method": "For total clause mass S, sample a clause proportional to mass and then an assignment conditioned on that clause. Count the proposal only for the first satisfied clause. S times the acceptance rate is the raw unbiased point estimate; interval clipped to [0,1].",
        },
        "exact_reference": {
            "formulas": len(formulas),
            "mean_assignments_per_formula": mean(row["exact_assignments"] for row in formulas),
            "mean_clause_checks_per_formula": mean(row["exact_clause_checks"] for row in formulas),
        },
        "methods": {name: summarize(outcomes[name]) for name in METHODS},
        "resources": {
            "outer_formulas_with_active_circuits": len(measurable),
            "active_leaf_circuits_across_formulas": sum(row["active_leaf_circuits"] for row in formulas),
            "distinct_ideal_circuit_simulations": len(sampler.probabilities),
            "full_oracle_max_qubits": max(row["full_circuit_qubits"] for row in formulas),
            "active_leaf_max_qubits": max((row["active_max_qubits"] for row in measurable), default=0),
            "full_oracle_max_logical_gates": max(row["full_circuit_logical_gates"] for row in formulas),
            "active_leaf_max_logical_gates": max((row["active_max_logical_gates"] for row in measurable), default=0),
        },
        "formulas": formulas,
    }


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--examples-per-seed", type=int, default=20)
    parser.add_argument("--trials", type=int, default=64)
    parser.add_argument("--max-splits", type=int, default=4)
    parser.add_argument("--tolerance", type=float, default=0.05)
    parser.add_argument("--confidence", type=float, default=0.95)
    args = parser.parse_args()
    if args.examples_per_seed < 1 or args.trials < 1 or args.max_splits < 0:
        parser.error("example and trial counts must be positive, and max-splits must be nonnegative")
    if not isfinite(args.tolerance) or not 0 < args.tolerance < 0.5:
        parser.error("tolerance must be strictly between zero and 0.5")
    if not isfinite(args.confidence) or not 0 < args.confidence < 1:
        parser.error("confidence must be strictly between zero and one")
    print(json.dumps(benchmark(args.examples_per_seed, args.trials, args.max_splits, args.tolerance, args.confidence), indent=2))


if __name__ == "__main__":
    main()
