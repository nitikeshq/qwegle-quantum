"""Compare projected logical circuit budgets at a common error target."""

import json
from random import Random
from statistics import mean

from qwegle_quantum import BooleanEvent, ClassicalSampler, QuantumAnalytics, QuantumSampler


def held_out_events(seed=20261208):
    rng = Random(seed)
    for family in ("distributed_conditions", "shared_dependency", "mixed_short_and_long"):
        for _ in range(24):
            n_bits = 8
            trigger = rng.randint(1, n_bits)
            clauses = []
            for index in range(7):
                candidates = list(range(1, n_bits + 1))
                width = rng.randint(2, 4)
                if family == "shared_dependency" and index < 5:
                    candidates.remove(trigger)
                    clause = (trigger,) + tuple(
                        i * rng.choice((-1, 1)) for i in rng.sample(candidates, width - 1)
                    )
                else:
                    if family == "mixed_short_and_long" and index < 2:
                        width = 1
                    clause = tuple(i * rng.choice((-1, 1)) for i in rng.sample(candidates, width))
                clauses.append(clause)
            yield family, BooleanEvent(n_bits, tuple(clauses))


def budget(sampler, event, certificate, tolerance, confidence):
    verified = certificate.verify(event)
    shots = verified.measurement_budget(tolerance=tolerance, confidence=confidence)
    total_gate_executions = 0
    peak_qubits = 0
    for (_, condition), count in zip(verified.unresolved, shots):
        if count:
            qubits, gates = sampler.resources(condition.clauses)
            peak_qubits = max(peak_qubits, qubits)
            total_gate_executions += count * gates
    return {
        "shots": sum(shots),
        "logical_gate_executions": total_gate_executions,
        "peak_qubits": peak_qubits,
        "unresolved_mass": float(verified.unresolved_mass),
    }


def main():
    tolerance, confidence = 0.05, 0.95
    sampler = QuantumSampler()
    analytics = QuantumAnalytics(sampler=sampler)
    methods = {"flat": "frequency", "frequency": "frequency", "greedy": "greedy", "learned": "learned"}
    rows = {method: [] for method in methods}
    cases = list(held_out_events())
    for _, event in cases:
        truth = sum(event.matches(i) for i in range(2 ** event.n_bits)) / 2 ** event.n_bits
        for method, strategy in methods.items():
            certificate = analytics.plan(
                event, max_splits=0 if method == "flat" else 4, strategy=strategy
            )
            verified = certificate.verify(event)
            if not verified.accepted_mass <= truth <= verified.accepted_mass + verified.unresolved_mass:
                raise AssertionError("deterministic interval missed the exact answer")
            rows[method].append(budget(sampler, event, certificate, tolerance, confidence))

    summary = {
        method: {f"mean_{key}": mean(row[key] for row in results) for key in results[0]}
        for method, results in rows.items()
    }
    comparisons = {}
    for baseline in ("flat", "frequency", "greedy"):
        pairs = [
            (left["logical_gate_executions"], right["logical_gate_executions"])
            for left, right in zip(rows["learned"], rows[baseline])
        ]
        comparisons[baseline] = {
            "learned_lower": sum(a < b for a, b in pairs),
            "equal": sum(a == b for a, b in pairs),
            "learned_higher": sum(a > b for a, b in pairs),
        }

    example = BooleanEvent(3, ((1,), (-1, 2, 3)))
    partition = analytics.plan(example, max_splits=1)
    flat = analytics.estimate_rate(example, max_splits=0, tolerance=tolerance, seed=19)
    hybrid = analytics.estimate_rate(example, certificate=partition, tolerance=tolerance, seed=19)
    classical = QuantumAnalytics(sampler=ClassicalSampler()).estimate_rate(
        example, certificate=partition, tolerance=tolerance, seed=19
    )
    samples = {}
    for name, result in (("direct_circuit", flat), ("partitioned_circuit", hybrid), ("partitioned_cpu", classical)):
        samples[name] = {
            "estimate": result.probability,
            "interval": [result.lower, result.upper],
            "shots": result.shots,
        }

    print(json.dumps({
        "synthetic_events": len(cases),
        "families": sorted({family for family, _ in cases}),
        "max_partition_splits": 4,
        "target_half_width": tolerance,
        "confidence": confidence,
        "logical_resource_estimates": summary,
        "paired_logical_gate_execution_comparisons": comparisons,
        "actual_ideal_circuit_example": {"exact_probability": 0.625, **samples},
    }, indent=2))


if __name__ == "__main__":
    main()
