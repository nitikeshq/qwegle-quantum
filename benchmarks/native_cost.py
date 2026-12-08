"""Account for one explicit CX and clean-scratch decomposition of DNF circuits."""

import argparse
import json
from pathlib import Path
from runpy import run_path
from statistics import mean

from qwegle_quantum import QuantumAnalytics, QuantumSampler
from qwegle_quantum.quantum import _circuit

METHODS = {
    "flat": ("frequency", 0),
    "frequency": ("frequency", 4),
    "greedy": ("greedy", 4),
    "learned": ("learned", 4),
}
PAIRED_METRICS = (
    "shots",
    "logical_gate_executions",
    "estimated_cx_executions",
    "peak_logical_qubits",
    "peak_clean_scratch_qubits",
    "peak_decomposed_qubits",
)


def decomposed_circuit(clauses):
    """Return width and per-shot cost for the ideal compiled tape."""
    logical_qubits, _, operations = _circuit(clauses)
    cx = 0
    scratch = 0
    negative_control_x = 0
    for operation, _, control_mask, required in operations:
        if operation != "X":
            continue
        controls = control_mask.bit_count()
        negative_control_x += 2 * (control_mask ^ required).bit_count()
        if controls == 1:
            cx += 1
        elif controls >= 2:
            cx += 6 * (2 * controls - 3)
            scratch = max(scratch, controls - 2)
    return logical_qubits, len(operations), cx, scratch, negative_control_x


def budget(event, certificate, tolerance, confidence):
    partition = certificate.verify(event)
    shots = partition.measurement_budget(tolerance=tolerance, confidence=confidence)
    resources = {
        "shots": sum(shots),
        "logical_gate_executions": 0,
        "estimated_cx_executions": 0,
        "negative_control_x_executions": 0,
        "peak_logical_qubits": 0,
        "peak_clean_scratch_qubits": 0,
        "peak_decomposed_qubits": 0,
        "unresolved_mass": float(partition.unresolved_mass),
    }
    for (_, residual), shot_count in zip(partition.unresolved, shots):
        if shot_count == 0:
            continue
        qubits, gates, cx, scratch, wrappers = decomposed_circuit(residual.clauses)
        resources["logical_gate_executions"] += shot_count * gates
        resources["estimated_cx_executions"] += shot_count * cx
        resources["negative_control_x_executions"] += shot_count * wrappers
        resources["peak_logical_qubits"] = max(resources["peak_logical_qubits"], qubits)
        resources["peak_clean_scratch_qubits"] = max(resources["peak_clean_scratch_qubits"], scratch)
        resources["peak_decomposed_qubits"] = max(resources["peak_decomposed_qubits"], qubits + scratch)
    return resources


def compare(learned, baseline, metric):
    pairs = [(a[metric], b[metric]) for a, b in zip(learned, baseline)]
    return {
        "learned_lower": sum(a < b for a, b in pairs),
        "equal": sum(a == b for a, b in pairs),
        "learned_higher": sum(a > b for a, b in pairs),
        "mean_learned_minus_baseline": mean(a - b for a, b in pairs),
    }


def results(reference):
    source = run_path(str(reference))
    cases = list(source["held_out_events"]())
    logical_budget = source["budget"]
    sampler = QuantumSampler()
    analytics = QuantumAnalytics(sampler=sampler)
    tolerance, confidence = 0.05, 0.95
    by_method = {method: [] for method in METHODS}
    for _, event in cases:
        for method, (strategy, max_splits) in METHODS.items():
            plan = analytics.plan(event, strategy=strategy, max_splits=max_splits)
            row = budget(event, plan, tolerance, confidence)
            original = logical_budget(sampler, event, plan, tolerance, confidence)
            for key in ("shots", "logical_gate_executions", "unresolved_mass"):
                if row[key] != original[key]:
                    raise AssertionError(f"Mismatch with logical benchmark for {key}")
            if row["peak_logical_qubits"] != original["peak_qubits"]:
                raise AssertionError("Mismatch with logical benchmark for peak qubits")
            by_method[method].append(row)

    return {
        "synthetic_events": len(cases),
        "families": sorted({family for family, _ in cases}),
        "max_partition_splits": 4,
        "target_half_width": tolerance,
        "confidence": confidence,
        "model": {
            "connectivity": "Ideal all-to-all CX connectivity, before physical routing or compiler optimization.",
            "controlled_x": "For k=0, use local X and zero CX. For k=1, use one CX. For k>=2, compute a ladder of k-2 conjunctions into clean ancillas, flip the target with one Toffoli, and undo the ladder. This uses 2k-3 exact Toffolis and k-2 clean ancillas. Each Toffoli contributes six CX.",
            "negative_controls": "Conjugate each zero control by two local X gates. The reported wrapper count omits cancellation and is separate from CX.",
            "peak_width": "For each sampled residual circuit add its logical width to the maximum scratch for any of its gates. The extra clean scratch is reused across gates. Take the maximum combined width across sampled residual circuits.",
            "executions": "Multiply each residual circuit's per-shot gate count by its existing fixed shot budget. Counts describe gates through measurement preparation and precede measurement, reset, and device overhead.",
            "toffoli_source": "https://doi.org/10.26421/QIC9.5-6-8",
        },
        "summary": {
            method: {
                **{f"mean_{key}": mean(row[key] for row in rows) for key in rows[0]},
                **{f"max_{key}": max(row[key] for row in rows) for key in PAIRED_METRICS if key.startswith("peak_")},
            }
            for method, rows in by_method.items()
        },
        "paired_learned_vs_baseline": {
            baseline: {
                metric: compare(by_method["learned"], rows, metric)
                for metric in PAIRED_METRICS
            }
            for baseline, rows in by_method.items()
            if baseline != "learned"
        },
    }


def main():
    directory = Path(__file__).resolve().parent
    default_reference = directory / "circuit_budget.py"
    if not default_reference.is_file():
        default_reference = (
            directory.parents[2] / "outputs/qwegle-quantum/benchmarks/circuit_budget.py"
        )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=default_reference,
                        help="path to the unchanged circuit_budget.py")
    args = parser.parse_args()
    if not args.reference.is_file():
        parser.error(f"reference benchmark does not exist: {args.reference}")
    print(json.dumps(results(args.reference), indent=2))


if __name__ == "__main__":
    main()
