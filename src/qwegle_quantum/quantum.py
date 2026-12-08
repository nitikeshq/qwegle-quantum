"""A local ideal simulator for reversible Boolean event circuits."""

from math import fsum, sqrt
from random import Random

from .predicate import BooleanEvent


def _circuit(clauses: tuple[tuple[int, ...], ...]):
    raw = tuple(tuple(clause) for clause in clauses)
    n = max((abs(literal) for clause in raw for literal in clause), default=1)
    event = BooleanEvent(max(1, n), raw)
    wires = {variable: bit for bit, variable in enumerate(event.variables)}
    flag = len(wires)
    gates = [("H", bit, 0, 0) for bit in wires.values()]

    def clause_gate(term, target):
        mask = sum(1 << wires[abs(literal)] for literal in term)
        positive = sum(1 << wires[literal] for literal in term if literal > 0)
        return ("X", target, mask, positive)

    if event.constant is not None:
        if event.constant:
            gates.append(("X", flag, 0, 0))
        return flag + 1, flag, gates
    if len(event.clauses) == 1:
        gates.append(clause_gate(event.clauses[0], flag))
        return flag + 1, flag, gates

    clause_gates = [
        clause_gate(term, flag + offset) for offset, term in enumerate(event.clauses, start=1)
    ]
    clause_mask = ((1 << len(clause_gates)) - 1) << (flag + 1)
    gates.extend(clause_gates)
    gates.append(("X", flag, 0, 0))
    gates.append(("X", flag, clause_mask, 0))
    gates.extend(reversed(clause_gates))
    return flag + len(clause_gates) + 1, flag, gates


class QuantumSampler:
    """Execute an ideal statevector circuit, then sample its flag.

    This standard-library backend executes Hadamard and reversible
    controlled-X gates on amplitudes. It needs no quantum account.
    """

    def __init__(self, *, max_qubits: int = 18):
        if type(max_qubits) is not int or max_qubits < 1:
            raise ValueError("max_qubits must be a positive integer")
        self.max_qubits = max_qubits

    def resources(self, clauses: tuple[tuple[int, ...], ...]) -> tuple[int, int]:
        """Return (qubits, logical gates before native decomposition)."""
        qubits, _, gates = _circuit(clauses)
        return qubits, len(gates)

    def probability(self, clauses: tuple[tuple[int, ...], ...]) -> float:
        """Compute the ideal flag-one probability by simulating circuit gates."""
        qubits, flag, gates = _circuit(clauses)
        if qubits > self.max_qubits:
            raise ValueError(
                f"The residual circuit needs {qubits} qubits; this simulator limit is "
                f"{self.max_qubits}. Increase the split budget or use a different sampler."
            )
        size = 1 << qubits
        state = [0.0] * size
        state[0] = 1.0
        inverse_sqrt_two = 1 / sqrt(2)
        for operation, target, mask, required in gates:
            bit = 1 << target
            for block in range(0, size, bit * 2):
                for first in range(block, block + bit):
                    if first & mask != required:
                        continue
                    second = first + bit
                    left, right = state[first], state[second]
                    if operation == "H":
                        state[first] = (left + right) * inverse_sqrt_two
                        state[second] = (left - right) * inverse_sqrt_two
                    else:
                        state[first], state[second] = right, left
        flag_bit = 1 << flag
        return min(1.0, fsum(amplitude ** 2 for index, amplitude in enumerate(state) if index & flag_bit))

    def sample(self, clauses: tuple[tuple[int, ...], ...], *, shots: int, seed: int) -> int:
        """Return the number of successful flag measurements in the given shots."""
        if type(shots) is not int or shots < 1:
            raise ValueError("shots must be a positive integer")
        probability = self.probability(clauses)
        rng = Random(seed)
        return sum(rng.random() < probability for _ in range(shots))
