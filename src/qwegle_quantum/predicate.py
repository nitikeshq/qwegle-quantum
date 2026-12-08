"""Boolean events over independent fair input bits."""

from dataclasses import dataclass
from typing import Iterable


def normalize(clauses: Iterable[Iterable[int]]) -> tuple[tuple[int, ...], ...]:
    terms = set()
    for clause in clauses:
        literals = frozenset(clause)
        if not literals:
            return ((),)
        if any(-literal in literals for literal in literals):
            continue
        terms.add(literals)

    ordered = sorted(terms, key=lambda term: (len(term), tuple(sorted(term))))
    reduced = []
    for term in ordered:
        if not any(previous <= term for previous in reduced):
            reduced.append(term)
    return tuple(tuple(sorted(term)) for term in reduced)


@dataclass(frozen=True)
class BooleanEvent:
    """An OR of AND clauses. Positive literals mean true, negative mean false.

    Indices start at 1. For example, ((1, -2), (3,)) is
    (bit 1 AND NOT bit 2) OR bit 3.
    """

    n_bits: int
    clauses: tuple[tuple[int, ...], ...]

    def __post_init__(self):
        if type(self.n_bits) is not int or self.n_bits < 1:
            raise ValueError("n_bits must be a positive integer")
        clauses = tuple(tuple(clause) for clause in self.clauses)
        for clause in clauses:
            for literal in clause:
                if type(literal) is not int or not 1 <= abs(literal) <= self.n_bits:
                    raise ValueError("literals must be nonzero signed indices within n_bits")
        object.__setattr__(self, "clauses", normalize(clauses))

    @property
    def variables(self) -> tuple[int, ...]:
        return tuple(sorted({abs(literal) for clause in self.clauses for literal in clause}))

    @property
    def constant(self) -> bool | None:
        if not self.clauses:
            return False
        if self.clauses == ((),):
            return True
        return None

    def restrict(self, literal: int) -> "BooleanEvent":
        """Fix one input bit, with the sign representing its value."""
        if type(literal) is not int or not 1 <= abs(literal) <= self.n_bits:
            raise ValueError("expected a nonzero signed index within n_bits")
        clauses = tuple(
            tuple(value for value in clause if value != literal)
            for clause in self.clauses
            if -literal not in clause
        )
        return BooleanEvent(self.n_bits, clauses)

    def matches(self, assignment: int) -> bool:
        """Evaluate a classical assignment. Bit 1 is the least significant bit."""
        if (
            type(assignment) is not int
            or assignment < 0
            or assignment.bit_length() > self.n_bits
        ):
            raise ValueError("assignment must fit within n_bits")
        return any(
            all(
                bool((assignment >> (abs(literal) - 1)) & 1) == (literal > 0)
                for literal in clause
            )
            for clause in self.clauses
        )
