"""Verifiable partitions independent of the model or execution backend."""

from dataclasses import dataclass
from fractions import Fraction
from math import ceil, isfinite, log, log1p, sqrt

from .predicate import BooleanEvent


@dataclass(frozen=True)
class Cell:
    path: tuple[int, ...]
    outcome: bool | None

    @property
    def mass(self) -> Fraction:
        return Fraction(1, 2 ** len(self.path))


@dataclass(frozen=True)
class VerifiedPartition:
    """Exact accepted mass and the cells that remain to be estimated."""

    accepted_mass: Fraction
    unresolved: tuple[tuple[Cell, BooleanEvent], ...]

    @property
    def unresolved_mass(self) -> Fraction:
        return sum((cell.mass for cell, _ in self.unresolved), Fraction(0))

    def measurement_budget(self, *, tolerance: float, confidence: float = 0.95) -> tuple[int, ...]:
        """Fixed shot counts per unresolved leaf, in verification order.

        Zero means the deterministic bounds already meet the target half-width.
        """
        if not isfinite(tolerance) or not 0 < tolerance <= 1:
            raise ValueError("tolerance must be greater than zero and at most one")
        if not isfinite(confidence) or not 0 < confidence < 1:
            raise ValueError("confidence must be strictly between zero and one")
        mass = self.unresolved_mass
        if mass / 2 <= tolerance:
            return (0,) * len(self.unresolved)
        scale = sqrt((log(2) - log1p(-confidence)) * float(mass) / 2) / tolerance
        budget = []
        for cell, _ in self.unresolved:
            shots = float(cell.mass) * scale * scale
            if not isfinite(shots):
                raise ValueError("tolerance requires more shots than can be represented")
            budget.append(max(1, ceil(shots)))
        return tuple(budget)


@dataclass(frozen=True)
class PartitionCertificate:
    cells: tuple[Cell, ...]

    def to_dict(self) -> dict:
        return {
            "schema": 1,
            "cells": [{"path": list(cell.path), "outcome": cell.outcome} for cell in self.cells],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "PartitionCertificate":
        """Decode a certificate. Call verify with the event before using it."""
        try:
            if type(data["schema"]) is not int or data["schema"] != 1:
                raise ValueError("unsupported certificate schema")
            cells = tuple(Cell(tuple(item["path"]), item["outcome"]) for item in data["cells"])
        except (KeyError, TypeError) as err:
            raise ValueError("invalid certificate data") from err
        return cls(cells)

    def verify(self, event: BooleanEvent) -> VerifiedPartition:
        """Require a complete, disjoint split tree and independently check every leaf."""
        leaves = {}
        edges: dict[tuple[int, ...], set[int]] = {}
        for cell in self.cells:
            if cell.outcome is not None and type(cell.outcome) is not bool:
                raise ValueError("outcome must be true, false, or null")
            if any(type(literal) is not int or literal == 0 for literal in cell.path):
                raise ValueError("invalid signed index in path")
            if cell.path in leaves:
                raise ValueError("duplicate certificate leaf")
            leaves[cell.path] = cell
            for depth, literal in enumerate(cell.path):
                edges.setdefault(cell.path[:depth], set()).add(literal)

        accepted = Fraction(0)
        unresolved = []
        stack = [((), event)]
        while stack:
            path, restricted = stack.pop()
            cell = leaves.get(path)
            children = edges.get(path)
            if cell is not None:
                if children:
                    raise ValueError("certificate contains overlapping leaves")
                if cell.outcome is not restricted.constant:
                    raise ValueError("certificate outcome does not match the restricted event")
                if cell.outcome is True:
                    accepted += cell.mass
                elif cell.outcome is None:
                    unresolved.append((cell, restricted))
                continue
            if not children or len(children) != 2:
                raise ValueError("certificate must cover both sides of every split")
            negative, positive = sorted(children)
            if negative != -positive or positive not in restricted.variables:
                raise ValueError("invalid split variable")
            stack.append((path + (positive,), restricted.restrict(positive)))
            stack.append((path + (negative,), restricted.restrict(negative)))
        return VerifiedPartition(accepted, tuple(unresolved))
