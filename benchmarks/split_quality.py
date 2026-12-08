"""Reproduce held-out DNF split quality with Python entry-point execution.

From the project root run `PYTHONPATH=src python benchmarks/split_quality.py`.
"""

from argparse import ArgumentParser
from collections import Counter
import json
from random import Random

from qwegle_quantum.model import LearnedSplitModel, _lookahead_costs, _synthetic_formula


DEFAULT_SEEDS = (202602, 202603)
TOLERANCE = 1e-12


def benchmark(seeds: tuple[int, ...], examples_per_seed: int) -> dict:
    """Compare first-split regret against the exact bounded lookahead oracle."""
    model = LearnedSplitModel.pretrained()
    totals = Counter()
    regrets = Counter()
    for seed in seeds:
        random = Random(seed)
        for _ in range(examples_per_seed):
            formula = _synthetic_formula(random)
            occurrences = Counter(abs(literal) for clause in formula for literal in clause)
            frequency_choice = min(occurrences, key=lambda variable: (-occurrences[variable], variable))
            learned_choice = model.choose(formula)
            costs = _lookahead_costs(formula)
            best_cost = min(costs.values())
            learned_regret = costs[learned_choice] - best_cost
            frequency_regret = costs[frequency_choice] - best_cost
            regrets["learned"] += learned_regret
            regrets["frequency"] += frequency_regret
            totals["learned_oracle_optimal"] += learned_regret <= TOLERANCE
            totals["frequency_oracle_optimal"] += frequency_regret <= TOLERANCE
            totals["learned_better"] += learned_regret < frequency_regret - TOLERANCE
            totals["frequency_better"] += frequency_regret < learned_regret - TOLERANCE
            totals["equal_cost"] += abs(learned_regret - frequency_regret) <= TOLERANCE

    count = len(seeds) * examples_per_seed
    return {
        "test_seeds": seeds,
        "examples_per_seed": examples_per_seed,
        "examples": count,
        **totals,
        "learned_mean_lookahead_regret": regrets["learned"] / count,
        "frequency_mean_lookahead_regret": regrets["frequency"] / count,
    }


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--examples-per-seed", type=int, default=240)
    args = parser.parse_args()
    if args.examples_per_seed < 1:
        parser.error("--examples-per-seed must be positive")
    print(json.dumps(benchmark(tuple(args.seeds), args.examples_per_seed), indent=2))


if __name__ == "__main__":
    main()
