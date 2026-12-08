# Qwegle Quantum

An embeddable Python library for estimating the probability of Boolean events with a quantum circuit simulator. A trained model proposes splits in the input space. An independent verifier checks which resulting cases are certainly true, certainly false or still unresolved. Only the unresolved cases need sampling.

## Research question

Several failure conditions can overlap. An operator wants to know the probability that **at least one** occurs, for example when a redundant service fails if two components stop or a shared dependency goes down. Adding the separate failure probabilities would count shared outcomes twice. Exact enumeration checks up to `2**n` assignments.

Under a fixed preprocessing budget and confidence target, **how much does verified classical partitioning change the quantum circuit budget, and how much of that difference is due to the trained splitter?** The prototype works with independent, equally likely input bits and a Boolean event expressed as an OR of AND clauses. These are model assumptions. Calibrating real incident probabilities and dependence is a separate requirement for applying this model to an actual system.

## Install and use

Use Python 3.10 or later. The distribution is named `qwegle-qtum`, and Python code imports `qwegle_quantum`. The default backend simulates ideal gates locally with Python's standard library and a default limit of 18 simulated qubits.

Install the [published package on PyPI](https://pypi.org/project/qwegle-qtum/).

```sh
python -m pip install qwegle-qtum
```

To run the benchmarks or work on the library, clone and install the source.

```sh
git clone https://github.com/nitikeshq/qwegle-quantum.git
cd qwegle-quantum
python -m pip install .
```

```python
from qwegle_quantum import BooleanEvent, QuantumAnalytics

analytics = QuantumAnalytics()

# Either the shared dependency is down (bit 1), or both replicas are down
# while the shared dependency is up (bits 2 and 3).
event = BooleanEvent(n_bits=3, clauses=((1,), (-1, 2, 3)))
plan = analytics.plan(event, max_splits=1)
result = analytics.estimate_rate(event, certificate=plan, tolerance=0.05, seed=19)

print(result.probability, (result.lower, result.upper), result.shots)
print(result.decide(0.40))
print(plan.to_dict())
```

Positive literals stand for a set bit. A negative literal requires that bit to be clear. The toy example has an exact probability of `5/8`, so it can be checked by hand.

Pass `sampler=ClassicalSampler()` to use the same estimate and certificate with a classical sampling backend. A custom backend implements `sample(clauses, *, shots, seed)` and returns the number of successful shots. A certificate can be serialized with `to_dict()`, read with `PartitionCertificate.from_dict()`, and checked against the original event with `verify(event)`. Set an absolute `tolerance` for automatic shot allocation or a fixed budget with `shots_per_leaf`.

## Why the bounds hold

Every split replaces one cell with two disjoint cells of equal mass. A leaf at depth `d` therefore has exact mass `2**(-d)`. The verifier requires both children at each split and re-derives each leaf's status from the input event.

If `C` is the mass of certified true cells and the unresolved cells have masses `w[j]` and conditional event probabilities `p[j]`, then the total event probability is `C + sum(w[j] * p[j])`. The deterministic bounds are `C` and `C + sum(w)`. They require zero measurements.

With `s[j]` independent ideal samples in unresolved cell `j`, substitute its observed fraction for `p[j]`. Weighted Hoeffding gives a two-sided radius of `sqrt(log(2 / delta) / 2 * sum(w[j]**2 / s[j]))` at confidence `1 - delta`. The implementation intersects this interval with the deterministic bounds. The partition and shot counts are fixed before any measurements. The result covers the stated ideal sampling model. Real-device noise needs a separately validated error model.

The ridge-regression ranker is trained from seeded synthetic formulas and exact lookahead over the next three splits. It affects branching order only. Its output contributes no probability or confidence claims.

## Reproduce the experiments

```sh
python -m unittest discover -s tests
python benchmarks/split_quality.py
python benchmarks/circuit_budget.py
python benchmarks/native_cost.py
python benchmarks/classical_validation.py
```

On 72 seeded synthetic events, at 95% confidence and a target half-width of five percentage points, the learned partition averaged about 1,925 projected logical gate executions per event. The unsplit circuit averaged 15,191, frequency splitting 3,536, and greedy immediate splitting 3,894. The paired comparisons and the measured example with exact reference probability are in [circuit_budget_results.json](https://github.com/nitikeshq/qwegle-quantum/blob/main/benchmarks/circuit_budget_results.json).

Gate counts are before decomposition to a device's native instructions. A multi-controlled operation counts as one logical gate. Independent quantum flag measurements have the same probability law as classical conditional samples. To establish end-to-end performance, a paper would need native gate counts and timing, realistic event families, and strong classical counters as additional evidence.

The [two-qubit gate estimates](https://github.com/nitikeshq/qwegle-quantum/blob/main/benchmarks/native_cost_results.json) apply an explicit all-to-all CNOT decomposition before device routing. The [validation study](https://github.com/nitikeshq/qwegle-quantum/blob/main/benchmarks/classical_validation_results.json) reports repeated interval coverage, exact enumeration, classical sampling, and a matched classical estimator using the same verified partitions.

## Closest prior work

- [Partial compilation and sampling for anytime model counting](https://arxiv.org/abs/2212.09390)
- [Neuro# learned branching for model counting](https://doi.org/10.1609/aaai.v35i14.17474)
- [Quantum weighted model counting](https://doi.org/10.1007/s42484-024-00209-5)
- [Scalable classical approximate DNF counting](https://doi.org/10.24963/ijcai.2026/244)
