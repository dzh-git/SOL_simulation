# Binary optimizer implementation and test evidence

`solopt.optimization.optimize` is a standard-library-only binary search engine.
Its only project import is the lightweight shared `MissingResponses` exception.
It does not import configuration, NumPy, HDF5, COMSOL, or electromagnetic fields.
The tests use explicitly labeled mathematical objectives, never synthetic
fields presented as COMSOL results.

## Interface

```python
optimize(initial_patterns, evaluate, algorithm="dbs", iterations=5,
         seed=405, population=12, checkpoint_path=None, resume=False,
         cache_signature="")
```

Initial patterns must be nonempty equal-length binary strings; duplicate
initial strings are removed while preserving order. A single string is accepted
as a one-element initial list. `evaluate(pattern)` must return two finite
efficiencies in `eta` and a finite scalar `score`. The efficiencies and score
are maximized. Only these three scalar values are copied into the cache;
additional callback data, including E/H, are discarded.

`best` is a record `{pattern, eta, score}` or `None`. For scalar methods it is
the highest score ever evaluated, which can differ from SA's current state.
For NSGA-II it is the highest-score representative *within* the nondominated
archive; scalar score does not drive NSGA-II selection. `pareto` contains the
nondominated records among all successful evaluations. `population` reports
the final valid population, or the current pattern for DBS/SA.

The result also includes `status`, `evaluations` (distinct successful scalar
records), `evaluation_attempts` (actual callback invocations), `cache_hits`
(successful or pending cache reuse), `completed_iterations`, `history`,
`pending`, and `unevaluable_count` (the number of currently unavailable unique
candidates). Every history row contains cumulative counts and the best score.

Only `MissingResponses` is caught from the callback. Its candidate and exact
missing response codes are queued, with no invented penalty. Subsequent requests
for that candidate do not call the evaluator again during the same invocation.
Other callback exceptions propagate. Invalid result scalars raise `ValueError`.
If every initial pattern is unavailable, no random population is substituted:
the result has `status="no_evaluable_initial_patterns"`, `best=None`, and zero
completed iterations. Otherwise completion with outstanding requests has
`status="completed_with_pending"`.

## Algorithms and one iteration

- **DBS:** visit each bit once in a seeded shuffled order and immediately accept
  only strictly higher scores. Each iteration is a full pass, not one bit.
- **SA:** propose one random bit flip, accept nonnegative score changes and
  negative changes with probability `exp(delta/T)`. Initial temperature is
  `max(.1*max(abs(initial_score)), 1e-6)`; multiply by .95 each iteration with a
  numerical floor of `1e-300`. The schedule does not depend on total requested
  iterations, enabling exact checkpoint continuation.
- **GA:** two-parent score tournament selection, one-point crossover, independent
  mutation probability `1/N`, and one retained scalar elite. Valid previous
  parents fill population slots when response gaps prevent enough offspring.
- **BPSO:** synchronous global attractor, inertia .729, cognitive and social
  coefficients 1.49445, velocity bounds [-6,6], and sigmoid binary sampling.
  Current positions, velocities, personal bests, and global best are saved.
- **NSGA-II:** true nondominated sorting of the two eta components, normalized
  crowding distance, rank/crowding binary tournaments, and environmental
  selection from combined parents/offspring. It shares crossover and mutation
  with GA but never replaces ranking with the sum of efficiencies or `score`.

Population methods fill missing initial population positions with seeded
random binary candidates, stopping after a bounded attempt budget. No
unavailable candidate enters a population. A small binary search space or
unavailable responses can leave fewer distinct valid members than requested.
These are finite heuristic searches; the mathematical small-space DBS test
does not establish global optimality for physical lens design.

## Checkpoints and resume

JSON checkpoints are atomically replaced on the same filesystem after
initialization and every completed iteration. They retain scalar cache,
pending queue, Pareto archive, history/counters, Python RNG state, and complete
algorithm-specific state. Existing files require `resume=True` or a new path.

On resume, `iterations` is the TOTAL target iteration count, not the number of
extra iterations. Algorithm, seed, initial patterns, population setting,
schema and `cache_signature` must match. The signature must cover every
physics, objective and response interpretation setting affecting cached values;
the optimizer cannot infer those settings from a callback. A smaller target
iteration count is rejected. Successful cached candidates are not reevaluated.

Resume explicitly retries pending candidates once, allowing continuation after
missing database entries are supplied while the signature remains valid.
This retry is recorded as a history event; resolved candidates update the
archive and appropriate current/population/global-best state. A checkpoint
whose initial patterns were all pending can thereby initialize and continue.
Without pending data changes, split and uninterrupted runs return identical
results for all five methods, including cumulative counters and history.

## Actual commands and results

The following commands ran from `SOL_Optimization`. Their full outputs are
preserved next to this document.

1. `python -X utf8 -m pytest -q tests/test_search.py --tb=short -p no:cacheprovider`
   failed 24 tests against the empty module (`optimization_tdd_red.log`), then
   passed 24 tests in 0.58 s (`optimization_tdd_green_01.log`).
2. The same command after adding validation and algorithm behavior cases
   produced 1 expected failure and 26 passes: a noniterable initial input
   raised an unclear `TypeError` (`optimization_tdd_red_02.log`). After the fix
   it passed all 27 tests in 0.64 s (`optimization_tdd_green_02.log`).
3. `python -X utf8 -m pytest -q --tb=short -p no:cacheprovider`
   passed the complete concurrently developed new project suite:
   **68 passed in 3.60 s** (`optimization_full_suite.log`).

The tests cover a completely enumerable four-bit DBS optimum, strict
improvement and deduplication, absence of missing-response penalties, all
initial data unavailable, exception propagation, NSGA-II extreme/Pareto
retention despite adversarial scalar scores, deterministic runs, scalar-only
cache persistence, all-five-algorithm exact RNG/state continuation, signature
rejection before evaluation, pending retry after database completion, SA
downhill acceptance, GA elite survival, and BPSO velocity updates.
