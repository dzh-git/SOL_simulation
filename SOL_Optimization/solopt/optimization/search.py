"""Reproducible binary searches with scalar-only caching and resumable state.

The algorithms know nothing about electromagnetic fields or configuration.
``evaluate`` supplies two efficiencies to maximize and a scalar score for the
single-objective methods. Missing physical responses remain unavailable data;
they are never converted into an invented score or efficiency.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import random
import tempfile

from ..errors import MissingResponses


_ALGORITHMS = {"dbs", "sa", "ga", "bpso", "nsga2"}
_SCHEMA = 1


def _dominates(left, right):
    """Pareto dominance for two objectives, both maximized."""
    return all(a >= b for a, b in zip(left, right)) and any(a > b for a, b in zip(left, right))


def _fronts(patterns, cache):
    """Actual nondominated sorting, independent of scalar fitness scores."""
    remaining = sorted(set(patterns))
    result = []
    while remaining:
        front = [p for p in remaining if not any(
            q != p and _dominates(cache[q]["eta"], cache[p]["eta"]) for q in remaining)]
        result.append(front)
        removed = set(front)
        remaining = [p for p in remaining if p not in removed]
    return result


def _crowding(front, cache):
    """NSGA-II normalized crowding distance, preserving objective extremes."""
    distance = {p: 0. for p in front}
    if len(front) <= 2:
        return {p: math.inf for p in front}
    for objective in range(2):
        ordered = sorted(front, key=lambda p: (cache[p]["eta"][objective], p))
        low, high = cache[ordered[0]]["eta"][objective], cache[ordered[-1]]["eta"][objective]
        if high == low:
            continue
        distance[ordered[0]] = distance[ordered[-1]] = math.inf
        for i in range(1, len(ordered)-1):
            distance[ordered[i]] += (cache[ordered[i+1]]["eta"][objective]
                                     - cache[ordered[i-1]]["eta"][objective])/(high-low)
    return distance


def _nsga_survival(patterns, cache, size):
    """Environmental selection from combined parents and offspring."""
    survivors = []
    for front in _fronts(patterns, cache):
        if len(survivors)+len(front) <= size:
            survivors.extend(front)
        else:
            distances = _crowding(front, cache)
            survivors.extend(sorted(front, key=lambda p: (-distances[p], p))[:size-len(survivors)])
            break
    return survivors


def _scalar_best(patterns, cache):
    """Choose deterministic best score; lexical tie breaking survives JSON reload."""
    return max(patterns, key=lambda p: (cache[p]["score"], p))


def _flip(pattern, position):
    return pattern[:position]+("1" if pattern[position] == "0" else "0")+pattern[position+1:]


def _offspring(first, second, rng):
    """One-point crossover followed by independent mutation probability 1/N."""
    length = len(first)
    point = rng.randrange(1, length) if length > 1 else 1
    child = first[:point]+second[point:]
    return "".join(("1" if bit == "0" else "0") if rng.random() < 1/length else bit for bit in child)


def _tuple_tree(value):
    """Restore the tuple structure expected by random.Random.setstate."""
    return tuple(_tuple_tree(v) for v in value) if isinstance(value, list) else value


def _atomic_json(path, payload):
    """Replace a checkpoint atomically on its own filesystem."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=path.name+".", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


class _Search:
    """Bookkeeping shared by algorithms; only finite scalar records are cached."""

    def __init__(self, initial, evaluate, algorithm, seed, population, signature, checkpoint):
        self.initial = initial
        self.evaluate = evaluate
        self.algorithm = algorithm
        self.seed = seed
        self.population_size = population
        self.signature = signature
        self.checkpoint = checkpoint
        self.rng = random.Random(seed)
        self.cache = {}
        self.pending = {}
        self.archive = []
        self.state = {}
        self.iteration = 0
        self.attempts = 0
        self.cache_hits = 0
        self.history = []

    def value(self, pattern):
        """Memoize successful scalars and unavailable candidates separately."""
        if pattern in self.cache:
            self.cache_hits += 1
            return self.cache[pattern]
        if pattern in self.pending:
            self.cache_hits += 1
            return None
        self.attempts += 1
        try:
            raw = self.evaluate(pattern)
        except MissingResponses as error:
            self.pending[pattern] = {"pattern": pattern, "missing_codes": list(error.codes)}
            return None
        try:
            eta = [float(v) for v in raw["eta"]]
            score = float(raw["score"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("evaluate must return {'eta': [finite, finite], 'score': finite}") from error
        if len(eta) != 2 or not all(math.isfinite(v) for v in eta+[score]):
            raise ValueError("evaluation eta must contain two finite values and score must be finite")
        record = {"eta": eta, "score": score}
        self.cache[pattern] = record
        if not any(_dominates(self.cache[p]["eta"], eta) for p in self.archive):
            self.archive = [p for p in self.archive if not _dominates(eta, self.cache[p]["eta"])]
            self.archive.append(pattern)
        return record

    def best(self):
        if not self.cache:
            return None
        candidates = self.archive if self.algorithm == "nsga2" else self.cache
        pattern = _scalar_best(candidates, self.cache)
        return {"pattern": pattern, **self.cache[pattern]}

    def record_history(self, event="iteration"):
        best = self.best()
        self.history.append({"iteration": self.iteration, "event": event,
                             "evaluations": len(self.cache), "evaluation_attempts": self.attempts,
                             "cache_hits": self.cache_hits, "pending_count": len(self.pending),
                             "best_score": best["score"] if best else None})

    def fill_population(self, patterns):
        length = len(self.initial[0])
        target = min(self.population_size, 1 << length)
        valid = list(dict.fromkeys(patterns))
        attempts = 0
        while len(valid) < target and attempts < max(32, 8*target):
            candidate = format(self.rng.getrandbits(length), f"0{length}b")
            attempts += 1
            if candidate not in valid and self.value(candidate) is not None:
                valid.append(candidate)
        if self.algorithm == "nsga2":
            return _nsga_survival(valid, self.cache, target)
        return sorted(valid, key=lambda p: (self.cache[p]["score"], p), reverse=True)[:target]

    def initialize_algorithm(self):
        initial_valid = [p for p in self.initial if p in self.cache]
        if not initial_valid:
            return False
        best = _scalar_best(initial_valid, self.cache)
        if self.algorithm == "dbs":
            self.state = {"current": best}
        elif self.algorithm == "sa":
            scale = max(abs(self.cache[p]["score"]) for p in initial_valid)
            self.state = {"current": best, "temperature": max(.1*scale, 1e-6)}
        else:
            pop = self.fill_population(initial_valid)
            self.state = {"population": pop}
            if self.algorithm == "bpso":
                self.state.update({"velocity": [[0.]*len(best) for _ in pop],
                                   "personal_best": list(pop),
                                   "global_best": _scalar_best(pop, self.cache)})
        return True

    def step(self):
        if self.algorithm == "dbs":
            positions = list(range(len(self.state["current"])))
            self.rng.shuffle(positions)
            for position in positions:
                current = self.state["current"]
                candidate = _flip(current, position)
                result = self.value(candidate)
                if result is not None and result["score"] > self.cache[current]["score"]:
                    self.state["current"] = candidate
        elif self.algorithm == "sa":
            current = self.state["current"]
            candidate = _flip(current, self.rng.randrange(len(current)))
            result = self.value(candidate)
            if result is not None:
                delta = result["score"]-self.cache[current]["score"]
                if delta >= 0 or self.rng.random() < math.exp(delta/self.state["temperature"]):
                    self.state["current"] = candidate
            self.state["temperature"] = max(1e-300, self.state["temperature"]*.95)
        elif self.algorithm == "bpso":
            self.step_bpso()
        else:
            self.step_genetic()

    def step_bpso(self):
        """Binary PSO with stored velocities and sigmoid position sampling."""
        pop = self.state["population"]
        personal = self.state["personal_best"]
        velocities = self.state["velocity"]
        global_best = self.state["global_best"]
        for particle, current in enumerate(list(pop)):
            proposed = []
            for bit, value in enumerate(current):
                numeric = int(value)
                velocity = (.729*velocities[particle][bit]
                            + 1.49445*self.rng.random()*(int(personal[particle][bit])-numeric)
                            + 1.49445*self.rng.random()*(int(global_best[bit])-numeric))
                velocity = max(-6., min(6., velocity))
                velocities[particle][bit] = velocity
                proposed.append("1" if self.rng.random() < 1/(1+math.exp(-velocity)) else "0")
            candidate = "".join(proposed)
            result = self.value(candidate)
            if result is not None:
                pop[particle] = candidate
                if result["score"] > self.cache[personal[particle]]["score"]:
                    personal[particle] = candidate
        # Synchronous global attractor: every particle used the same old gbest.
        self.state["global_best"] = _scalar_best(personal+[global_best], self.cache)

    def step_genetic(self):
        """Scalar elite GA or actual NSGA-II parent and survivor selection."""
        pop = self.state["population"]
        target = min(self.population_size, 1 << len(pop[0]))
        ranking, distances = {}, {}
        if self.algorithm == "nsga2":
            for rank, front in enumerate(_fronts(pop, self.cache)):
                ranking.update({p: rank for p in front})
                distances.update(_crowding(front, self.cache))

        def select_parent():
            first, second = self.rng.choice(pop), self.rng.choice(pop)
            if self.algorithm == "ga":
                return _scalar_best([first, second], self.cache)
            first_key, second_key = (ranking[first], -distances[first]), (ranking[second], -distances[second])
            if first_key == second_key:
                return self.rng.choice([first, second])
            return first if first_key < second_key else second

        children = []
        for _ in range(max(32, 8*target)):
            candidate = _offspring(select_parent(), select_parent(), self.rng)
            if candidate not in children and self.value(candidate) is not None:
                children.append(candidate)
            if len(children) >= target:
                break
        if self.algorithm == "nsga2":
            self.state["population"] = _nsga_survival(pop+children, self.cache, target)
        else:
            elite = _scalar_best(pop, self.cache)
            ranked_children = sorted(set(children)-{elite},
                                     key=lambda p: (self.cache[p]["score"], p), reverse=True)
            next_pop = [elite]+ranked_children[:target-1]
            # Missing offspring cannot displace valid old parents with penalties.
            for pattern in sorted(pop, key=lambda p: (self.cache[p]["score"], p), reverse=True):
                if len(next_pop) >= target:
                    break
                if pattern not in next_pop:
                    next_pop.append(pattern)
            self.state["population"] = next_pop

    def save(self):
        if self.checkpoint is None:
            return
        _atomic_json(self.checkpoint, {
            "schema": _SCHEMA, "cache_signature": self.signature,
            "algorithm": self.algorithm, "seed": self.seed, "population_size": self.population_size,
            "initial_patterns": self.initial, "completed_iterations": self.iteration,
            "cache": self.cache, "pending": self.pending, "pareto_patterns": self.archive,
            "algorithm_state": self.state, "rng_state": self.rng.getstate(),
            "evaluation_attempts": self.attempts, "cache_hits": self.cache_hits,
            "history": self.history})

    def load(self):
        payload = json.loads(Path(self.checkpoint).read_text(encoding="utf-8"))
        if payload.get("schema") != _SCHEMA:
            raise ValueError("checkpoint schema mismatch")
        if payload.get("cache_signature") != self.signature:
            raise ValueError("checkpoint cache signature mismatch")
        for key, expected in (("algorithm", self.algorithm), ("seed", self.seed),
                              ("population_size", self.population_size), ("initial_patterns", self.initial)):
            if payload.get(key) != expected:
                raise ValueError(f"checkpoint {key} mismatch")
        try:
            self.rng.setstate(_tuple_tree(payload["rng_state"]))
            self.cache = payload["cache"]
            self.pending = payload["pending"]
            self.archive = payload["pareto_patterns"]
            self.state = payload["algorithm_state"]
            self.iteration = payload["completed_iterations"]
            self.attempts = payload["evaluation_attempts"]
            self.cache_hits = payload["cache_hits"]
            self.history = payload["history"]
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("invalid checkpoint state") from error

    def retry_pending(self):
        """Resume explicitly retries missing entries once, without fake values."""
        previous = list(self.pending)
        for pattern in previous:
            del self.pending[pattern]
            self.value(pattern)
        if previous:
            resolved = [p for p in previous if p in self.cache]
            if self.state and resolved:
                if self.algorithm in {"dbs", "sa"}:
                    self.state["current"] = _scalar_best([self.state["current"]]+resolved, self.cache)
                elif self.algorithm == "bpso":
                    self.state["global_best"] = _scalar_best([self.state["global_best"]]+resolved, self.cache)
                elif self.algorithm == "nsga2":
                    self.state["population"] = _nsga_survival(
                        self.state["population"]+resolved, self.cache, self.population_size)
                else:
                    self.state["population"] = sorted(set(self.state["population"]+resolved),
                        key=lambda p: (self.cache[p]["score"], p), reverse=True)[:self.population_size]
            self.record_history("pending_retry")

    def result(self):
        population = self.state.get("population", [self.state["current"]] if "current" in self.state else [])
        status = ("no_evaluable_initial_patterns" if not self.state
                  else "completed_with_pending" if self.pending else "completed")
        return {"algorithm": self.algorithm, "status": status, "best": self.best(),
                "pareto": [{"pattern": p, **self.cache[p]} for p in sorted(self.archive)],
                "population": list(population),
                "evaluations": len(self.cache), "evaluation_attempts": self.attempts,
                "cache_hits": self.cache_hits, "completed_iterations": self.iteration,
                "unevaluable_count": len(self.pending),
                "pending": [self.pending[p] for p in sorted(self.pending)],
                "history": self.history}


def optimize(initial_patterns, evaluate, algorithm="dbs", iterations=5, seed=405,
             population=12, checkpoint_path=None, resume=False, cache_signature=""):
    """Optimize equal-length binary strings, maximizing caller-supplied values.

    DBS visits every bit in a randomized order per pass, accepting strict score
    improvements. SA makes one bit proposal per round with Metropolis acceptance
    and geometric cooling .95. GA uses tournament selection, one-point crossover,
    mutation 1/N, and one elite. BPSO uses .729 inertia, 1.49445 cognitive/social
    coefficients, velocity clipping +/-6, and sigmoid binary sampling. NSGA-II
    maximizes BOTH eta entries by nondominated rank and crowding distance;
    scalar score only chooses a representative of the returned Pareto archive.

    ``iterations`` is the TOTAL requested number of rounds, including saved
    rounds on resume. RNG and all algorithm states are checkpointed after
    initialization and each round. A resume retries pending candidates once;
    successful evaluations are never repeated while cache_signature remains
    unchanged. The signature must identify every physical/objective setting
    affecting values; arbitrary fields in evaluate's result are not retained.

    Only MissingResponses is caught. An all-unavailable initial set terminates
    explicitly with best=None. JSON output contains no synthetic penalties,
    electromagnetic fields, or claims of physical validation.
    """
    try:
        initial = [initial_patterns] if isinstance(initial_patterns, str) else list(initial_patterns)
    except TypeError as error:
        raise ValueError("initial_patterns must be an iterable of binary strings") from error
    if (not initial or any(not isinstance(p, str) or not p or set(p)-{"0", "1"} for p in initial)
            or len({len(p) for p in initial}) != 1):
        raise ValueError("initial_patterns must contain nonempty equal-length binary strings")
    initial = list(dict.fromkeys(initial))
    if algorithm not in _ALGORITHMS:
        raise ValueError(f"algorithm must be one of {sorted(_ALGORITHMS)}")
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 0:
        raise ValueError("iterations must be a nonnegative integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    minimum_population = 2 if algorithm in {"ga", "bpso", "nsga2"} else 1
    if isinstance(population, bool) or not isinstance(population, int) or population < minimum_population:
        raise ValueError(f"population must be an integer >= {minimum_population}")
    if not callable(evaluate) or not isinstance(cache_signature, str):
        raise ValueError("evaluate must be callable and cache_signature must be a string")
    if resume and checkpoint_path is None:
        raise ValueError("resume requires checkpoint_path")
    if not resume and checkpoint_path is not None and Path(checkpoint_path).exists():
        raise ValueError("checkpoint already exists; use resume or a new checkpoint path")
    search = _Search(initial, evaluate, algorithm, seed, population, cache_signature, checkpoint_path)
    if resume:
        search.load()
        if iterations < search.iteration:
            raise ValueError("iterations is smaller than the saved completed_iterations")
        search.retry_pending()
    else:
        for pattern in initial:
            search.value(pattern)
    if not search.state:
        search.initialize_algorithm()
        search.record_history("initialization")
        search.save()
    if not search.state:
        return search.result()
    while search.iteration < iterations:
        search.step()
        search.iteration += 1
        search.record_history()
        search.save()
    # Also persist pending retries when resuming a completed checkpoint.
    search.save()
    return search.result()
