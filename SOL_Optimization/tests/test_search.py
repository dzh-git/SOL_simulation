"""Analytic optimization tests only: none of these scores are COMSOL data."""
import json
import itertools

import pytest

from solopt.errors import MissingResponses
import solopt.optimization.search as search


def analytic_count_ones(pattern):
    """Explicit mathematical test objective, with no physical efficiency claim."""
    ones = pattern.count("1")
    return {"eta": [ones/len(pattern), (ones/len(pattern))**2], "score": float(ones)}


def test_dbs_improves_to_enumerable_binary_optimum_and_deduplicates():
    calls = []

    def evaluate(pattern):
        calls.append(pattern)
        return analytic_count_ones(pattern)

    result = search.optimize(["0000", "0000"], evaluate, iterations=3, seed=405)
    all_scores = [analytic_count_ones("".join(p))["score"]
                  for p in itertools.product("01", repeat=4)]
    assert result["best"]["pattern"] == "1111"
    assert result["best"]["score"] == max(all_scores)
    assert len(calls) == len(set(calls)) == result["evaluations"]
    scores = [row["best_score"] for row in result["history"]]
    assert scores == sorted(scores)


def test_missing_candidates_are_pending_without_numerical_penalties():
    calls = []

    def evaluate(pattern):
        calls.append(pattern)
        if pattern != "00":
            raise MissingResponses([pattern])
        return {"eta": [0., 0.], "score": -5.}

    result = search.optimize(["00"], evaluate, iterations=3)
    assert result["best"] == {"pattern": "00", "eta": [0., 0.], "score": -5.}
    assert result["evaluations"] == 1
    assert result["unevaluable_count"] == 2
    assert {entry["pattern"] for entry in result["pending"]} == {"01", "10"}
    assert len(calls) == len(set(calls)) == 3


def test_all_unavailable_initial_patterns_stop_with_no_best():
    def evaluate(pattern):
        raise MissingResponses(["010"])

    result = search.optimize(["00", "01", "00"], evaluate, algorithm="ga", iterations=4)
    assert result["status"] == "no_evaluable_initial_patterns"
    assert result["best"] is None
    assert result["completed_iterations"] == 0
    assert result["evaluations"] == 0 and result["unevaluable_count"] == 2


def test_evaluation_errors_other_than_missing_responses_propagate():
    def broken(pattern):
        raise RuntimeError("analytic evaluator broken")

    with pytest.raises(RuntimeError, match="evaluator broken"):
        search.optimize(["00"], broken)


def test_nsga2_preserves_extremes_by_rank_and_crowding_not_scalar_score():
    objectives = {"00": ([3., 0.], -100.), "11": ([0., 3.], -100.),
                  "01": ([1., 1.], 100.), "10": ([0., 0.], 1000.)}

    def evaluate(pattern):
        eta, score = objectives[pattern]
        return {"eta": eta, "score": score}

    result = search.optimize(list(objectives), evaluate, algorithm="nsga2",
                             iterations=3, population=2, seed=12)
    assert set(result["population"]) == {"00", "11"}
    assert {row["pattern"] for row in result["pareto"]} == {"00", "01", "11"}
    assert "10" not in result["population"]


@pytest.mark.parametrize("algorithm", ["dbs", "sa", "ga", "bpso", "nsga2"])
def test_seed_reproducibility_and_unique_scalar_evaluation(algorithm):
    calls = []

    def evaluate(pattern):
        calls.append(pattern)
        return {**analytic_count_ones(pattern), "E": object(), "H": object()}

    first = search.optimize(["00000", "01010"], evaluate, algorithm=algorithm,
                            iterations=5, population=6, seed=8)
    assert len(calls) == len(set(calls)) == first["evaluations"]
    second = search.optimize(["00000", "01010"], analytic_count_ones, algorithm=algorithm,
                             iterations=5, population=6, seed=8)
    assert first == second
    json.dumps(first, allow_nan=False)


@pytest.mark.parametrize("algorithm", ["dbs", "sa", "ga", "bpso", "nsga2"])
def test_checkpoint_resume_matches_uninterrupted_rng_and_algorithm_state(tmp_path, algorithm):
    common = dict(algorithm=algorithm, seed=91, population=6, cache_signature="analytic-v1")
    initial = ["000000", "001100"]
    full = search.optimize(initial, analytic_count_ones, iterations=6, **common)
    checkpoint = tmp_path/f"{algorithm}.json"
    search.optimize(initial, analytic_count_ones, iterations=2, checkpoint_path=checkpoint, **common)
    resumed = search.optimize(initial, analytic_count_ones, iterations=6,
                              checkpoint_path=checkpoint, resume=True, **common)
    assert resumed == full
    state = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert state["rng_state"] and state["algorithm_state"]
    assert all(set(record) == {"eta", "score"} for record in state["cache"].values())


def test_wrong_checkpoint_signature_is_rejected_before_evaluation(tmp_path):
    checkpoint = tmp_path/"state.json"
    search.optimize(["00"], analytic_count_ones, iterations=1,
                    checkpoint_path=checkpoint, cache_signature="a")

    def forbidden(pattern):
        pytest.fail("signature must be checked before calling evaluate")

    with pytest.raises(ValueError, match="signature"):
        search.optimize(["00"], forbidden, iterations=2, checkpoint_path=checkpoint,
                        resume=True, cache_signature="b")


@pytest.mark.parametrize("initial, kwargs", [([], {}), ([""], {}), (["01", "010"], {}),
                                            (["02"], {}), (["00"], {"algorithm": "fake"}),
                                            (["00"], {"iterations": -1}),
                                            (["00"], {"algorithm": "nsga2", "population": 1})])
def test_invalid_search_contracts_are_rejected(initial, kwargs):
    with pytest.raises(ValueError):
        search.optimize(initial, analytic_count_ones, **kwargs)


def test_pending_initial_can_be_resumed_after_library_completion(tmp_path):
    checkpoint = tmp_path/"pending.json"

    def missing(pattern):
        raise MissingResponses(["010"])

    partial = search.optimize(["00"], missing, iterations=2, checkpoint_path=checkpoint)
    assert partial["best"] is None
    complete = search.optimize(["00"], analytic_count_ones, iterations=2,
                               checkpoint_path=checkpoint, resume=True)
    assert complete["best"]["pattern"] == "11"
    assert complete["pending"] == []


def test_invalid_noniterable_initial_is_a_clear_value_error():
    with pytest.raises(ValueError, match="initial_patterns"):
        search.optimize(None, analytic_count_ones)


def test_sa_can_accept_a_downhill_step_while_retaining_best_ever(tmp_path):
    checkpoint = tmp_path/"anneal.json"

    def objective(pattern):
        # T0=10, delta=-1 => acceptance exp(-.1), accepted with seed 3.
        value = 100. if pattern == "0" else 99.
        return {"eta": [value, value], "score": value}

    result = search.optimize(["0"], objective, algorithm="sa", iterations=1,
                             seed=3, checkpoint_path=checkpoint)
    saved = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert saved["algorithm_state"]["current"] == "1"
    assert result["best"]["pattern"] == "0"


def test_ga_keeps_elite_and_bpso_updates_clipped_velocities(tmp_path):
    ga = search.optimize(["111", "000"], analytic_count_ones, algorithm="ga",
                         population=2, iterations=3, seed=5)
    assert "111" in ga["population"]
    checkpoint = tmp_path/"swarm.json"
    search.optimize(["000", "001"], analytic_count_ones, algorithm="bpso",
                    population=2, iterations=1, seed=5, checkpoint_path=checkpoint)
    velocity = json.loads(checkpoint.read_text(encoding="utf-8"))["algorithm_state"]["velocity"]
    assert any(v != 0 for particle in velocity for v in particle)
    assert all(abs(v) <= 6 for particle in velocity for v in particle)
