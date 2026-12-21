"""The feasible pool: best distinct feasible solutions over the whole run."""

import numpy as np
import pytest

from hybgensea import DEFAULT_ALGO_PARAMS, solve_cvrp

N = 40
CAPACITY = 60.0


def get_instance():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1000, N)
    y = rng.uniform(0, 1000, N)
    demands = np.concatenate([[0.0], rng.integers(1, 20, N - 1).astype(float)])
    return x, y, demands


def assert_valid_pool(result, demands):
    pool = result.feasible_pool
    assert pool is not None
    assert 0 < len(pool) <= DEFAULT_ALGO_PARAMS["mu"] + DEFAULT_ALGO_PARAMS["lambda_"]
    costs = [member.cost for member in pool]
    assert costs == sorted(costs)
    assert costs[0] == pytest.approx(result.cost, abs=1e-5)
    seen = set()
    for member in pool:
        assert member.n_routes == len(member.routes)
        assert sorted(c for route in member.routes for c in route) == list(range(1, N))
        assert all(demands[route].sum() <= CAPACITY for route in member.routes)
        key = tuple(sorted(tuple(route) for route in member.routes))
        assert key not in seen
        seen.add(key)


@pytest.mark.parametrize("n_threads", [1, 2])
def test_pool_is_sorted_distinct_and_feasible(n_threads):
    x, y, demands = get_instance()
    result = solve_cvrp(x, y, demands, CAPACITY, seed=1, nbIter=1000,
                        nbThreads=n_threads, collect_feasible_pool=True,
                        verbose=False)
    assert_valid_pool(result, demands)


@pytest.mark.parametrize("n_threads", [1, 2])
def test_pool_spans_restarts(n_threads):
    # A short nbIter under a time limit restarts the population several times;
    # the final subpopulation then holds only the last restart's solutions.
    x, y, demands = get_instance()
    result = solve_cvrp(x, y, demands, CAPACITY, seed=1, nbIter=50, timeLimit=1.0,
                        nbThreads=n_threads, collect_feasible_pool=True,
                        keep_feasible_population=True,
                        verbose=True, log_callback=lambda _: None)
    assert "RESET: CREATING A NEW POPULATION" in result.log
    assert_valid_pool(result, demands)
    pool, population = result.feasible_pool, result.feasible_population
    assert pool is not None and population is not None
    # Time can expire after a restart before any new feasible solution is found.
    for member in population:
        assert pool[0].cost <= member.cost + 1e-5


def test_pool_round_trips_as_initial_solutions():
    x, y, demands = get_instance()
    reference = solve_cvrp(x, y, demands, CAPACITY, seed=1, nbIter=1000,
                           collect_feasible_pool=True, verbose=False)
    assert reference.feasible_pool is not None
    seeds = [member.routes for member in reference.feasible_pool]
    warm = solve_cvrp(x, y, demands, CAPACITY, seed=2, nbIter=1,
                      initial_solutions=seeds, verbose=False)
    assert warm.cost <= reference.cost
