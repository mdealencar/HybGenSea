"""The output flags: which collections a solve returns besides the best solution."""

from itertools import islice

import numpy as np
import pytest

from hybgensea import AlgorithmParameters, Solver, solve_cvrp, solve_tsp

N = 40
CAPACITY = 60.0
COLLECTIONS = ("feasible_pool", "feasible_population", "infeasible_population")
FLAGS = {"feasible_pool": "collect_feasible_pool",
         "feasible_population": "keep_feasible_population",
         "infeasible_population": "keep_infeasible_population"}


def get_instance():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1000, N)
    y = rng.uniform(0, 1000, N)
    demands = np.concatenate([[0.0], rng.integers(1, 20, N - 1).astype(float)])
    return x, y, demands


def solve(**kwargs):
    x, y, demands = get_instance()
    return solve_cvrp(x, y, demands, CAPACITY, seed=1, nbIter=300, verbose=False,
                      **kwargs)


def returned(result):
    return {name for name in COLLECTIONS if getattr(result, name) is not None}


def test_default_returns_no_collection():
    result = solve()
    assert returned(result) == set()
    # The counts are reported whatever is returned.
    assert result.n_feasible > 0
    assert result.n_infeasible > 0


@pytest.mark.parametrize("name", COLLECTIONS)
def test_each_flag_returns_its_collection_alone(name):
    flags = {flag: other == name for other, flag in FLAGS.items()}
    assert returned(solve(**flags)) == {name}


def test_collecting_the_pool_leaves_the_search_unchanged():
    # The search never reads the pool, so recording it changes no result.
    plain = solve()
    collected = solve(collect_feasible_pool=True)
    assert collected.cost == plain.cost
    assert collected.routes == plain.routes


def test_population_lengths_match_counts():
    result = solve(keep_feasible_population=True, keep_infeasible_population=True)
    feasible, infeasible = result.feasible_population, result.infeasible_population
    assert feasible is not None and infeasible is not None
    assert len(feasible) == result.n_feasible
    assert len(infeasible) == result.n_infeasible


def test_feasible_members_cost_their_distance():
    result = solve(collect_feasible_pool=True, keep_feasible_population=True)
    pool, population = result.feasible_pool, result.feasible_population
    assert pool is not None and population is not None
    for member in [*pool, *population]:
        assert member.is_feasible
        assert member.cost == pytest.approx(member.distance, abs=1e-4)


def test_infeasible_population():
    _, _, demands = get_instance()
    result = solve(keep_infeasible_population=True)
    population = result.infeasible_population
    assert population is not None
    costs = [member.cost for member in population]
    assert costs == sorted(costs)
    for member in population:
        assert not member.is_feasible
        assert member.capacity_excess > 0
        assert member.duration_excess == 0
        assert member.cost > member.distance
        loads = [demands[route].sum() for route in member.routes]
        assert member.capacity_excess == pytest.approx(
            sum(max(0.0, load - CAPACITY) for load in loads))
        assert member.n_routes == len(member.routes)
        assert sorted(c for route in member.routes for c in route) == list(range(1, N))


def test_infeasible_members_reseed_only_when_allowed():
    population = solve(keep_infeasible_population=True).infeasible_population
    assert population is not None and len(population) >= 3
    seeds = [member.routes for member in islice(population, 3)]
    with pytest.raises(ValueError):
        solve(initial_solutions=seeds)
    assert solve(initial_solutions=seeds, initial_solutions_allow_infeasible=True).cost > 0


def test_tsp_and_legacy_solver_forward_the_flags():
    x, y, _ = get_instance()
    tsp = solve_tsp(x, y, nbIter=50, verbose=False, keep_feasible_population=True)
    assert returned(tsp) == {"feasible_population"}

    _, _, demands = get_instance()
    data = {"x_coordinates": x, "y_coordinates": y, "demands": demands,
            "vehicle_capacity": CAPACITY, "collect_feasible_pool": True,
            "keep_infeasible_population": True}
    legacy = Solver(AlgorithmParameters(nbIter=50), verbose=False).solve_cvrp(data)
    assert returned(legacy) == {"feasible_pool", "infeasible_population"}


@pytest.mark.parametrize("value, expected", [
    (True, {"feasible_pool", "feasible_population"}),
    (False, set()),
])
def test_extract_all_feasible_is_deprecated(value, expected):
    with pytest.deprecated_call():
        result = solve(extract_all_feasible=value)
    assert returned(result) == expected


@pytest.mark.parametrize("flag", [
    {"collect_feasible_pool": True},
    {"keep_feasible_population": True},
    {"keep_infeasible_population": True},
])
def test_extract_all_feasible_cannot_be_combined(flag):
    with pytest.raises(TypeError):
        solve(extract_all_feasible=True, **flag)
