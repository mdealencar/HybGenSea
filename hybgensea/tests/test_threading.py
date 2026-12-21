"""Concurrent use from several threads.

The solver releases the GIL, so solves already overlap on regular CPython; on
free-threaded CPython the Python-side code runs in parallel as well.
"""

import sys
import sysconfig
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from hybgensea import (
    DEFAULT_ALGO_PARAMS,
    AlgorithmParameters,
    Solver,
    solve_cvrp,
    solve_cvrp_dist_mtx,
)

N = 40
CAPACITY = 60.0
SEEDS = range(1, 9)


def get_instance():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1000, N)
    y = rng.uniform(0, 1000, N)
    demands = np.concatenate([[0.0], rng.integers(1, 20, N - 1).astype(float)])
    return x, y, demands


def solve(seed):
    # nbIter with the default timeLimit of 0 keeps each run deterministic.
    x, y, demands = get_instance()
    lines = []
    result = solve_cvrp(x, y, demands, CAPACITY, seed=seed, nbIter=300,
                        keep_feasible_population=True, verbose=True,
                        log_callback=lines.append)
    return result, "".join(lines)


def test_gil_stays_disabled():
    if not sysconfig.get_config_var("Py_GIL_DISABLED"):
        pytest.skip("not a free-threaded build")
    # Importing an extension not marked free-threading safe re-enables the GIL.
    assert not sys._is_gil_enabled()


def test_concurrent_solves_match_sequential():
    sequential = [solve(seed) for seed in SEEDS]
    with ThreadPoolExecutor(max_workers=4) as pool:
        concurrent = list(pool.map(solve, SEEDS))

    for (seq, _), (conc, conc_lines) in zip(sequential, concurrent, strict=True):
        assert conc.cost == seq.cost
        assert conc.routes == seq.routes
        # Each callback received exactly its own run's log, from its own thread.
        assert conc_lines == conc.log != ""


def test_concurrent_population_reads():
    result, _ = solve(1)
    population = result.feasible_population
    assert population is not None
    n = len(population)
    assert n > 0

    def read_all(_):
        return [population[i] for i in range(n)], [population[i].routes for i in range(n)]

    with ThreadPoolExecutor(max_workers=8) as pool:
        reads = list(pool.map(read_all, range(8)))

    members, routes = reads[0]
    for other_members, other_routes in reads[1:]:
        # The lazy cache hands every thread the same Individual objects.
        assert all(a is b for a, b in zip(members, other_members, strict=True))
        assert other_routes == routes


def solve_threaded(seed, n_threads):
    x, y, demands = get_instance()
    return solve_cvrp(x, y, demands, CAPACITY, seed=seed, nbIter=300,
                      nbThreads=n_threads, verbose=False)


def assert_valid(result, demands):
    visited = sorted(c for route in result.routes for c in route)
    assert visited == list(range(1, N))
    assert all(demands[route].sum() <= CAPACITY for route in result.routes)


@pytest.mark.parametrize("n_threads", [2, 4])
def test_threaded_solve_is_feasible_and_close_to_serial(n_threads):
    # The threads commit their offspring as they finish, so a threaded result
    # varies from run to run, unlike a serial one.
    _, _, demands = get_instance()
    serial = solve_threaded(1, 1)
    threaded = solve_threaded(1, n_threads)
    assert_valid(threaded, demands)
    assert threaded.cost == pytest.approx(serial.cost, rel=0.02)


def test_concurrent_threaded_solves():
    _, _, demands = get_instance()
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda seed: solve_threaded(seed, 2), SEEDS))
    for result in results:
        assert_valid(result, demands)


def test_thread_count_must_be_positive():
    x, y, demands = get_instance()
    with pytest.raises(ValueError):
        solve_cvrp(x, y, demands, CAPACITY, nbIter=10, verbose=False, nbThreads=0)


@pytest.mark.parametrize("old_name", ["numThreads", "num_threads", "n_threads"])
def test_old_thread_count_keyword_is_rejected(old_name):
    x, y, demands = get_instance()
    with pytest.raises(TypeError, match="nbThreads"):
        solve_cvrp(x, y, demands, CAPACITY, nbIter=10, verbose=False, **{old_name: 2})


def test_solver_forwards_thread_count():
    assert AlgorithmParameters().nbThreads == DEFAULT_ALGO_PARAMS["nbThreads"] == 1
    x, y, demands = get_instance()
    solver = Solver(AlgorithmParameters(nbThreads=0, nbIter=10), verbose=False)
    with pytest.raises(ValueError):
        solver.solve_cvrp({"x_coordinates": x, "y_coordinates": y, "demands": demands,
                           "vehicle_capacity": CAPACITY})


def test_threaded_dist_mtx_solve_with_initial_solution():
    x, y, demands = get_instance()
    dist_mtx = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])
    kwargs = {"x_coords": x, "y_coords": y, "seed": 1, "nbIter": 300,
              "verbose": False, "nbThreads": 2, "keep_feasible_population": True}
    first = solve_cvrp_dist_mtx(dist_mtx, demands, CAPACITY, **kwargs)
    seeded = solve_cvrp_dist_mtx(dist_mtx, demands, CAPACITY,
                                 initial_solutions=[first.routes], **kwargs)
    # The seed joins the population, so the result can only match or improve on it.
    assert seeded.cost <= first.cost
    assert seeded.feasible_population is not None
    assert len(seeded.feasible_population) == seeded.n_feasible > 0
    assert_valid(seeded, demands)


def test_threaded_time_limit_is_active_solve_time():
    x, y, demands = get_instance()
    start = time.monotonic()
    result = solve_cvrp(x, y, demands, CAPACITY, seed=1, nbIter=10**9,
                        timeLimit=0.5, nbThreads=2, verbose=False)
    elapsed = time.monotonic() - start
    # Active solve time averages the CPU time and the waits of the caller and
    # the workers, so it reaches the limit and reports it, with little overshoot
    # from the jobs finishing during shutdown.
    assert 0.5 <= result.time < 1.0
    # Each thread's active time cannot exceed the wall-clock time. Measured as
    # CPU time of the calling thread, which mostly waits on the workers, this
    # limit would be reached far later.
    assert 0.4 < elapsed < 3.0
