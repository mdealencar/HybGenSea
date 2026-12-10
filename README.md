# HybGenSea

**Python bindings for the Hybrid Genetic Search solver for Capacitated Vehicle Routing Problems ([HGS-CVRP](https://github.com/mdealencar/HGS-CVRP)).**

HybGenSea wraps a dedicated fork of HGS-CVRP using [nanobind](https://github.com/wjakob/nanobind) and provides pre-built wheels for Linux, macOS, and Windows (Python 3.10+, including free-threaded CPython).

- **Multi-threaded search:** scale a single solve across multiple worker threads (`numThreads`) with per-solve active solve time budgets (`timeLimit`).
- **Warm-starting & solution inspection:** seed the search with `initial_solutions`, and optionally retrieve the cross-restart `feasible_pool` or final subpopulations (`feasible_population`, `infeasible_population`).
- **Asymmetric & open CVRP:** pass arbitrary distance matrices via `solve_cvrp_dist_mtx()` with route-reversal moves and orientation-aware SWAP\* pricing.
- **Concurrency-friendly:** releases the GIL during C++ execution, supports concurrent solves across Python threads, and ships wheels for free-threaded CPython (3.14t, 3.15t).

## Installation

```bash
pip install hybgensea
```

Or via conda-forge:

```bash
conda install --channel=conda-forge hybgensea
```

To build from a git checkout, initialize the `HGS-CVRP` submodule first:

```bash
git clone --recurse-submodules https://github.com/mdealencar/HybGenSea.git
pip install ./HybGenSea
```

## Quickstart

Index `0` is always the depot (`demands[0] == 0`), and `1..n-1` are clients. Returned `result.routes` contain 1-based client indices without the depot — every vehicle starts and ends at the depot.

### CVRP from coordinates

```python
import numpy as np
import hybgensea as hgs

rng = np.random.default_rng(0)
n = 20
x = rng.random(n) * 1000
y = rng.random(n) * 1000

demands = np.ones(n)
demands[0] = 0  # depot demand must be 0

result = hgs.solve_cvrp(
    x,
    y,
    demands,
    vehicle_capacity=int(np.ceil(n / 3)),
    num_vehicles=3,
    timeLimit=1.0,
    seed=42,
    verbose=True,
)
print(result.cost)
print(result.routes)
```

### CVRP with a distance matrix

Use `solve_cvrp_dist_mtx()` when distances are pre-computed, non-Euclidean, or asymmetric (for example, an open CVRP with zero return costs to the depot). Optionally pass `x_coords` and `y_coords` to enable coordinate-based SWAP\* local search, and `service_times` with `duration_limit` to enforce route duration constraints.

```python
import numpy as np
import hybgensea as hgs

# Example adapted from https://developers.google.com/optimization/routing/cvrp
dist_mtx = np.array([
    [0, 548, 776, 696, 582, 274, 502, 194, 308, 194, 536, 502, 388, 354, 468, 776, 662],
    [548, 0, 684, 308, 194, 502, 730, 354, 696, 742, 1084, 594, 480, 674, 1016, 868, 1210],
    [776, 684, 0, 992, 878, 502, 274, 810, 468, 742, 400, 1278, 1164, 1130, 788, 1552, 754],
    [696, 308, 992, 0, 114, 650, 878, 502, 844, 890, 1232, 514, 628, 822, 1164, 560, 1358],
    [582, 194, 878, 114, 0, 536, 764, 388, 730, 776, 1118, 400, 514, 708, 1050, 674, 1244],
    [274, 502, 502, 650, 536, 0, 228, 308, 194, 240, 582, 776, 662, 628, 514, 1050, 708],
    [502, 730, 274, 878, 764, 228, 0, 536, 194, 468, 354, 1004, 890, 856, 514, 1278, 480],
    [194, 354, 810, 502, 388, 308, 536, 0, 342, 388, 730, 468, 354, 320, 662, 742, 856],
    [308, 696, 468, 844, 730, 194, 194, 342, 0, 274, 388, 810, 696, 662, 320, 1084, 514],
    [194, 742, 742, 890, 776, 240, 468, 388, 274, 0, 342, 536, 422, 388, 274, 810, 468],
    [536, 1084, 400, 1232, 1118, 582, 354, 730, 388, 342, 0, 878, 764, 730, 388, 1152, 354],
    [502, 594, 1278, 514, 400, 776, 1004, 468, 810, 536, 878, 0, 114, 308, 650, 274, 844],
    [388, 480, 1164, 628, 514, 662, 890, 354, 696, 422, 764, 114, 0, 194, 536, 388, 730],
    [354, 674, 1130, 822, 708, 628, 856, 320, 662, 388, 730, 308, 194, 0, 342, 422, 536],
    [468, 1016, 788, 1164, 1050, 514, 514, 662, 320, 274, 388, 650, 536, 342, 0, 764, 194],
    [776, 868, 1552, 560, 674, 1050, 1278, 742, 1084, 810, 1152, 274, 388, 422, 764, 0, 798],
    [662, 1210, 754, 1358, 1244, 708, 480, 856, 514, 468, 354, 844, 730, 536, 194, 798, 0],
], dtype=np.float64)

demands = np.array([0, 1, 1, 2, 4, 2, 4, 8, 8, 1, 2, 1, 2, 4, 4, 8, 8], dtype=np.float64)

result = hgs.solve_cvrp_dist_mtx(
    dist_mtx,
    demands,
    vehicle_capacity=15,  # homogeneous capacity (unlike OR-Tools' heterogeneous example)
    num_vehicles=4,
    timeLimit=1.0,
)
print(result.cost)
print(result.routes)
```

### TSP

`solve_tsp()` solves a single-vehicle TSP from either `dist_mtx` or `(x_coords, y_coords)`:

```python
import hybgensea as hgs

# Example from https://developers.google.com/optimization/routing/tsp
dist_mtx = [
    [0, 2451, 713, 1018, 1631, 1374, 2408, 213, 2571, 875, 1420, 2145, 1972],
    [2451, 0, 1745, 1524, 831, 1240, 959, 2596, 403, 1589, 1374, 357, 579],
    [713, 1745, 0, 355, 920, 803, 1737, 851, 1858, 262, 940, 1453, 1260],
    [1018, 1524, 355, 0, 700, 862, 1395, 1123, 1584, 466, 1056, 1280, 987],
    [1631, 831, 920, 700, 0, 663, 1021, 1769, 949, 796, 879, 586, 371],
    [1374, 1240, 803, 862, 663, 0, 1681, 1551, 1765, 547, 225, 887, 999],
    [2408, 959, 1737, 1395, 1021, 1681, 0, 2493, 678, 1724, 1891, 1114, 701],
    [213, 2596, 851, 1123, 1769, 1551, 2493, 0, 2699, 1038, 1605, 2300, 2099],
    [2571, 403, 1858, 1584, 949, 1765, 678, 2699, 0, 1744, 1645, 653, 600],
    [875, 1589, 262, 466, 796, 547, 1724, 1038, 1744, 0, 679, 1272, 1162],
    [1420, 1374, 940, 1056, 879, 225, 1891, 1605, 1645, 679, 0, 1017, 1200],
    [2145, 357, 1453, 1280, 586, 887, 1114, 2300, 653, 1272, 1017, 0, 504],
    [1972, 579, 1260, 987, 371, 999, 701, 2099, 600, 1162, 1200, 504, 0],
]

result = hgs.solve_tsp(dist_mtx=dist_mtx, timeLimit=0.8)
print(result.cost)
print(result.routes)
```

### Warm-starting with initial solutions

Pass `initial_solutions` as a list of solutions (each with the same shape as `result.routes`, i.e., a list of 1-based client routes) to seed the initial population:

```python
first = hgs.solve_cvrp(x, y, demands, vehicle_capacity, nbIter=1000, keep_feasible_population=True)

# Seed a follow-up solve with the previous best solution (or an entire population)
seeds = [ind.routes for ind in first.feasible_population]
refined = hgs.solve_cvrp(
    x, y, demands, vehicle_capacity,
    initial_solutions=seeds,
    timeLimit=2.0,
)
```

Infeasible seeds are rejected by default; pass `initial_solutions_allow_infeasible=True` to accept seeds that exceed capacity or duration limits.

## Solution Output & Collections

Every solve returns a `RoutingSolution` with:

- `cost`: total cost of the best feasible solution
- `routes`: list of routes (1-based client indices, depot omitted)
- `n_routes`: number of routes
- `time`: active solve time in seconds
- `log`: captured solver log text (pass `log_callback=fn` to also stream each log line as it is produced)
- `n_feasible`, `n_infeasible`: sizes of the final feasible and infeasible subpopulations (always reported)

Besides the best solution, a result can carry three optional collections, each requested by its own flag (all `False` by default) and `None` when not requested. Every member is an `Individual` with `routes`, `cost`, `distance`, `capacity_excess`, `duration_excess`, `n_routes`, and `is_feasible`, and is converted to Python only when read:

- `feasible_pool` (`collect_feasible_pool=True`): the best distinct feasible solutions of the whole run (up to `mu + lambda_`), best first, including those from earlier restarts and those removed by survivor selection. The solver records them only when asked, since that costs duplicate checks and copies during the run; the search itself is unchanged either way.
- `feasible_population` (`keep_feasible_population=True`): the final feasible subpopulation. Survivor selection weighs diversity along with cost, so it is not the same as the pool even without restarts.
- `infeasible_population` (`keep_infeasible_population=True`): the final infeasible subpopulation. Its `cost` includes penalties whose weights the solver keeps adapting, so compare its members across runs by `distance` and the excesses. Its members are accepted as `initial_solutions` only with `initial_solutions_allow_infeasible=True`.

## Algorithm Parameters

Algorithm parameters can be passed directly as keyword arguments to `solve_cvrp()`, `solve_cvrp_dist_mtx()`, and `solve_tsp()`, or via the `AlgorithmParameters` dataclass:

```python
@dataclass
class AlgorithmParameters:
    nbGranular: int = 20
    mu: int = 25
    lambda_: int = 40
    nbElite: int = 4
    nbClose: int = 5
    nbIterPenaltyManagement: int = 100
    targetFeasible: float = 0.2
    penaltyDecrease: float = 0.85
    penaltyIncrease: float = 1.2
    seed: int = 0
    nbIter: int = 20000
    nbIterTraces: int = 500
    timeLimit: float = 0.0
    useSwapStar: bool = True
    numThreads: int = 1
```

### Multi-threading & active solve time

With `numThreads` above 1, a single solve breeds and improves offspring on that many worker threads while the calling thread manages the population. Above one thread, the result varies from run to run even for a fixed seed.

`timeLimit` is a budget in seconds of active solve time, which `RoutingSolution.time` also reports:

- **Serial (`numThreads = 1`):** measures CPU time on the OS thread calling `solve_cvrp()` or `solve_cvrp_dist_mtx()`, which runs the solver. Because the solve releases the GIL, other Python threads keep running without consuming its budget, and concurrent solves in one process each get their own budget. A `log_callback` runs synchronously on the solving thread, so its CPU time counts.
- **Threaded (`numThreads > 1`):** averages the CPU time and solver waits of the calling thread and its workers. Because the total is averaged across solver threads, adding workers does not split the time budget among threads; on an idle machine this stays close to wall-clock time, and on a busy one the solve can take longer.

## Legacy API (PyHygese compatibility)

For compatibility with PyHygese, the `Solver` and `AlgorithmParameters` dict-based interface is also supported:

```python
ap = hgs.AlgorithmParameters(timeLimit=1.0)
solver = hgs.Solver(parameters=ap, verbose=True)
result = solver.solve_cvrp({
    "x_coordinates": x,
    "y_coordinates": y,
    "demands": demands,
    "vehicle_capacity": vehicle_capacity,
    "num_vehicles": 3,
    "depot": 0,
})
```

## Origin & Motivation for the Fork

HybGenSea began as a fork of [PyHygese](https://github.com/chkwon/PyHygese) by [Changhyun Kwon](https://github.com/chkwon) in order to publish pre-built binary wheels on PyPI and a conda-forge package.

Since v0.1.0, the ctypes-based binding from PyHygese was replaced with a nanobind-based binding and much of the Python API was rewritten (some wrapper code and tests still originate from PyHygese). HybGenSea also switched from [Thibaut Vidal's HGS-CVRP](https://github.com/vidalt/HGS-CVRP) to a [dedicated HGS-CVRP fork](https://github.com/mdealencar/HGS-CVRP) that adds multi-threaded search, opt-in solution pools, asymmetric local search moves, and performance improvements. See [Motivation for the fork (HGS-CVRP)](https://github.com/mdealencar/HGS-CVRP#motivation-for-the-fork) for C++ changes and the [CHANGELOG](https://github.com/mdealencar/HybGenSea/blob/HybGenSea/CHANGELOG.md) for HybGenSea release notes.

## License

MIT — see `LICENSE` and `HGS-CVRP/LICENSE`.
