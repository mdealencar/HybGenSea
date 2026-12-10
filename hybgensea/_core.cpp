#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cmath>
#include <climits>
#include <streambuf>
#include <string>
#include <vector>
#include <iostream>

#include "AlgorithmParameters.h"
#include "Genetic.h"
#include "Individual.h"

namespace nb = nanobind;

// Custom streambuf that captures log output and optionally invokes a Python callback per line.
class CallbackStreamBuf : public std::streambuf {
    std::string line_buf_;
    std::string full_log_;
    nb::object callback_;
    bool has_callback_;
protected:
    int overflow(int c) override {
        if (c != EOF) {
            line_buf_.push_back(static_cast<char>(c));
            if (c == '\n') flush_line();
        }
        return c;
    }
    int sync() override { flush_line(); return 0; }
private:
    void flush_line() {
        if (line_buf_.empty()) return;
        full_log_ += line_buf_;
        if (has_callback_) {
            nb::gil_scoped_acquire gil;
            callback_(nb::str(line_buf_.c_str(), line_buf_.size()));
        }
        line_buf_.clear();
    }
public:
    CallbackStreamBuf(nb::handle cb)
        : callback_(nb::borrow(cb)), has_callback_(!callback_.is_none()) {}
    const std::string& get_log() const { return full_log_; }
};

// One member of a subpopulation or of the feasible pool, copied out of the solver.
// cost is eval.penalizedCost, the key the population orders by. For a feasible member
// both excesses are below MY_EPSILON, so it is the route distance; for an infeasible
// one it depends on the penalty weights in force when the run stopped, and distance
// with the two excesses is what stays comparable across runs.
struct PyIndividual {
    std::vector<std::vector<int>> routes;
    double cost;
    double distance;
    double capacity_excess;
    double duration_excess;
    int n_routes;
    bool is_feasible;
};

// One extracted collection, ordered as the solver keeps it (best first). Bound as its
// own class so that indexing wraps a member in place instead of converting the vector.
struct PyMembers {
    std::vector<PyIndividual> items;

    const PyIndividual& at(size_t index) const {
        if (index >= items.size()) {
            throw nb::index_error();
        }
        return items[index];
    }
};

// Bits of the outputs mask: which collections a solve returns. The pool must be collected
// during the run (AlgorithmParameters::collectFeasiblePool); the final subpopulations are
// always there and are only copied out by extract_solution.
enum Output : int {
    CollectFeasiblePool = 1,
    KeepFeasiblePopulation = 2,
    KeepInfeasiblePopulation = 4,
};

struct PySolution {
    double cost;
    double time;
    std::vector<std::vector<int>> routes;
    std::string log;
    size_t n_feasible;
    size_t n_infeasible;
    int outputs;
    PyMembers pool;
    PyMembers feasible;
    PyMembers infeasible;

    // The collection if its bit of the outputs mask is set, otherwise nullptr (None).
    const PyMembers* returned(int bit, const PyMembers& members) const {
        return (outputs & bit) ? &members : nullptr;
    }
};

static AlgorithmParameters make_ap(
    int nbGranular, int mu, int lambda_, int nbElite, int nbClose,
    int nbIterPenaltyManagement, double targetFeasible, double penaltyDecrease,
    double penaltyIncrease, int seed, int nbIter, int nbIterTraces,
    double timeLimit, bool useSwapStar, int numThreads) {
    AlgorithmParameters ap{};
    ap.nbGranular = nbGranular;
    ap.mu = mu;
    ap.lambda = lambda_;
    ap.nbElite = nbElite;
    ap.nbClose = nbClose;
    ap.nbIterPenaltyManagement = nbIterPenaltyManagement;
    ap.targetFeasible = targetFeasible;
    ap.penaltyDecrease = penaltyDecrease;
    ap.penaltyIncrease = penaltyIncrease;
    ap.seed = seed;
    ap.nbIter = nbIter;
    ap.nbIterTraces = nbIterTraces;
    ap.timeLimit = timeLimit;
    ap.useSwapStar = useSwapStar;
    ap.numThreads = numThreads;
    return ap;
}

// Seed the population with caller-supplied solutions before the search starts.
// updateFeasible is false: that flag feeds the rolling window driving penalty adaptation,
// which is meant to track local-search output, not injected solutions.
static void seed_population(Genetic& solver, Params& params,
                            const std::vector<std::vector<std::vector<int>>>& initial_solutions,
                            bool allow_infeasible) {
    for (const auto& routes : initial_solutions) {
        solver.population.addIndividual(Individual(params, routes, allow_infeasible), false);
    }
}

// Copy individuals into plain structs, inside the scope that owns them, so the
// pointers never escape (the population invalidates them on addIndividual or
// destruction).
static PyMembers copy_individuals(const std::vector<const Individual*>& individuals) {
    PyMembers members;
    members.items.reserve(individuals.size());
    for (const Individual* indiv : individuals) {
        PyIndividual member{};
        member.cost = indiv->eval.penalizedCost;
        member.distance = indiv->eval.distance;
        member.capacity_excess = indiv->eval.capacityExcess;
        member.duration_excess = indiv->eval.durationExcess;
        member.n_routes = indiv->eval.nbRoutes;
        member.is_feasible = indiv->eval.isFeasible;
        for (const auto& route : indiv->chromR) {
            if (!route.empty()) {
                member.routes.push_back(route);
            }
        }
        members.items.push_back(std::move(member));
    }
    return members;
}

// Extract PySolution from a completed Genetic solver (must be called while owning the data).
static PySolution extract_solution(Population& population, const Params& params, int outputs) {
    PySolution result{};
    const Individual* best = population.getBestFound();
    if (best == nullptr) {
        throw std::runtime_error("HGS-CVRP found no feasible solution.");
    }
    result.cost = best->eval.penalizedCost;
    result.time = params.elapsedSeconds();
    for (const auto& route : best->chromR) {
        if (!route.empty()) {
            result.routes.push_back(route);
        }
    }

    // The getters copy pointers only, so the counts are free either way. Boxing into
    // Python is deferred to first access on the Python side, so an unread collection
    // costs only the copy of its routes.
    const std::vector<const Individual*> feasible = population.getFeasibleSubpop();
    const std::vector<const Individual*> infeasible = population.getInfeasibleSubpop();
    result.n_feasible = feasible.size();
    result.n_infeasible = infeasible.size();
    result.outputs = outputs;
    // Unlike the final feasible subpopulation, the pool keeps the best distinct feasible
    // solutions of every restart, including those lost to survivor selection.
    if (outputs & CollectFeasiblePool) result.pool = copy_individuals(population.getFeasiblePool());
    if (outputs & KeepFeasiblePopulation) result.feasible = copy_individuals(feasible);
    if (outputs & KeepInfeasiblePopulation) result.infeasible = copy_individuals(infeasible);
    return result;
}

NB_MODULE(_core, m) {
    // routes is a property, not def_ro: the list caster rebuilds it on every read, so
    // exposing the vector as a member would box the whole subpopulation each access.
    nb::class_<PyIndividual>(m, "_PyIndividual")
        .def_ro("cost", &PyIndividual::cost)
        .def_ro("distance", &PyIndividual::distance)
        .def_ro("capacity_excess", &PyIndividual::capacity_excess)
        .def_ro("duration_excess", &PyIndividual::duration_excess)
        .def_ro("n_routes", &PyIndividual::n_routes)
        .def_ro("is_feasible", &PyIndividual::is_feasible)
        .def_prop_ro("routes", [](const PyIndividual& self) { return self.routes; });

    // reference_internal wraps the member in place and keeps the parent alive,
    // instead of copy-constructing every element the way a vector member would.
    nb::class_<PyMembers>(m, "_PyMembers")
        .def("__len__", [](const PyMembers& self) { return self.items.size(); })
        .def("__getitem__", &PyMembers::at, nb::arg("index"),
             nb::rv_policy::reference_internal);

    m.attr("COLLECT_FEASIBLE_POOL") = static_cast<int>(CollectFeasiblePool);
    m.attr("KEEP_FEASIBLE_POPULATION") = static_cast<int>(KeepFeasiblePopulation);
    m.attr("KEEP_INFEASIBLE_POPULATION") = static_cast<int>(KeepInfeasiblePopulation);

    // Read-only: without the GIL, a write racing a read of routes or log would be a
    // data race on the underlying std::vector/std::string.
    nb::class_<PySolution>(m, "_PySolution")
        .def_ro("cost", &PySolution::cost)
        .def_ro("time", &PySolution::time)
        .def_ro("routes", &PySolution::routes)
        .def_ro("log", &PySolution::log)
        .def_ro("n_feasible", &PySolution::n_feasible)
        .def_ro("n_infeasible", &PySolution::n_infeasible)
        // None for a collection that the outputs mask left out.
        .def_prop_ro("feasible_pool", [](const PySolution& self) {
            return self.returned(CollectFeasiblePool, self.pool);
        }, nb::rv_policy::reference_internal)
        .def_prop_ro("feasible_population", [](const PySolution& self) {
            return self.returned(KeepFeasiblePopulation, self.feasible);
        }, nb::rv_policy::reference_internal)
        .def_prop_ro("infeasible_population", [](const PySolution& self) {
            return self.returned(KeepInfeasiblePopulation, self.infeasible);
        }, nb::rv_policy::reference_internal);

    m.def("default_algorithm_parameters", []() {
        AlgorithmParameters ap = default_algorithm_parameters();
        nb::dict d;
        d["nbGranular"] = ap.nbGranular;
        d["mu"] = ap.mu;
        d["lambda_"] = ap.lambda;
        d["nbElite"] = ap.nbElite;
        d["nbClose"] = ap.nbClose;
        d["nbIterPenaltyManagement"] = ap.nbIterPenaltyManagement;
        d["targetFeasible"] = ap.targetFeasible;
        d["penaltyDecrease"] = ap.penaltyDecrease;
        d["penaltyIncrease"] = ap.penaltyIncrease;
        d["seed"] = ap.seed;
        d["nbIter"] = ap.nbIter;
        d["nbIterTraces"] = ap.nbIterTraces;
        d["timeLimit"] = ap.timeLimit;
        d["useSwapStar"] = (bool)ap.useSwapStar;
        d["numThreads"] = ap.numThreads;
        return d;
    });

    // solve_cvrp: from coordinates (computes distance matrix internally)
    m.def("solve_cvrp", [](nb::ndarray<double, nb::ndim<1>, nb::c_contig> x,
                            nb::ndarray<double, nb::ndim<1>, nb::c_contig> y,
                            nb::ndarray<double, nb::ndim<1>, nb::c_contig> service,
                            nb::ndarray<double, nb::ndim<1>, nb::c_contig> demand,
                            double vehicleCapacity,
                            double durationLimit,
                            bool isRoundingInteger,
                            bool isDurationConstraint,
                            int max_nbVeh,
                            int nbGranular, int mu, int lambda_, int nbElite, int nbClose,
                            int nbIterPenaltyManagement, double targetFeasible,
                            double penaltyDecrease, double penaltyIncrease, int seed,
                            int nbIter, int nbIterTraces, double timeLimit,
                            bool useSwapStar, int numThreads,
                            bool verbose,
                            nb::handle log_callback,
                            std::vector<std::vector<std::vector<int>>> initial_solutions,
                            bool initial_solutions_allow_infeasible,
                            int outputs) {
        const int n = static_cast<int>(x.shape(0));
        AlgorithmParameters ap = make_ap(nbGranular, mu, lambda_, nbElite, nbClose,
                                         nbIterPenaltyManagement, targetFeasible,
                                         penaltyDecrease, penaltyIncrease, seed, nbIter,
                                         nbIterTraces, timeLimit, useSwapStar,
                                         numThreads);
        // Recording the pool costs duplicate checks and copies during the run, so the
        // solver does it only when the pool is returned.
        ap.collectFeasiblePool = (outputs & CollectFeasiblePool) != 0;

        // Compute flat distance matrix from coordinates
        std::vector<double> dist_mtx(n * n, 0.0);
        const double* xp = x.data();
        const double* yp = y.data();
        for (int i = 0; i < n; i++) {
            for (int j = i + 1; j < n; j++) {
                double dx = xp[i] - xp[j];
                double dy = yp[i] - yp[j];
                double dist = std::sqrt(dx * dx + dy * dy);
                if (isRoundingInteger) dist = std::round(dist);
                dist_mtx[i * n + j] = dist;
                dist_mtx[j * n + i] = dist;
            }
        }

        CallbackStreamBuf buf(log_callback);
        std::ostream log_stream(&buf);

        PySolution result;
        {
            nb::gil_scoped_release release;
            Params params(xp, yp, dist_mtx.data(), service.data(), demand.data(), n,
                          vehicleCapacity, durationLimit, max_nbVeh,
                          isDurationConstraint, verbose, ap, log_stream);
            Genetic solver(params);
            seed_population(solver, params, initial_solutions,
                            initial_solutions_allow_infeasible);
            solver.run();
            result = extract_solution(solver.population, params, outputs);
        }
        result.log = buf.get_log();
        return result;
    },
    nb::arg("x"), nb::arg("y"), nb::arg("service"), nb::arg("demand"),
    nb::arg("vehicleCapacity"), nb::arg("durationLimit"),
    nb::arg("isRoundingInteger"), nb::arg("isDurationConstraint"),
    nb::arg("max_nbVeh"),
    nb::arg("nbGranular"), nb::arg("mu"), nb::arg("lambda_"), nb::arg("nbElite"), nb::arg("nbClose"),
    nb::arg("nbIterPenaltyManagement"), nb::arg("targetFeasible"),
    nb::arg("penaltyDecrease"), nb::arg("penaltyIncrease"), nb::arg("seed"),
    nb::arg("nbIter"), nb::arg("nbIterTraces"), nb::arg("timeLimit"),
    nb::arg("useSwapStar"), nb::arg("numThreads"),
    nb::arg("verbose"), nb::arg("log_callback").none() = nb::none(),
    nb::arg("initial_solutions") = std::vector<std::vector<std::vector<int>>>(),
    nb::arg("initial_solutions_allow_infeasible") = false,
    nb::arg("outputs") = 0);

    // solve_cvrp_dist_mtx: with pre-computed distance matrix (zero-copy from numpy)
    m.def("solve_cvrp_dist_mtx", [](nb::ndarray<double, nb::ndim<1>, nb::c_contig> x,
                                     nb::ndarray<double, nb::ndim<1>, nb::c_contig> y,
                                     nb::ndarray<double, nb::ndim<2>, nb::c_contig> dist_mtx_arr,
                                     nb::ndarray<double, nb::ndim<1>, nb::c_contig> service,
                                     nb::ndarray<double, nb::ndim<1>, nb::c_contig> demand,
                                     double vehicleCapacity,
                                     double durationLimit,
                                     bool isDurationConstraint,
                                     int max_nbVeh,
                                     int nbGranular, int mu, int lambda_, int nbElite, int nbClose,
                                     int nbIterPenaltyManagement, double targetFeasible,
                                     double penaltyDecrease, double penaltyIncrease, int seed,
                                     int nbIter, int nbIterTraces, double timeLimit,
                                     bool useSwapStar, int numThreads,
                                     bool verbose,
                                     nb::handle log_callback,
                                     std::vector<std::vector<std::vector<int>>> initial_solutions,
                                     bool initial_solutions_allow_infeasible,
                                     int outputs) {
        const int n = static_cast<int>(x.shape(0));
        AlgorithmParameters ap = make_ap(nbGranular, mu, lambda_, nbElite, nbClose,
                                         nbIterPenaltyManagement, targetFeasible,
                                         penaltyDecrease, penaltyIncrease, seed, nbIter,
                                         nbIterTraces, timeLimit, useSwapStar,
                                         numThreads);
        // Recording the pool costs duplicate checks and copies during the run, so the
        // solver does it only when the pool is returned.
        ap.collectFeasiblePool = (outputs & CollectFeasiblePool) != 0;

        CallbackStreamBuf buf(log_callback);
        std::ostream log_stream(&buf);

        // Pass numpy distance matrix pointer directly to Params — zero copy
        const double* dm = dist_mtx_arr.data();

        PySolution result;
        {
            nb::gil_scoped_release release;
            Params params(x.data(), y.data(), dm, service.data(), demand.data(), n,
                          vehicleCapacity, durationLimit, max_nbVeh,
                          isDurationConstraint, verbose, ap, log_stream);
            Genetic solver(params);
            seed_population(solver, params, initial_solutions,
                            initial_solutions_allow_infeasible);
            solver.run();
            result = extract_solution(solver.population, params, outputs);
        }
        result.log = buf.get_log();
        return result;
    },
    nb::arg("x"), nb::arg("y"), nb::arg("dist_mtx_arr"),
    nb::arg("service"), nb::arg("demand"),
    nb::arg("vehicleCapacity"), nb::arg("durationLimit"),
    nb::arg("isDurationConstraint"),
    nb::arg("max_nbVeh"),
    nb::arg("nbGranular"), nb::arg("mu"), nb::arg("lambda_"), nb::arg("nbElite"), nb::arg("nbClose"),
    nb::arg("nbIterPenaltyManagement"), nb::arg("targetFeasible"),
    nb::arg("penaltyDecrease"), nb::arg("penaltyIncrease"), nb::arg("seed"),
    nb::arg("nbIter"), nb::arg("nbIterTraces"), nb::arg("timeLimit"),
    nb::arg("useSwapStar"), nb::arg("numThreads"),
    nb::arg("verbose"), nb::arg("log_callback").none() = nb::none(),
    nb::arg("initial_solutions") = std::vector<std::vector<std::vector<int>>>(),
    nb::arg("initial_solutions_allow_infeasible") = false,
    nb::arg("outputs") = 0);
}
