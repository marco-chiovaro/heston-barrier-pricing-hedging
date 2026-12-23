#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include "../include/process.hpp"
#include "../include/payoff.hpp"
#include "../include/option.hpp"
#include "../include/montecarlo.hpp"

namespace py = pybind11;

PYBIND11_MODULE(montecarlo_cpp, m) {
    m.doc() = "High-performance C++ Monte Carlo pricing & Heston barrier engine";

    py::class_<StochasticProcess>(m, "StochasticProcess");

    py::class_<GeometricBrownianMotion, StochasticProcess>(m, "GeometricBrownianMotion")
        .def(py::init<double, double>(), py::arg("drift"), py::arg("volatility"))
        .def("get_drift", &GeometricBrownianMotion::get_drift)
        .def("get_volatility", &GeometricBrownianMotion::get_volatility);

    py::class_<HestonProcess, StochasticProcess>(m, "HestonProcess")
        .def(py::init<double, double, double, double, double, double>(),
             py::arg("drift"), py::arg("v0"), py::arg("kappa"),
             py::arg("theta"), py::arg("xi"), py::arg("rho"))
        .def("get_drift", &HestonProcess::get_drift)
        .def("get_volatility", &HestonProcess::get_volatility);

    py::class_<Payoff>(m, "Payoff");
    py::class_<CallPayoff, Payoff>(m, "CallPayoff")
        .def(py::init<double>(), py::arg("strike"));
    py::class_<PutPayoff, Payoff>(m, "PutPayoff")
        .def(py::init<double>(), py::arg("strike"));

    py::class_<Option>(m, "Option");
    py::class_<EuropeanOption, Option>(m, "EuropeanOption")
        .def(py::init<const Payoff&>(), py::arg("payoff"), py::keep_alive<1, 2>());
    py::class_<AsianOption, Option>(m, "AsianOption")
        .def(py::init<const Payoff&>(), py::arg("payoff"), py::keep_alive<1, 2>());
    py::class_<DownAndInPutOption, Option>(m, "DownAndInPutOption")
        .def(py::init<const Payoff&, double>(),
             py::arg("payoff"), py::arg("barrier"), py::keep_alive<1, 2>())
        .def("get_barrier", &DownAndInPutOption::get_barrier);

    py::class_<RiskMetrics>(m, "RiskMetrics")
        .def_readonly("price", &RiskMetrics::price)
        .def_readonly("delta", &RiskMetrics::delta)
        .def_readonly("gamma", &RiskMetrics::gamma)
        .def_readonly("vega", &RiskMetrics::vega)
        .def_readonly("theta", &RiskMetrics::theta);

    py::class_<MonteCarloPricer>(m, "MonteCarloPricer")
        .def(py::init<long, int, double>(),
             py::arg("sims"), py::arg("steps"), py::arg("maturity"))
        .def_property_readonly("maturity", &MonteCarloPricer::get_maturity)
        .def_property_readonly("simulations", &MonteCarloPricer::get_simulations)
        .def_property_readonly("steps", &MonteCarloPricer::get_steps)
        .def("price", &MonteCarloPricer::price,
             py::arg("initial_spot"), py::arg("discount_rate"),
             py::arg("process"), py::arg("option"))
        .def("price_batch", &MonteCarloPricer::price_batch,
             py::arg("spots"), py::arg("maturities"),
             py::arg("r"), py::arg("process"), py::arg("option"))
        .def("generate_paths", [](const MonteCarloPricer& self,
                                  double initial_spot,
                                  const StochasticProcess& process) {
            std::vector<double> flat_paths = self.generate_paths(initial_spot, process);
            ssize_t rows = self.get_simulations();
            ssize_t cols = self.get_steps() + 1;
            return py::array_t<double>({rows, cols}, flat_paths.data());
        }, py::arg("initial_spot"), py::arg("process"))
        .def("calculate_all_risks", &MonteCarloPricer::calculate_all_risks,
             py::arg("initial_spot"), py::arg("r"),
             py::arg("process"), py::arg("option"))
        .def("calculate_all_risks_batch", [](const MonteCarloPricer& self,
                                             py::array_t<double> spots_array,
                                             py::array_t<double> times_array,
                                             double r,
                                             const StochasticProcess& process,
                                             const Option& option) {
            py::buffer_info spots_info = spots_array.request();
            py::buffer_info times_info = times_array.request();
            double* spots_ptr = static_cast<double*>(spots_info.ptr);
            double* times_ptr = static_cast<double*>(times_info.ptr);
            size_t n = spots_info.size;

            std::vector<double> spots_vec(spots_ptr, spots_ptr + n);
            std::vector<double> times_vec(times_ptr, times_ptr + n);

            RiskSurface surface = self.calculate_all_risks_batch(
                spots_vec, times_vec, r, process, option
            );

            py::dict out;
            out["prices"] = py::array_t<double>(n, surface.prices.data());
            out["deltas"] = py::array_t<double>(n, surface.deltas.data());
            out["gammas"] = py::array_t<double>(n, surface.gammas.data());
            out["vegas"]  = py::array_t<double>(n, surface.vegas.data());
            out["thetas"] = py::array_t<double>(n, surface.thetas.data());
            return out;
        }, py::arg("spots"), py::arg("maturities"),
           py::arg("r"), py::arg("process"), py::arg("option"));
}
