// The bridge to Python: pybind11 turns NumPy arrays into Eigen objects and back.
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>

#include "samplers.hpp"

namespace py = pybind11;

PYBIND11_MODULE(cpp_core, m) {
    m.doc() = "C++ hit-and-run samplers";

    py::enum_<Walk>(m, "Walk")
        .value("hit_and_run", Walk::hit_and_run)
        .value("coordinate", Walk::coordinate);

    m.def("chord_limits", [](const Eigen::VectorXd& slack, const Eigen::VectorXd& rate) {
        const Chord chord = chord_limits(slack, rate);
        return py::make_tuple(chord.t_min, chord.t_max);
    }, py::arg("slack"), py::arg("rate"));

    m.def("run_chain", &run_chain, py::arg("A"), py::arg("b"), py::arg("start"), py::arg("walk"),
          py::arg("n_samples"), py::arg("burn_in"), py::arg("thin"), py::arg("seed"));
}
