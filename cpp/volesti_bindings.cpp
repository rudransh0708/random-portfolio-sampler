// The bridge from Python to volesti's uniform walks and its rounding.
#include <Eigen/Eigen>
#include <boost/random.hpp>
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>

#include "cartesian_geom/cartesian_kernel.h"
#include "convex_bodies/hpolytope.h"
#include "generators/boost_random_number_generator.hpp"
#include "preprocess/inscribed_ellipsoid_rounding.hpp"
#include "random_walks/uniform_billiard_walk.hpp"
#include "random_walks/uniform_cdhr_walk.hpp"
#include "random_walks/uniform_rdhr_walk.hpp"

namespace py = pybind11;

using Point = Cartesian<double>::Point;
using Body = HPolytope<Point>;
using Generator = BoostRandomNumberGenerator<boost::mt19937, double>;
using Samples = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

// The walks have different types in volesti, so this is a template: the compiler
// writes one copy of the function for each walk.
template <typename WalkType>
Samples run_chain(const Eigen::MatrixXd& A, const Eigen::VectorXd& b, const Eigen::VectorXd& start,
                  int n_samples, unsigned burn_in, unsigned thin, unsigned seed) {
    Body P(A.cols(), A, b);
    P.ComputeInnerBall();  // also scales the rows; the billiard walk needs both
    Generator rng(P.dimension());
    rng.set_seed(seed);
    Point p(start);
    typename WalkType::template Walk<Body, Generator> walk(P, p, rng);
    walk.apply(P, p, burn_in, rng);
    Samples kept(n_samples, A.cols());
    for (int i = 0; i < n_samples; ++i) {
        walk.apply(P, p, thin, rng);
        kept.row(i) = p.getCoefficients();
    }
    return kept;
}

// Returns (A, b, T, shift) of the rounded polytope. A rounded point y stands for
// the original point x = T y + shift.
py::tuple round_polytope(const Eigen::MatrixXd& A, const Eigen::VectorXd& b) {
    Body P(A.cols(), A, b);
    const Point centre = P.ComputeInnerBall().first;
    const auto [T, shift, volume_change] =
        inscribed_ellipsoid_rounding<Eigen::MatrixXd, Eigen::VectorXd, double>(P, centre);
    return py::make_tuple(P.get_mat(), P.get_vec(), T, shift);
}

PYBIND11_MODULE(volesti_core, m) {
    m.doc() = "volesti's uniform walks and rounding";
    m.def("hit_and_run", &run_chain<RDHRWalk>);
    m.def("coordinate", &run_chain<CDHRWalk>);
    m.def("billiard", &run_chain<BilliardWalk>);
    m.def("round_polytope", &round_polytope, py::arg("A"), py::arg("b"));
}
