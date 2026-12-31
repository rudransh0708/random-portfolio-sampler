// Hit-and-run and coordinate hit-and-run: the same steps as src/samplers.py.
#include "samplers.hpp"

#include <algorithm>
#include <limits>
#include <random>
#include <stdexcept>

Chord chord_limits(const Eigen::VectorXd& slack, const Eigen::VectorXd& rate) {
    constexpr double infinity = std::numeric_limits<double>::infinity();
    Chord chord{-infinity, infinity};
    for (Eigen::Index i = 0; i < rate.size(); ++i) {
        if (rate[i] > 0) {
            chord.t_max = std::min(chord.t_max, slack[i] / rate[i]);
        } else if (rate[i] < 0) {
            chord.t_min = std::max(chord.t_min, slack[i] / rate[i]);
        }
    }
    return chord;
}

namespace {  // private to this file

using Generator = std::mt19937_64;

// Fill d with a direction chosen evenly from all directions.
void random_direction(Eigen::VectorXd& d, Generator& rng) {
    std::normal_distribution<double> normal;
    for (double& entry : d) entry = normal(rng);
    d.normalize();
}

// Fill d with one coordinate axis, chosen at random.
void coordinate_direction(Eigen::VectorXd& d, Generator& rng) {
    std::uniform_int_distribution<Eigen::Index> pick(0, d.size() - 1);
    d.setZero();
    d[pick(rng)] = 1.0;
}

void check_inputs(const Eigen::MatrixXd& A, const Eigen::VectorXd& b, const Eigen::VectorXd& x,
                  int n_samples, int burn_in, int thin) {
    if (A.rows() != b.size() || A.cols() != x.size()) {
        throw std::invalid_argument("A, b and the starting point have mismatched sizes.");
    }
    if (n_samples < 0 || burn_in < 0 || thin < 1) {
        throw std::invalid_argument("Need n_samples >= 0, burn_in >= 0 and thin >= 1.");
    }
    if (((A * x).array() > b.array()).any()) {
        throw std::invalid_argument("The starting point breaks the rules.");
    }
}

}  // namespace

Samples run_chain(const Eigen::MatrixXd& A, const Eigen::VectorXd& b, Eigen::VectorXd x,
                  Walk walk, int n_samples, int burn_in, int thin, std::uint64_t seed) {
    check_inputs(A, b, x, n_samples, burn_in, thin);
    Generator rng(seed);
    Eigen::VectorXd d(x.size()), slack(b.size()), rate(b.size());

    auto step = [&] {
        if (walk == Walk::hit_and_run) {
            random_direction(d, rng);
        } else {
            coordinate_direction(d, rng);
        }
        slack.noalias() = b - A * x;
        slack = slack.cwiseMax(0.0);  // rounding can give -1e-17
        rate.noalias() = A * d;
        const Chord chord = chord_limits(slack, rate);
        const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
        x += (chord.t_min + u * (chord.t_max - chord.t_min)) * d;
    };

    for (int i = 0; i < burn_in; ++i) step();
    Samples kept(n_samples, x.size());
    for (int i = 0; i < n_samples; ++i) {
        for (int j = 0; j < thin; ++j) step();
        kept.row(i) = x;
    }
    return kept;
}
