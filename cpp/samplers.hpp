// What the sampler offers. The code itself is in samplers.cpp.
#pragma once

#include <Eigen/Dense>
#include <cstdint>

// One sample per row, stored row by row like a NumPy array.
using Samples = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

// How far we can move backwards and forwards along a line.
struct Chord {
    double t_min;
    double t_max;
};

enum class Walk { hit_and_run, coordinate };

// slack = b - A x (room left at each wall), rate = A d (how fast we approach it).
Chord chord_limits(const Eigen::VectorXd& slack, const Eigen::VectorXd& rate);

// Take burn_in steps, then keep every thin-th point of {x : A x <= b}.
Samples run_chain(const Eigen::MatrixXd& A, const Eigen::VectorXd& b, Eigen::VectorXd x,
                  Walk walk, int n_samples, int burn_in, int thin, std::uint64_t seed);
