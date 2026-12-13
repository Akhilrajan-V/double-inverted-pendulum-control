#pragma once

#include <Eigen/Dense>

namespace dip {

struct DiscreteModel {
  Eigen::MatrixXd Ad;  ///< n x n
  Eigen::MatrixXd Bd;  ///< n x m
};

/// Exact zero-order-hold discretization of s_dot = A s + B u with period dt.
///
///   exp([A B; 0 0] dt) = [Ad Bd; 0 I],   Ad = e^{A dt},   Bd = int_0^dt e^{A t} dt B
///
/// @throws std::invalid_argument on bad shapes or dt <= 0.
DiscreteModel discretize_zoh(const Eigen::MatrixXd& A, const Eigen::MatrixXd& B, double dt);

}  // namespace dip
