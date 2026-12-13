#pragma once

#include <Eigen/Dense>

namespace dip {

/// Infinite-horizon continuous-time LQR design.
///
/// Minimizes J = integral of (s^T Q s + u^T R u) dt for s_dot = A s + B u,
/// with the state feedback u = -K s.
struct LqrDesign {
  Eigen::MatrixXd K;                  ///< m x n gain, u = -K s
  Eigen::MatrixXd P;                  ///< CARE solution; optimal cost from s0 is s0^T P s0
  Eigen::VectorXcd closed_loop_poles; ///< eigenvalues of A - B K
};

/// @throws std::invalid_argument on bad shapes (via the CARE solver).
LqrDesign design_lqr(const Eigen::MatrixXd& A, const Eigen::MatrixXd& B,
                     const Eigen::MatrixXd& Q, const Eigen::MatrixXd& R);

}  // namespace dip
