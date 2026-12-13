#include "dip/math/discretize.hpp"

#include <unsupported/Eigen/MatrixFunctions>

#include <stdexcept>

namespace dip {

DiscreteModel discretize_zoh(const Eigen::MatrixXd& A, const Eigen::MatrixXd& B, double dt) {
  //   exp([A B; 0 0] dt) = [Ad Bd; 0 I]
  const Eigen::Index n = A.rows();
  const Eigen::Index m = B.cols();
  if (n == 0 || A.cols() != n || B.rows() != n || m == 0) {
    throw std::invalid_argument("discretize_zoh: A must be n x n and B n x m");
  }
  if (!(dt > 0.0)) throw std::invalid_argument("discretize_zoh: dt must be positive");

  Eigen::MatrixXd M = Eigen::MatrixXd::Zero(n + m, n + m);
  M.topLeftCorner(n, n) = A * dt;
  M.topRightCorner(n, m) = B * dt;
  const Eigen::MatrixXd E = M.exp();
  return DiscreteModel{E.topLeftCorner(n, n), E.topRightCorner(n, m)};
}

}  // namespace dip
