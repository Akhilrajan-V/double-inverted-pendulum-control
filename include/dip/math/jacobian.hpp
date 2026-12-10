#pragma once

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>

namespace dip {

/// Central-difference Jacobian of f: R^N -> R^M at x0.
///
/// The step for coordinate j is h * max(1, |x0_j|). Central differences have
/// O(h^2) truncation error and O(eps / h) round-off error. The default
/// h = 1e-6 balances the two for well-scaled double-precision functions,
/// giving about 1e-9 accuracy.
template <int M, int N, class F>
Eigen::Matrix<double, M, N> numerical_jacobian(F&& f, const Eigen::Matrix<double, N, 1>& x0,
                                               double h = 1e-6) {
  Eigen::Matrix<double, M, N> J;
  for (Eigen::Index j = 0; j < N; ++j) {
    const double step = h * std::max(1.0, std::abs(x0(j)));
    Eigen::Matrix<double, N, 1> xp = x0;
    Eigen::Matrix<double, N, 1> xm = x0;
    xp(j) += step;
    xm(j) -= step;
    const Eigen::Matrix<double, M, 1> fp = f(xp);
    const Eigen::Matrix<double, M, 1> fm = f(xm);
    J.col(j) = (fp - fm) / (2.0 * step);
  }
  return J;
}

}  // namespace dip
