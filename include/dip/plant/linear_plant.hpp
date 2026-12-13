#pragma once

#include <Eigen/Dense>

namespace dip {

/// Linear time-invariant plant s_dot = A s + B u with fixed dimensions.
/// Satisfies the same interface as the nonlinear plant, so rk4_step and the
/// controllers work on either.
template <int Nx, int Nu>
class LinearPlant {
 public:
  using State = Eigen::Matrix<double, Nx, 1>;
  using Input = Eigen::Matrix<double, Nu, 1>;
  using MatA = Eigen::Matrix<double, Nx, Nx>;
  using MatB = Eigen::Matrix<double, Nx, Nu>;

  LinearPlant(const MatA& A, const MatB& B) : A_(A), B_(B) {}

  State derivative(const State& s, const Input& u) const { return A_ * s + B_ * u; }

  const MatA& A() const { return A_; }
  const MatB& B() const { return B_; }

 private:
  MatA A_;
  MatB B_;
};

}  // namespace dip
