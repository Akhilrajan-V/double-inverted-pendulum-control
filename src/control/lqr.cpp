#include "dip/control/lqr.hpp"

#include "dip/control/care.hpp"

#include <stdexcept>

namespace dip {

LqrDesign design_lqr(const Eigen::MatrixXd& A,
                     const Eigen::MatrixXd& B,
                     const Eigen::MatrixXd& Q,
                     const Eigen::MatrixXd& R) {
  //   K = R^-1 B^T P,   closed-loop poles = eig(A - B K)
  const CareSolution sol = solve_care(A, B, Q, R);
  LqrDesign lqr;
  lqr.P = sol.P;
  lqr.K = R.llt().solve(B.transpose() * sol.P);
  lqr.closed_loop_poles = (A - B * lqr.K).eigenvalues();
  return lqr;
}

}  // namespace dip
