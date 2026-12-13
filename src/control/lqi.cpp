#include "dip/control/lqi.hpp"

#include "dip/control/lqr.hpp"

#include <stdexcept>

namespace dip {

AugmentedModel augment_integral(const Eigen::MatrixXd& A, const Eigen::MatrixXd& B,
                                const Eigen::MatrixXd& Cr) {
  //   A_aug = [ A   0 ]      B_aug = [ B ]
  //           [ Cr  0 ]              [ 0 ]
  const Eigen::Index n = A.rows();
  const Eigen::Index m = B.cols();
  const Eigen::Index p = Cr.rows();
  if (A.cols() != n || n == 0) {
    throw std::invalid_argument("augment_integral: A must be square and non-empty");
  }
  if (B.rows() != n || m == 0) {
    throw std::invalid_argument("augment_integral: B must have as many rows as A");
  }
  if (Cr.cols() != n || p == 0) {
    throw std::invalid_argument("augment_integral: Cr must have as many columns as A");
  }

  AugmentedModel aug;
  aug.A = Eigen::MatrixXd::Zero(n + p, n + p);
  aug.A.topLeftCorner(n, n) = A;
  aug.A.bottomLeftCorner(p, n) = Cr;
  aug.B = Eigen::MatrixXd::Zero(n + p, m);
  aug.B.topRows(n) = B;
  return aug;
}

LqiDesign design_lqi(const Eigen::MatrixXd& A, const Eigen::MatrixXd& B,
                     const Eigen::MatrixXd& Cr, const Eigen::MatrixXd& Q,
                     const Eigen::MatrixXd& R) {
  //   K_aug = [ Ks  Ki ] = lqr(A_aug, B_aug, Q, R)
  const AugmentedModel aug = augment_integral(A, B, Cr);
  const LqrDesign lqr = design_lqr(aug.A, aug.B, Q, R);

  LqiDesign lqi;
  lqi.Ks = lqr.K.leftCols(A.rows());
  lqi.Ki = lqr.K.rightCols(Cr.rows());
  lqi.P = lqr.P;
  lqi.closed_loop_poles = lqr.closed_loop_poles;
  return lqi;
}

}  // namespace dip
