#include "dip/control/lqr.hpp"
#include "dip/plant/double_inverted_pendulum.hpp"

#include <gtest/gtest.h>

#include <cmath>

namespace {

using Eigen::MatrixXd;

TEST(LqrStep1Gain, ScalarClosedForm) {
  // a = b = q = r = 1: p = 1 + sqrt(2), k = p, closed-loop pole a - b k = -sqrt(2).
  const MatrixXd one = MatrixXd::Ones(1, 1);
  const dip::LqrDesign d = dip::design_lqr(one, one, one, one);
  ASSERT_EQ(d.K.rows(), 1);
  ASSERT_EQ(d.K.cols(), 1);
  EXPECT_NEAR(d.K(0, 0), 1.0 + std::sqrt(2.0), 1e-12);
  ASSERT_EQ(d.closed_loop_poles.size(), 1);
  EXPECT_NEAR(d.closed_loop_poles(0).real(), -std::sqrt(2.0), 1e-12);
}

TEST(LqrStep1Gain, DoubleInvertedPendulumMatchesScipy) {
  const dip::DoubleInvertedPendulum plant;
  const auto lin = plant.linearize_upright();
  const MatrixXd Q = Eigen::VectorXd((Eigen::VectorXd(6) << 10, 100, 100, 1, 1, 1).finished()).asDiagonal();
  const MatrixXd R = MatrixXd::Constant(1, 1, 0.1);

  const dip::LqrDesign d = dip::design_lqr(lin.A, lin.B, Q, R);
  ASSERT_EQ(d.K.rows(), 1);
  ASSERT_EQ(d.K.cols(), 6);
  const Eigen::RowVectorXd K_ref = (Eigen::RowVectorXd(6) << 10.0, -247.403618063, 352.9791573376,
                                    16.5903782632, -1.6659903657, 57.1445779347)
                                       .finished();
  EXPECT_LT((d.K - K_ref).cwiseAbs().maxCoeff() / K_ref.cwiseAbs().maxCoeff(), 1e-8) << d.K;

  ASSERT_EQ(d.closed_loop_poles.size(), 6);
  for (Eigen::Index i = 0; i < 6; ++i) {
    EXPECT_LT(d.closed_loop_poles(i).real(), 0.0) << d.closed_loop_poles(i);
  }
}

}  // namespace
