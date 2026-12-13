#include "dip/control/lqi.hpp"
#include "dip/control/lqr.hpp"
#include "dip/plant/double_inverted_pendulum.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>

namespace {

using Eigen::MatrixXd;

MatrixXd cart_position_row() {
  MatrixXd Cr = MatrixXd::Zero(1, 6);
  Cr(0, 0) = 1.0;  // integrate x
  return Cr;
}

MatrixXd lqi_weights() {
  // Phase 3 weights plus 50 on the cart-position integrator.
  return Eigen::VectorXd((Eigen::VectorXd(7) << 10, 100, 100, 1, 1, 1, 50).finished()).asDiagonal();
}

TEST(LqiStep1Augment, BlocksAreInPlace) {
  const MatrixXd A = (MatrixXd(2, 2) << 1, 2, 3, 4).finished();
  const MatrixXd B = (MatrixXd(2, 1) << 5, 6).finished();
  const MatrixXd Cr = (MatrixXd(1, 2) << 7, 8).finished();

  const dip::AugmentedModel aug = dip::augment_integral(A, B, Cr);
  const MatrixXd A_ref = (MatrixXd(3, 3) << 1, 2, 0,
                                            3, 4, 0,
                                            7, 8, 0).finished();
  const MatrixXd B_ref = (MatrixXd(3, 1) << 5, 6, 0).finished();
  EXPECT_EQ(aug.A, A_ref);
  EXPECT_EQ(aug.B, B_ref);
}

TEST(LqiStep1Augment, RejectsBadShapes) {
  const MatrixXd A = MatrixXd::Identity(2, 2);
  const MatrixXd B = MatrixXd::Ones(2, 1);
  EXPECT_THROW(dip::augment_integral(MatrixXd::Ones(2, 3), B, MatrixXd::Ones(1, 2)),
               std::invalid_argument);                                       // A not square
  EXPECT_THROW(dip::augment_integral(A, MatrixXd::Ones(3, 1), MatrixXd::Ones(1, 2)),
               std::invalid_argument);                                       // B rows != n
  EXPECT_THROW(dip::augment_integral(A, B, MatrixXd::Ones(1, 3)),
               std::invalid_argument);                                       // Cr cols != n
}

TEST(LqiStep1Augment, PendulumWithCartIntegratorIsControllable) {
  const dip::DoubleInvertedPendulum plant;
  const auto lin = plant.linearize_upright();
  const dip::AugmentedModel aug = dip::augment_integral(lin.A, lin.B, cart_position_row());
  ASSERT_EQ(aug.A.rows(), 7);
  ASSERT_EQ(aug.B.rows(), 7);

  MatrixXd ctrb(7, 7);
  MatrixXd col = aug.B;
  for (int i = 0; i < 7; ++i) {
    ctrb.col(i) = col;
    col = aug.A * col;
  }
  Eigen::FullPivLU<MatrixXd> lu(ctrb);
  lu.setThreshold(1e-10);
  EXPECT_EQ(lu.rank(), 7);
}

TEST(LqiStep1Design, IntegratorPlantGivesDoubleIntegratorGains) {
  // Plant s_dot = u, integrate s: augmented model is a double integrator.
  // With Q = I, R = 1 its LQR gain is [sqrt(3), 1].
  const MatrixXd zero = MatrixXd::Zero(1, 1);
  const MatrixXd one = MatrixXd::Ones(1, 1);
  const dip::LqiDesign d = dip::design_lqi(zero, one, one, MatrixXd::Identity(2, 2), one);
  ASSERT_EQ(d.Ks.rows(), 1);
  ASSERT_EQ(d.Ks.cols(), 1);
  ASSERT_EQ(d.Ki.rows(), 1);
  ASSERT_EQ(d.Ki.cols(), 1);
  EXPECT_NEAR(d.Ks(0, 0), std::sqrt(3.0), 1e-12);
  EXPECT_NEAR(d.Ki(0, 0), 1.0, 1e-12);
}

TEST(LqiStep1Design, PendulumLqiIsStableAndConsistentWithLqr) {
  const dip::DoubleInvertedPendulum plant;
  const auto lin = plant.linearize_upright();
  const MatrixXd Cr = cart_position_row();
  const MatrixXd Q = lqi_weights();
  const MatrixXd R = MatrixXd::Constant(1, 1, 0.1);

  const dip::LqiDesign d = dip::design_lqi(lin.A, lin.B, Cr, Q, R);
  ASSERT_EQ(d.Ks.cols(), 6);
  ASSERT_EQ(d.Ki.cols(), 1);
  ASSERT_EQ(d.P.rows(), 7);
  ASSERT_EQ(d.closed_loop_poles.size(), 7);
  for (Eigen::Index i = 0; i < 7; ++i) {
    EXPECT_LT(d.closed_loop_poles(i).real(), 0.0) << d.closed_loop_poles(i);
  }

  // [Ks Ki] must be exactly the LQR gain of the augmented model.
  const dip::AugmentedModel aug = dip::augment_integral(lin.A, lin.B, Cr);
  const dip::LqrDesign ref = dip::design_lqr(aug.A, aug.B, Q, R);
  MatrixXd K(1, 7);
  K << d.Ks, d.Ki;
  EXPECT_LT((K - ref.K).cwiseAbs().maxCoeff(), 1e-9 * ref.K.cwiseAbs().maxCoeff());
}

}  // namespace
