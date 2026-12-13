#include "dip/control/lqi.hpp"
#include "dip/control/lqi_controller.hpp"
#include "dip/control/lqr.hpp"
#include "dip/control/lqr_controller.hpp"
#include "dip/plant/double_inverted_pendulum.hpp"
#include "dip/sim/closed_loop.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>

namespace {

using Plant = dip::DoubleInvertedPendulum;
using Eigen::MatrixXd;

/// Plant with a constant extra force on the cart (tilted track, friction bias...).
struct PushedPlant {
  using State = Plant::State;
  using Input = Plant::Input;
  Plant plant;
  double push = 0.0;
  State derivative(const State& s, const Input& u) const {
    return plant.derivative(s, u + Input(push));
  }
};

constexpr double kDt = 1e-3;

dip::LqiDesign nominal_lqi() {
  const Plant plant;
  const auto lin = plant.linearize_upright();
  MatrixXd Cr = MatrixXd::Zero(1, 6);
  Cr(0, 0) = 1.0;
  const MatrixXd Q =
      Eigen::VectorXd((Eigen::VectorXd(7) << 10, 100, 100, 1, 1, 1, 50).finished()).asDiagonal();
  return dip::design_lqi(lin.A, lin.B, Cr, Q, MatrixXd::Constant(1, 1, 0.1));
}

MatrixXd nominal_lqr_gain() {
  const Plant plant;
  const auto lin = plant.linearize_upright();
  const MatrixXd Q =
      Eigen::VectorXd((Eigen::VectorXd(6) << 10, 100, 100, 1, 1, 1).finished()).asDiagonal();
  return dip::design_lqr(lin.A, lin.B, Q, MatrixXd::Constant(1, 1, 0.1)).K;
}

MatrixXd row(double a, double b = 0, double c = 0, double d = 0, double e = 0, double f = 0) {
  return (MatrixXd(1, 6) << a, b, c, d, e, f).finished();
}

// ---------------------------------------------------------------- the law

TEST(LqiStep2Controller, RejectsBadArguments) {
  EXPECT_THROW(dip::LqiController(MatrixXd::Ones(1, 5), 1.0, kDt), std::invalid_argument);
  EXPECT_THROW(dip::LqiController(row(1), 1.0, 0.0), std::invalid_argument);
  EXPECT_THROW(dip::LqiController(row(1), 1.0, kDt, -1.0), std::invalid_argument);
  EXPECT_THROW(dip::LqiController(row(1), std::nan(""), kDt), std::invalid_argument);
}

TEST(LqiStep2Controller, ComputesLawThenIntegrates) {
  // Ks s = 21, x = 1: first tick uses z = 0, then z = e dt = 0.1.
  dip::LqiController ctrl(row(1, 2, 3, 4, 5, 6), 2.0, 0.1);
  Plant::State s;
  s << 1, 1, 1, 1, 1, 1;
  EXPECT_DOUBLE_EQ(ctrl.compute(s)(0), -21.0);
  EXPECT_DOUBLE_EQ(ctrl.integral(), 0.1);
  EXPECT_DOUBLE_EQ(ctrl.compute(s)(0), -21.0 - 2.0 * 0.1);
  EXPECT_DOUBLE_EQ(ctrl.integral(), 0.2);
  ctrl.reset();
  EXPECT_DOUBLE_EQ(ctrl.integral(), 0.0);
}

TEST(LqiStep2Controller, AtTheReferenceNoForceAndNoIntegration) {
  dip::LqiController ctrl(row(10, 1, 1), 5.0, kDt);
  ctrl.set_reference(0.7);
  Plant::State s = Plant::State::Zero();
  s(0) = 0.7;
  EXPECT_DOUBLE_EQ(ctrl.compute(s)(0), 0.0);
  EXPECT_DOUBLE_EQ(ctrl.integral(), 0.0);
}

TEST(LqiStep2Controller, AntiWindupHoldsIntegralWhenPushingIntoLimit) {
  // F_raw = -100 (saturated at -40). Integrating e = +1 makes F more negative: hold.
  dip::LqiController ctrl(row(100), 1.0, kDt, 40.0);
  Plant::State s = Plant::State::Zero();
  s(0) = 1.0;
  for (int i = 0; i < 100; ++i) EXPECT_DOUBLE_EQ(ctrl.compute(s)(0), -40.0);
  EXPECT_DOUBLE_EQ(ctrl.integral(), 0.0);
}

TEST(LqiStep2Controller, IntegratesWhenSaturatedButHelpingOut) {
  // F_raw = +100 (saturated at +40). Integrating e = +1 lowers F: allowed.
  dip::LqiController ctrl(row(-100), 1.0, kDt, 40.0);
  Plant::State s = Plant::State::Zero();
  s(0) = 1.0;
  for (int i = 0; i < 100; ++i) ctrl.compute(s);
  EXPECT_NEAR(ctrl.integral(), 100 * kDt, 1e-12);
}

// ---------------------------------------------------------------- closed loop

TEST(LqiStep2ClosedLoop, LqrLeavesOffsetUnderConstantPush) {
  const PushedPlant plant{Plant{}, 5.0};
  dip::ClosedLoopOptions opt;
  opt.duration = 20.0;
  const auto r = dip::simulate_closed_loop(plant, dip::LqrController(nominal_lqr_gain(), 40.0),
                                           Plant::State::Zero(), opt);
  ASSERT_FALSE(r.fell);
  // Steady state: K1 x = push  ->  x = 5 / 10 = 0.5 m.
  EXPECT_NEAR(r.final_state(0), 0.5, 1e-3);
}

TEST(LqiStep2ClosedLoop, LqiRemovesOffsetUnderConstantPush) {
  const PushedPlant plant{Plant{}, 5.0};
  const dip::LqiDesign d = nominal_lqi();
  dip::ClosedLoopOptions opt;
  opt.duration = 20.0;
  dip::LqiController ctrl(d.Ks, d.Ki(0, 0), opt.dt, 40.0);
  const auto r = dip::simulate_closed_loop(plant, ctrl, Plant::State::Zero(), opt);
  ASSERT_FALSE(r.fell);
  EXPECT_LT(std::abs(r.final_state(0)), 1e-3) << r.final_state.transpose();
  // The integrator now supplies the force that cancels the push: -ki z = -push.
  EXPECT_NEAR(-d.Ki(0, 0) * ctrl.integral(), -5.0, 1e-2);
}

TEST(LqiStep2ClosedLoop, TracksCartPositionStep) {
  const dip::LqiDesign d = nominal_lqi();
  dip::ClosedLoopOptions opt;
  opt.duration = 20.0;
  dip::LqiController ctrl(d.Ks, d.Ki(0, 0), opt.dt, 40.0);
  ctrl.set_reference(0.5);
  const auto r = dip::simulate_closed_loop(Plant{}, ctrl, Plant::State::Zero(), opt);
  ASSERT_FALSE(r.fell);
  EXPECT_NEAR(r.final_state(0), 0.5, 1e-3);
  EXPECT_LT(r.final_state.tail<5>().norm(), 1e-3);
}

}  // namespace
