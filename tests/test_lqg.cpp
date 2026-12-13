#include "dip/control/controller_suite.hpp"
#include "dip/control/lqr.hpp"
#include "dip/control/lqr_controller.hpp"
#include "dip/estimation/noisy_encoders.hpp"
#include "dip/estimation/observer.hpp"
#include "dip/math/discretize.hpp"
#include "dip/plant/double_inverted_pendulum.hpp"
#include "dip/sim/closed_loop.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <complex>

namespace {

using Plant = dip::DoubleInvertedPendulum;
using Eigen::MatrixXd;
constexpr double kDeg = 3.14159265358979323846 / 180.0;

Plant::State start(double th1_deg, double th2_deg) {
  Plant::State s = Plant::State::Zero();
  s(1) = th1_deg * kDeg;
  s(2) = th2_deg * kDeg;
  return s;
}

dip::ClosedLoopOptions noisy_options() {
  dip::ClosedLoopOptions opt;
  opt.duration = 10.0;
  opt.balance_tol = 2e-2;  // encoder noise leaves a small jitter in the state
  opt.stats_start = 3.0;
  return opt;
}

// ---------------------------------------------------------------- separation principle

TEST(LqgStep6Theory, SeparationPrincipleEigenvalues) {
  // Linear discrete loop in coordinates [x; s_hat_prior]. Its eigenvalues must be
  // eig(Ad - Bd K)  U  eig(Ad (I - L C)): controller and observer designed apart.
  const auto lin = Plant().linearize_upright();
  const double dt = 1e-3;
  const dip::DiscreteModel dm = dip::discretize_zoh(lin.A, lin.B, dt);
  const MatrixXd C = dip::NoisyEncoders::output_matrix();
  const MatrixXd Q =
      Eigen::VectorXd((Eigen::VectorXd(6) << 10, 100, 100, 1, 1, 1).finished()).asDiagonal();
  const MatrixXd K = dip::design_lqr(lin.A, lin.B, Q, MatrixXd::Constant(1, 1, 0.1)).K;
  const MatrixXd L = dip::luenberger_gain(lin.A, C, 20.0, dt);
  const dip::LqrController law(K);  // unsaturated

  // Build the 12 x 12 closed-loop map column by column from the real classes.
  MatrixXd M(12, 12);
  for (int j = 0; j < 12; ++j) {
    Eigen::VectorXd z = Eigen::VectorXd::Zero(12);
    z(j) = 1.0;
    const Plant::State x = z.head<6>();
    dip::LinearObserver obs(dm.Ad, dm.Bd, L, z.tail<6>());
    obs.update(C * x);
    const Plant::Input u = law.compute(obs.estimate());
    obs.predict(u);
    M.col(j) << dm.Ad * x + dm.Bd * u, obs.estimate();
  }

  const Eigen::VectorXcd got = M.eigenvalues();
  Eigen::VectorXcd expected(12);
  expected << (dm.Ad - dm.Bd * K).eigenvalues(),
      (dm.Ad * (MatrixXd::Identity(6, 6) - L * C)).eigenvalues();
  for (Eigen::Index i = 0; i < 12; ++i) {
    double best = 1e9;
    for (Eigen::Index j = 0; j < 12; ++j) best = std::fmin(best, std::abs(expected(i) - got(j)));
    EXPECT_LT(best, 1e-6) << expected(i);
    EXPECT_LT(std::abs(got(i)), 1.0) << got(i);
  }
}

// ---------------------------------------------------------------- the suite

TEST(LqgStep6Suite, EveryControllerBalancesFromFiveDegrees) {
  for (const dip::ControllerKind kind : dip::kAllControllers) {
    auto ctrl = dip::make_controller(kind);
    const auto r = dip::simulate_closed_loop(Plant{}, *ctrl, start(5, -3), noisy_options());
    // Judge positions, not the full state: with encoder noise the true velocities keep
    // jittering (|s| reaches ~0.03 for some noise seeds) while x, th1, th2 stay < ~0.011.
    EXPECT_FALSE(r.fell) << dip::to_string(kind);
    EXPECT_LT(r.final_state.head<3>().norm(), 2e-2)
        << dip::to_string(kind) << " final " << r.final_state.transpose();
    EXPECT_LT(r.rms_theta, 5e-3) << dip::to_string(kind);  // slow mode still settling at t = 3 s
  }
}

TEST(LqgStep6Suite, EstimateSeededFromFirstReadingThenTracks) {
  // Positions come from the first encoder reading, velocities start at 0 and must be learned.
  auto ctrl = dip::make_controller(dip::ControllerKind::Lqg);
  ASSERT_TRUE(ctrl->uses_observer());
  dip::ClosedLoopOptions opt = noisy_options();
  opt.duration = 0.5;
  const auto r = dip::simulate_closed_loop(Plant{}, *ctrl, start(5, -3), opt);
  ASSERT_FALSE(r.fell);
  EXPECT_LT((r.final_state - ctrl->estimate()).head<3>().norm(), 5e-3);
}

TEST(LqgStep6Suite, ResetReproducesTheSameRun) {
  auto ctrl = dip::make_controller(dip::ControllerKind::LqgIntegral);
  const auto a = dip::simulate_closed_loop(Plant{}, *ctrl, start(5, -3), noisy_options());
  ctrl->reset();
  const auto b = dip::simulate_closed_loop(Plant{}, *ctrl, start(5, -3), noisy_options());
  EXPECT_EQ(a.final_state, b.final_state);
  EXPECT_EQ(a.peak_force, b.peak_force);
}

TEST(LqgStep6Suite, IntegralActionWorksOnEncodersOnly) {
  // Constant 5 N push: LQG keeps an offset, LQG + integral removes it.
  dip::ClosedLoopOptions opt = noisy_options();
  opt.duration = 20.0;
  opt.disturbance_force = 5.0;
  opt.stats_start = 15.0;
  const auto lqg =
      dip::simulate_closed_loop(Plant{}, *dip::make_controller(dip::ControllerKind::Lqg),
                                Plant::State::Zero(), opt);
  const auto lqgi =
      dip::simulate_closed_loop(Plant{}, *dip::make_controller(dip::ControllerKind::LqgIntegral),
                                Plant::State::Zero(), opt);
  ASSERT_FALSE(lqg.fell);
  ASSERT_FALSE(lqgi.fell);
  EXPECT_GT(lqg.rms_x_error, 0.3);
  EXPECT_LT(lqgi.rms_x_error, 5e-3);
}

TEST(LqgStep6Suite, SurvivesRandomForceDisturbance) {
  // The disturbance the Kalman filter was designed for: 2 N white force on the cart.
  for (const dip::ControllerKind kind :
       {dip::ControllerKind::LqrLuenberger, dip::ControllerKind::Lqg}) {
    dip::ClosedLoopOptions opt = noisy_options();
    opt.force_noise_std = 2.0;
    opt.noise_seed = 5;
    opt.balance_tol = 1.0;  // judged on RMS below, not on the final sample
    const auto r = dip::simulate_closed_loop(Plant{}, *dip::make_controller(kind), start(5, -3), opt);
    EXPECT_FALSE(r.fell) << dip::to_string(kind);
    EXPECT_LT(r.rms_theta, 5e-3) << dip::to_string(kind);
  }
}

TEST(LqgStep6Suite, ControllerReceivesNoiseOnlyThroughEncoders) {
  // Full-state LQR sees the true state: zero sensor noise -> zero force at upright.
  auto lqr = dip::make_controller(dip::ControllerKind::Lqr);
  EXPECT_EQ(lqr->compute(Plant::State::Zero())(0), 0.0);
  // LQG at upright still reacts to encoder noise, but only slightly.
  auto lqg = dip::make_controller(dip::ControllerKind::Lqg);
  double peak = 0.0;
  for (int k = 0; k < 1000; ++k) peak = std::fmax(peak, std::abs(lqg->compute(Plant::State::Zero())(0)));
  EXPECT_GT(peak, 0.0);
  EXPECT_LT(peak, 40.0);
}

}  // namespace
