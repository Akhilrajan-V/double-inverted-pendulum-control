#include "dip/control/lqr.hpp"
#include "dip/control/lqr_controller.hpp"
#include "dip/plant/double_inverted_pendulum.hpp"
#include "dip/plant/linear_plant.hpp"
#include "dip/sim/rk4.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>

namespace {

using Plant = dip::DoubleInvertedPendulum;
using Linear = dip::LinearPlant<6, 1>;
constexpr double kDeg = 3.14159265358979323846 / 180.0;

Eigen::MatrixXd nominal_gain() {
  const Plant plant;
  const auto lin = plant.linearize_upright();
  const Eigen::MatrixXd Q =
      Eigen::VectorXd((Eigen::VectorXd(6) << 10, 100, 100, 1, 1, 1).finished()).asDiagonal();
  const Eigen::MatrixXd R = Eigen::MatrixXd::Constant(1, 1, 0.1);
  return dip::design_lqr(lin.A, lin.B, Q, R).K;
}

/// Closed-loop simulation; returns the final state and the peak |F|.
template <class System>
Plant::State run(const System& sys, const dip::LqrController& ctrl, Plant::State s,
                 double duration, double dt, double* peak_force) {
  *peak_force = 0.0;
  const auto steps = std::lround(duration / dt);
  for (long k = 0; k < steps; ++k) {
    const Plant::Input u = ctrl.compute(s);
    *peak_force = std::fmax(*peak_force, std::abs(u(0)));
    s = dip::rk4_step(sys, s, u, dt);
  }
  return s;
}

Plant::State initial(double th1_deg, double th2_deg) {
  Plant::State s = Plant::State::Zero();
  s(1) = th1_deg * kDeg;
  s(2) = th2_deg * kDeg;
  return s;
}

TEST(LqrStep2Controller, ComputesMinusKs) {
  Eigen::MatrixXd K(1, 6);
  K << 1, 2, 3, 4, 5, 6;
  const dip::LqrController ctrl(K);
  Plant::State s;
  s << 1, 1, 1, 1, 1, 1;
  EXPECT_DOUBLE_EQ(ctrl.compute(s)(0), -21.0);
}

TEST(LqrStep2Controller, Saturates) {
  Eigen::MatrixXd K(1, 6);
  K << 100, 0, 0, 0, 0, 0;
  const dip::LqrController ctrl(K, 40.0);
  Plant::State s = Plant::State::Zero();
  s(0) = 1.0;
  EXPECT_DOUBLE_EQ(ctrl.compute(s)(0), -40.0);
  s(0) = -1.0;
  EXPECT_DOUBLE_EQ(ctrl.compute(s)(0), 40.0);
}

TEST(LqrStep2Controller, RejectsBadGainShape) {
  EXPECT_THROW(dip::LqrController(Eigen::MatrixXd::Ones(1, 5)), std::invalid_argument);
  EXPECT_THROW(dip::LqrController(Eigen::MatrixXd::Ones(1, 6), 0.0), std::invalid_argument);
}

TEST(LqrStep2ClosedLoop, StabilizesLinearPlant) {
  const Plant plant;
  const auto lin = plant.linearize_upright();
  const Linear linear(lin.A, lin.B);
  const dip::LqrController ctrl(nominal_gain());
  double peak = 0.0;
  const Plant::State s = run(linear, ctrl, initial(10, -5), 10.0, 1e-3, &peak);
  EXPECT_LT(s.norm(), 1e-3) << s.transpose();
}

TEST(LqrStep2ClosedLoop, StabilizesNonlinearPlantFromTenDegrees) {
  const Plant plant;
  const dip::LqrController ctrl(nominal_gain(), 40.0);
  double peak = 0.0;
  const Plant::State s = run(plant, ctrl, initial(10, -5), 10.0, 1e-3, &peak);
  EXPECT_LT(s.norm(), 1e-3) << s.transpose();
  EXPECT_LE(peak, 40.0);
}

// For small angles the nonlinear plant should track the linear prediction closely.
TEST(LqrStep2ClosedLoop, NonlinearMatchesLinearForSmallAngles) {
  const Plant plant;
  const auto lin = plant.linearize_upright();
  const Linear linear(lin.A, lin.B);
  const dip::LqrController ctrl(nominal_gain());
  double peak = 0.0;
  const Plant::State s_lin = run(linear, ctrl, initial(1, -0.5), 0.5, 1e-3, &peak);
  const Plant::State s_nl = run(plant, ctrl, initial(1, -0.5), 0.5, 1e-3, &peak);
  // Nonlinear terms are O(angle^2) relative: about 3e-4 at 1 degree. Allow 1%.
  EXPECT_LT((s_lin - s_nl).norm(), 1e-2 * initial(1, -0.5).norm());
}

}  // namespace
