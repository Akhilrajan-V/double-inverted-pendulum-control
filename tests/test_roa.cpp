#include "dip/control/lqr.hpp"
#include "dip/control/lqr_controller.hpp"
#include "dip/plant/double_inverted_pendulum.hpp"
#include "dip/sim/closed_loop.hpp"

#include <gtest/gtest.h>

namespace {

using Plant = dip::DoubleInvertedPendulum;
constexpr double kDeg = 3.14159265358979323846 / 180.0;

dip::LqrController make_controller(double force_limit) {
  const Plant plant;
  const auto lin = plant.linearize_upright();
  const Eigen::MatrixXd Q =
      Eigen::VectorXd((Eigen::VectorXd(6) << 10, 100, 100, 1, 1, 1).finished()).asDiagonal();
  const Eigen::MatrixXd R = Eigen::MatrixXd::Constant(1, 1, 0.1);
  return dip::LqrController(dip::design_lqr(lin.A, lin.B, Q, R).K, force_limit);
}

Plant::State start(double th1_deg, double th2_deg) {
  Plant::State s = Plant::State::Zero();
  s(1) = th1_deg * kDeg;
  s(2) = th2_deg * kDeg;
  return s;
}

TEST(LqrStep3ClosedLoop, BalancesFromSmallAngle) {
  const auto r = dip::simulate_closed_loop(Plant{}, make_controller(40.0), start(10, -5),
                                           dip::ClosedLoopOptions{});
  EXPECT_TRUE(r.balanced);
  EXPECT_FALSE(r.fell);
  EXPECT_GT(r.peak_force, 0.0);
  EXPECT_LE(r.peak_force, 40.0);
  EXPECT_GT(r.settle_time, 0.5);
  EXPECT_LT(r.settle_time, 10.0);
}

TEST(LqrStep3ClosedLoop, FallsFromLargeAngle) {
  const auto r = dip::simulate_closed_loop(Plant{}, make_controller(40.0), start(40, -20),
                                           dip::ClosedLoopOptions{});
  EXPECT_FALSE(r.balanced);
  EXPECT_TRUE(r.fell);
  EXPECT_GT(r.saturated_time, 0.0);
}

TEST(LqrStep3ClosedLoop, StartingUprightNeedsNoForce) {
  const auto r = dip::simulate_closed_loop(Plant{}, make_controller(40.0), Plant::State::Zero(),
                                           dip::ClosedLoopOptions{});
  EXPECT_TRUE(r.balanced);
  EXPECT_EQ(r.peak_force, 0.0);
  EXPECT_EQ(r.settle_time, 0.0);
}

TEST(LqrStep3ClosedLoop, RegionIsElongatedAlongTheSlowMode) {
  // Links leaning the same way (slow mode) is recoverable far beyond the
  // opposite-lean (zig-zag) direction.
  const dip::ClosedLoopOptions opt;
  EXPECT_TRUE(dip::simulate_closed_loop(Plant{}, make_controller(40.0), start(15, 15), opt).balanced);
  EXPECT_FALSE(dip::simulate_closed_loop(Plant{}, make_controller(40.0), start(20, -10), opt).balanced);
}

TEST(LqrStep3ClosedLoop, LargeAngleFailureIsNonlinearNotSaturation) {
  // 20 / -10 deg fails even with an effectively unlimited actuator: the linear
  // model the gain was designed on is simply wrong that far from upright.
  const auto r = dip::simulate_closed_loop(Plant{}, make_controller(1e5), start(20, -10),
                                           dip::ClosedLoopOptions{});
  EXPECT_FALSE(r.balanced);
  EXPECT_EQ(r.saturated_time, 0.0);
}

}  // namespace
