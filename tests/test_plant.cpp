// Validation of the plant model against identities from docs/equations_of_motion.md.

#include "dip/math/jacobian.hpp"
#include "dip/plant/double_inverted_pendulum.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using Plant = dip::DoubleInvertedPendulum;
constexpr double kPi = 3.14159265358979323846;

class PlantTest : public ::testing::Test {
 protected:
  Plant plant_{};
  std::mt19937 rng_{42};

  Plant::Config random_config(double range = kPi) {
    std::uniform_real_distribution<double> dist(-range, range);
    return Plant::Config(dist(rng_), dist(rng_), dist(rng_));
  }
};

TEST_F(PlantTest, RejectsNonPhysicalParameters) {
  dip::DipParams p;
  p.m2 = 0.0;
  EXPECT_THROW(Plant{p}, std::invalid_argument);
  p = dip::DipParams{};
  p.l1 = -1.0;
  EXPECT_THROW(Plant{p}, std::invalid_argument);
  p = dip::DipParams{};
  p.cart_damping = -0.1;
  EXPECT_THROW(Plant{p}, std::invalid_argument);
}

TEST_F(PlantTest, UprightIsAnEquilibrium) {
  const Plant::State sd = plant_.derivative(Plant::State::Zero(), Plant::Input::Zero());
  EXPECT_LT(sd.norm(), 1e-15);
}

TEST_F(PlantTest, HangingDownIsAnEquilibrium) {
  Plant::State s = Plant::State::Zero();
  s(1) = kPi;
  s(2) = kPi;
  EXPECT_LT(plant_.derivative(s, Plant::Input::Zero()).norm(), 1e-12);
}

TEST_F(PlantTest, MassMatrixIsSymmetricPositiveDefinite) {
  for (int trial = 0; trial < 200; ++trial) {
    const Plant::MatQ M = plant_.mass_matrix(random_config());
    EXPECT_LT((M - M.transpose()).norm(), 1e-15);
    const Eigen::SelfAdjointEigenSolver<Plant::MatQ> eig(M);
    EXPECT_GT(eig.eigenvalues().minCoeff(), 0.0);
  }
}

TEST_F(PlantTest, GravityVectorIsGradientOfPotential) {
  for (int trial = 0; trial < 50; ++trial) {
    const Plant::Config q = random_config();
    const auto V = [&](const Plant::Config& qq) {
      Plant::State s = Plant::State::Zero();
      s.head<3>() = qq;
      return Eigen::Matrix<double, 1, 1>(plant_.potential_energy(s));
    };
    const Eigen::Matrix<double, 1, 3> dV = dip::numerical_jacobian<1, 3>(V, q);
    EXPECT_LT((dV.transpose() - plant_.gravity_vector(q)).norm(), 1e-8);
  }
}

// Mdot - 2C must be skew-symmetric for the Christoffel choice of C.
TEST_F(PlantTest, MdotMinusTwoCIsSkewSymmetric) {
  for (int trial = 0; trial < 100; ++trial) {
    const Plant::Config q = random_config();
    const Plant::Config qd = random_config(5.0);
    // Mdot = dM/dt along qd, by central difference.
    const double h = 1e-6;
    const Plant::MatQ Mdot =
        (plant_.mass_matrix(q + h * qd) - plant_.mass_matrix(q - h * qd)) / (2.0 * h);
    const Plant::MatQ S = Mdot - 2.0 * plant_.coriolis_matrix(q, qd);
    EXPECT_LT((S + S.transpose()).norm(), 1e-7) << "q = " << q.transpose();
  }
}

// Passivity: dE/dt = F xd - b xd^2 along any trajectory.
TEST_F(PlantTest, EnergyRateEqualsInputPower) {
  dip::DipParams p;
  p.cart_damping = 0.3;
  const Plant plant(p);
  std::uniform_real_distribution<double> force(-20.0, 20.0);
  for (int trial = 0; trial < 100; ++trial) {
    Plant::State s;
    s << random_config(), random_config(4.0);
    const Plant::Input u = Plant::Input::Constant(force(rng_));
    const Plant::State sd = plant.derivative(s, u);
    const double h = 1e-6;
    const double dEdt =
        (plant.total_energy(s + h * sd) - plant.total_energy(s - h * sd)) / (2.0 * h);
    const double xd = s(3);
    EXPECT_NEAR(dEdt, u(0) * xd - p.cart_damping * xd * xd, 1e-6);
  }
}

TEST_F(PlantTest, AnalyticLinearizationMatchesFiniteDifference) {
  for (double damping : {0.0, 0.5}) {
    dip::DipParams p;
    p.cart_damping = damping;
    const Plant plant(p);
    const Plant::Linearization lin = plant.linearize_upright();

    const auto f_s = [&](const Plant::State& s) { return plant.derivative(s, Plant::Input::Zero()); };
    const auto f_u = [&](const Plant::Input& u) { return plant.derivative(Plant::State::Zero(), u); };
    const Plant::MatA A_fd = dip::numerical_jacobian<6, 6>(f_s, Plant::State::Zero().eval());
    const Plant::MatB B_fd = dip::numerical_jacobian<6, 1>(f_u, Plant::Input::Zero().eval());

    EXPECT_LT((lin.A - A_fd).cwiseAbs().maxCoeff(), 1e-7) << "damping = " << damping;
    EXPECT_LT((lin.B - B_fd).cwiseAbs().maxCoeff(), 1e-7) << "damping = " << damping;
  }
}

TEST_F(PlantTest, OpenLoopPolesMatchDerivation) {
  const Plant::MatA A = plant_.linearize_upright().A;
  const Eigen::EigenSolver<Plant::MatA> eig(A);
  std::vector<double> re;
  for (Eigen::Index i = 0; i < 6; ++i) {
    EXPECT_NEAR(eig.eigenvalues()(i).imag(), 0.0, 1e-6);
    re.push_back(eig.eigenvalues()(i).real());
  }
  std::sort(re.begin(), re.end());
  const std::vector<double> expected = {-9.72293, -3.99171, 0.0, 0.0, 3.99171, 9.72293};
  for (std::size_t i = 0; i < re.size(); ++i) {
    EXPECT_NEAR(re[i], expected[i], 1e-4);
  }
}

TEST_F(PlantTest, LinearizationIsControllable) {
  const Plant::Linearization lin = plant_.linearize_upright();
  Eigen::Matrix<double, 6, 6> ctrb;
  Plant::MatB col = lin.B;
  for (Eigen::Index k = 0; k < 6; ++k) {
    ctrb.col(k) = col;
    col = lin.A * col;
  }
  const Eigen::FullPivLU<Eigen::Matrix<double, 6, 6>> lu(ctrb);
  EXPECT_EQ(lu.rank(), 6);
}

// Hanging down is a stable equilibrium: all eigenvalues on the imaginary axis.
TEST_F(PlantTest, HangingDownLinearizationIsMarginallyStable) {
  Plant::State down = Plant::State::Zero();
  down(1) = kPi;
  down(2) = kPi;
  const auto f = [&](const Plant::State& s) { return plant_.derivative(s, Plant::Input::Zero()); };
  const Plant::MatA A = dip::numerical_jacobian<6, 6>(f, down);
  const Eigen::EigenSolver<Plant::MatA> eig(A);
  for (Eigen::Index i = 0; i < 6; ++i) {
    EXPECT_NEAR(eig.eigenvalues()(i).real(), 0.0, 1e-4);
  }
}

}  // namespace
