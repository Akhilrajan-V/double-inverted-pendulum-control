#include "dip/plant/double_inverted_pendulum.hpp"
#include "dip/sim/rk4.hpp"

#include <gtest/gtest.h>

#include <cmath>

namespace {

/// Unit harmonic oscillator: x'' = -x, exact solution x = cos t from x(0) = 1.
struct Oscillator {
  using State = Eigen::Vector2d;
  using Input = Eigen::Matrix<double, 1, 1>;
  State derivative(const State& s, const Input&) const { return State(s(1), -s(0)); }
};

double oscillator_error(double dt) {
  const Oscillator sys;
  Oscillator::State s(1.0, 0.0);
  const auto steps = std::lround(1.0 / dt);
  for (long k = 0; k < steps; ++k) s = dip::rk4_step(sys, s, Oscillator::Input::Zero(), dt);
  return std::abs(s(0) - std::cos(1.0));
}

TEST(Rk4Test, IsFourthOrderAccurate) {
  // Halving dt should cut the global error by 2^4 = 16.
  const double ratio = oscillator_error(0.02) / oscillator_error(0.01);
  EXPECT_NEAR(ratio, 16.0, 1.0);
}

using Plant = dip::DoubleInvertedPendulum;

Plant::State simulate(const Plant& plant, Plant::State s, double duration, double dt,
                      double* max_energy_drift) {
  const double e0 = plant.total_energy(s);
  *max_energy_drift = 0.0;
  const auto steps = std::lround(duration / dt);
  for (long k = 0; k < steps; ++k) {
    s = dip::rk4_step(plant, s, Plant::Input::Zero(), dt);
    *max_energy_drift = std::fmax(*max_energy_drift, std::abs(plant.total_energy(s) - e0));
  }
  return s;
}

// Unforced, frictionless: total energy must be conserved. The links fall from
// near upright and swing through large, chaotic motions, which stresses the
// integrator far more than small oscillations would.
TEST(Rk4Test, ConservesEnergyOfUnforcedPendulum) {
  const Plant plant;
  Plant::State s0 = Plant::State::Zero();
  s0(1) = 0.3;
  s0(2) = -0.2;
  double drift = 0.0;
  simulate(plant, s0, 10.0, 1e-3, &drift);
  // Scale: the energy released by falling from upright is about 2 (d2 + d3) g = 11 J.
  // Measured drift at dt = 1 ms is about 6.4e-7 J and scales as dt^4 (about 1e-5 J at
  // 2 ms). The bound leaves headroom for compiler/platform differences, but any
  // modelling error (wrong sign or factor in M, C or G) shows up as drift of order 1 J.
  EXPECT_LT(drift, 5e-6) << "max |E - E0| = " << drift << " J";
}

TEST(Rk4Test, DampingDissipatesEnergy) {
  dip::DipParams p;
  p.cart_damping = 1.0;
  const Plant plant(p);
  Plant::State s = Plant::State::Zero();
  s(1) = 0.3;
  double e_prev = plant.total_energy(s);
  for (int k = 0; k < 5000; ++k) {
    s = dip::rk4_step(plant, s, Plant::Input::Zero(), 1e-3);
    const double e = plant.total_energy(s);
    EXPECT_LE(e, e_prev + 1e-9) << "energy increased at step " << k;
    e_prev = e;
  }
}

}  // namespace
