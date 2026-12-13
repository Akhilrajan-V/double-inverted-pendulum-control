#include "dip/estimation/noisy_encoders.hpp"
#include "dip/plant/double_inverted_pendulum.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>

namespace {

using Plant = dip::DoubleInvertedPendulum;
using Enc = dip::NoisyEncoders;

Plant::State sample_state() {
  Plant::State s;
  s << 0.3, 0.1, -0.2, 1.0, 2.0, 3.0;
  return s;
}

int observability_rank(const Plant::MatA& A, const Eigen::MatrixXd& C) {
  const Eigen::Index p = C.rows();
  Eigen::MatrixXd obs(6 * p, 6);
  Eigen::MatrixXd row = C;
  for (int i = 0; i < 6; ++i) {
    obs.middleRows(i * p, p) = row;
    row = row * A;
  }
  Eigen::FullPivLU<Eigen::MatrixXd> lu(obs);
  lu.setThreshold(1e-10);
  return static_cast<int>(lu.rank());
}

TEST(EncoderStep3Model, OutputMatrixPicksPositions) {
  const Plant::State s = sample_state();
  EXPECT_EQ(Enc::output_matrix() * s, Enc::ideal(s));
  EXPECT_EQ(Enc::ideal(s), Plant::positions(s));
}

TEST(EncoderStep3Model, RejectsBadStddev) {
  EXPECT_THROW(Enc(Enc::Output(-1e-3, 0, 0)), std::invalid_argument);
  EXPECT_THROW(Enc(Enc::Output(0, std::numeric_limits<double>::quiet_NaN(), 0)),
               std::invalid_argument);
}

TEST(EncoderStep3Model, ZeroNoiseIsExact) {
  Enc enc(Enc::Output::Zero());
  const Plant::State s = sample_state();
  EXPECT_EQ(enc.measure(s), Enc::ideal(s));
}

TEST(EncoderStep3Model, CovarianceIsDiagonalOfVariances) {
  const Enc enc(Enc::Output(1e-3, 2e-3, 3e-3));
  const Enc::MatR R = enc.covariance();
  EXPECT_DOUBLE_EQ(R(0, 0), 1e-6);
  EXPECT_DOUBLE_EQ(R(1, 1), 4e-6);
  EXPECT_DOUBLE_EQ(R(2, 2), 9e-6);
  EXPECT_EQ((R - Enc::MatR(R.diagonal().asDiagonal())).norm(), 0.0);
}

TEST(EncoderStep3Noise, SameSeedRepeatsDifferentSeedDiffers) {
  const Enc::Output sigma(1e-3, 1e-3, 1e-3);
  Enc a(sigma, 42), b(sigma, 42), c(sigma, 7);
  const Plant::State s = sample_state();
  for (int i = 0; i < 10; ++i) {
    const Enc::Output ya = a.measure(s);
    EXPECT_EQ(ya, b.measure(s));
    EXPECT_NE(ya, c.measure(s));
  }
}

TEST(EncoderStep3Noise, SampleStatisticsMatchModel) {
  // 200k samples: mean within 5 standard errors, stddev within 1%, channels uncorrelated.
  const Enc::Output sigma(5e-4, 1e-3, 2e-3);
  Enc enc(sigma, 1);
  const Plant::State s = sample_state();
  constexpr int N = 200000;
  Enc::Output sum = Enc::Output::Zero();
  Enc::MatR sum_sq = Enc::MatR::Zero();
  for (int k = 0; k < N; ++k) {
    const Enc::Output v = enc.measure(s) - Enc::ideal(s);
    sum += v;
    sum_sq += v * v.transpose();
  }
  const Enc::Output mean = sum / N;
  const Enc::MatR cov = sum_sq / N - mean * mean.transpose();
  for (int i = 0; i < 3; ++i) {
    EXPECT_LT(std::abs(mean(i)), 5.0 * sigma(i) / std::sqrt(double(N))) << i;
    EXPECT_NEAR(std::sqrt(cov(i, i)), sigma(i), 0.01 * sigma(i)) << i;
    for (int j = 0; j < i; ++j) {
      EXPECT_LT(std::abs(cov(i, j)) / (sigma(i) * sigma(j)), 0.01) << i << "," << j;
    }
  }
}

TEST(EncoderStep3Observability, EncodersSeeTheWholeState) {
  // rank [C; CA; ...; CA^5] = 6: velocities can be reconstructed from positions.
  const auto lin = Plant().linearize_upright();
  EXPECT_EQ(observability_rank(lin.A, Enc::output_matrix()), 6);
  // Angles only (no cart encoder): the cart position drifts unseen.
  EXPECT_LT(observability_rank(lin.A, Enc::output_matrix().bottomRows(2)), 6);
}

TEST(EncoderStep3Observability, FiniteDifferenceVelocityAmplifiesNoise) {
  // (y_k - y_{k-1}) / dt has stddev sqrt(2) sigma / dt: 1 mrad noise at 1 kHz -> 1.4 rad/s.
  // This is why we need an observer instead of differentiating encoder readings.
  const double sigma = 1e-3, dt = 1e-3;
  Enc enc(Enc::Output(sigma, sigma, sigma), 3);
  const Plant::State s = Plant::State::Zero();
  constexpr int N = 100000;
  double prev = enc.measure(s)(1), sum_sq = 0.0;
  for (int k = 0; k < N; ++k) {
    const double y = enc.measure(s)(1);
    const double v = (y - prev) / dt;
    sum_sq += v * v;
    prev = y;
  }
  EXPECT_NEAR(std::sqrt(sum_sq / N), std::sqrt(2.0) * sigma / dt, 0.02 * std::sqrt(2.0) * sigma / dt);
}

}  // namespace
