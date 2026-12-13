#pragma once

#include "dip/plant/double_inverted_pendulum.hpp"

#include <Eigen/Dense>

#include <cstdint>
#include <random>

namespace dip {

/// Encoder measurement model: positions only, with white Gaussian noise.
///
///   y = C s + v,   C = [I_3  0_3],   v ~ N(0, R),   R = diag(sigma^2)
///
/// Measures [x, th1, th2]; no velocity sensors. The noise generator is seeded,
/// so a run is repeatable on the same standard library (std::normal_distribution
/// is implementation-defined, so sequences differ between MSVC and libstdc++).
class NoisyEncoders {
 public:
  static constexpr int kNy = DoubleInvertedPendulum::kNq;
  using State = DoubleInvertedPendulum::State;
  using Output = Eigen::Matrix<double, kNy, 1>;
  using MatC = Eigen::Matrix<double, kNy, DoubleInvertedPendulum::kNx>;
  using MatR = Eigen::Matrix<double, kNy, kNy>;

  /// @param stddev  noise standard deviation per channel [m, rad, rad]; 0 = noiseless
  /// @param seed    random seed
  /// @throws std::invalid_argument if any stddev is negative or not finite.
  explicit NoisyEncoders(const Output& stddev, std::uint64_t seed = 0);

  /// Output matrix C = [I_3  0_3].
  static MatC output_matrix();

  /// Noise-free measurement C s.
  static Output ideal(const State& s) { return DoubleInvertedPendulum::positions(s); }

  /// One noisy sample y = C s + v. Advances the generator.
  Output measure(const State& s);

  /// Noise covariance R = diag(sigma^2), used later to design the Kalman filter.
  MatR covariance() const;

  const Output& stddev() const { return stddev_; }

 private:
  Output stddev_;
  std::mt19937_64 rng_;
  std::normal_distribution<double> unit_normal_{0.0, 1.0};
};

}  // namespace dip
