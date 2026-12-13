#include "dip/estimation/noisy_encoders.hpp"

#include <cmath>
#include <stdexcept>

namespace dip {

NoisyEncoders::NoisyEncoders(const Output& stddev, std::uint64_t seed)
    : stddev_(stddev), rng_(seed) {
  for (int i = 0; i < kNy; ++i) {
    if (!std::isfinite(stddev(i)) || stddev(i) < 0.0) {
      throw std::invalid_argument("NoisyEncoders: stddev must be finite and >= 0");
    }
  }
}

NoisyEncoders::MatC NoisyEncoders::output_matrix() {
  //   C = [I_3  0_3]
  MatC C = MatC::Zero();
  C.leftCols<kNy>().setIdentity();
  return C;
}

NoisyEncoders::Output NoisyEncoders::measure(const State& s) {
  //   y = C s + v,   v_i = sigma_i * N(0, 1)
  Output y = ideal(s);
  for (int i = 0; i < kNy; ++i) y(i) += stddev_(i) * unit_normal_(rng_);
  return y;
}

NoisyEncoders::MatR NoisyEncoders::covariance() const {
  //   R = diag(sigma^2)
  return stddev_.cwiseAbs2().asDiagonal();
}

}  // namespace dip
