#pragma once

#include "dip/plant/double_inverted_pendulum.hpp"

#include <Eigen/Dense>

#include <limits>

namespace dip {

/// Full-state feedback u = sat(-K s) for the double inverted pendulum.
///
/// The gain is stored fixed-size, so compute() never allocates: it is the
/// function that runs every control tick (1 kHz).
class LqrController {
 public:
  using State = DoubleInvertedPendulum::State;
  using Input = DoubleInvertedPendulum::Input;
  using Gain = Eigen::Matrix<double, 1, DoubleInvertedPendulum::kNx>;

  /// @param K            1 x 6 gain from design_lqr
  /// @param force_limit  actuator saturation |F| <= force_limit [N]
  /// @throws std::invalid_argument if K is not 1 x 6 or force_limit <= 0.
  explicit LqrController(const Eigen::MatrixXd& K,
                         double force_limit = std::numeric_limits<double>::infinity());

  /// Control law for one tick.
  Input compute(const State& s) const;

  const Gain& gain() const { return K_; }
  double force_limit() const { return force_limit_; }

 private:
  Gain K_;
  double force_limit_;
};

}  // namespace dip
