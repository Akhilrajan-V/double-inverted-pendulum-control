#pragma once

#include "dip/plant/double_inverted_pendulum.hpp"

#include <Eigen/Dense>

#include <limits>

namespace dip {

/// LQR with integral action on the cart position, with anti-windup.
///
///   e = x - x_ref,   F = sat(-Ks (s - s_ref) - ki z),   z_{k+1} = z_k + e dt
///
/// s_ref = [x_ref, 0, 0, 0, 0, 0]: the upright equilibrium can sit at any x.
/// Stateful: compute() updates z, so call it exactly once per control tick of
/// length dt.
class LqiController {
 public:
  using State = DoubleInvertedPendulum::State;
  using Input = DoubleInvertedPendulum::Input;
  using Gain = Eigen::Matrix<double, 1, DoubleInvertedPendulum::kNx>;

  /// @param Ks           1 x 6 state gain from design_lqi
  /// @param ki           integral gain (Ki from design_lqi)
  /// @param dt           control period [s]; must match the simulation step
  /// @param force_limit  actuator saturation |F| <= force_limit [N]
  /// @throws std::invalid_argument if Ks is not 1 x 6, ki is not finite,
  ///         dt <= 0 or force_limit <= 0.
  LqiController(const Eigen::MatrixXd& Ks, double ki, double dt,
                double force_limit = std::numeric_limits<double>::infinity());

  /// Control law for one tick; advances the integrator.
  Input compute(const State& s);

  void set_reference(double x_ref) { x_ref_ = x_ref; }
  double reference() const { return x_ref_; }
  double integral() const { return z_; }
  void reset() { z_ = 0.0; }

  const Gain& gain() const { return Ks_; }
  double integral_gain() const { return ki_; }
  double force_limit() const { return force_limit_; }

 private:
  Gain Ks_;
  double ki_;
  double dt_;
  double force_limit_;
  double x_ref_ = 0.0;
  double z_ = 0.0;
};

}  // namespace dip
