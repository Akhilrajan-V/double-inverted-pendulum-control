#pragma once

#include "dip/estimation/noisy_encoders.hpp"
#include "dip/plant/double_inverted_pendulum.hpp"

#include <Eigen/Dense>

#include <array>
#include <cstdint>
#include <memory>

namespace dip {

/// The controller/estimator combinations compared in this project.
enum class ControllerKind {
  Lqr,            ///< LQR on the true state (ideal sensors)
  Lqi,            ///< LQR + cart-position integrator on the true state
  LqrLuenberger,  ///< LQR on a Luenberger estimate from noisy encoders
  Lqg,            ///< LQR on a Kalman estimate from noisy encoders
  LqgIntegral,    ///< LQI on a Kalman estimate from noisy encoders
};

inline constexpr std::array<ControllerKind, 5> kAllControllers = {
    ControllerKind::Lqr, ControllerKind::Lqi, ControllerKind::LqrLuenberger, ControllerKind::Lqg,
    ControllerKind::LqgIntegral};

const char* to_string(ControllerKind kind);

/// Design settings shared by every controller in the suite.
struct SuiteConfig {
  DipParams design_params{};  ///< model the gains are designed on (the plant may differ)
  double dt = 1e-3;           ///< control period [s]
  double force_limit = 40.0;  ///< actuator saturation [N]

  Eigen::Matrix<double, 6, 1> q_diag =
      (Eigen::Matrix<double, 6, 1>() << 10, 100, 100, 1, 1, 1).finished();
  double q_integral = 50.0;   ///< LQI weight on the cart-position integrator
  double r = 0.1;             ///< input weight

  NoisyEncoders::Output encoder_sigma = NoisyEncoders::Output(5e-4, 1e-3, 1e-3);
  std::uint64_t sensor_seed = 11;
  double luenberger_alpha = 20.0;  ///< Luenberger error poles left of -alpha [rad/s]
  double kalman_force_std = 2.0;   ///< Kalman process-noise model: random cart force [N]
};

/// Runtime-polymorphic controller, so apps can switch controllers while running.
/// One virtual call per 1 ms tick is negligible next to the RK4 step.
class Controller {
 public:
  using State = DoubleInvertedPendulum::State;
  using Input = DoubleInvertedPendulum::Input;

  virtual ~Controller() = default;

  /// One control tick. Output-feedback controllers only read s through their
  /// noisy encoders; full-state controllers use s directly.
  virtual Input compute(const State& s) = 0;
  /// Restore the initial internal state (integrator, estimate, sensor seed).
  virtual void reset() = 0;
  /// Cart-position target (used by the integral controllers; others regulate to 0).
  virtual void set_reference(double x_ref) = 0;
  /// State the control law acted on last tick (the estimate, for observers).
  virtual const State& estimate() const = 0;
  virtual bool uses_observer() const = 0;
  virtual double force_limit() const = 0;
  virtual ControllerKind kind() const = 0;
};

/// Build one controller of the suite (designs its gains on cfg.design_params).
std::unique_ptr<Controller> make_controller(ControllerKind kind, const SuiteConfig& cfg = {});

}  // namespace dip
