#pragma once

#include "dip/sim/rk4.hpp"

#include <Eigen/Dense>

#include <cmath>
#include <cstdint>
#include <random>

namespace dip {

struct ClosedLoopOptions {
  double duration = 10.0;        ///< simulated time [s]
  double dt = 1e-3;              ///< control and integration step [s]
  double balance_tol = 1e-2;     ///< |s - s_ref| below this at the end counts as balanced
  double fall_angle = 1.5707963267948966;  ///< |theta| beyond this (90 deg) = fallen, stop early
  double x_ref = 0.0;            ///< cart-position target used for balance/settle checks

  // Disturbances on the cart, unseen by the controller (it only knows its own command).
  double disturbance_force = 0.0;  ///< constant extra force [N]
  double force_noise_std = 0.0;    ///< white force noise per step, held for one step [N]
  std::uint64_t noise_seed = 0;    ///< seed for the force noise

  double stats_start = 0.0;  ///< RMS statistics are accumulated for t >= stats_start [s]

  /// Judge settling on positions only (|q - q_ref| > settle_tol). With noisy sensors the
  /// velocities never stop jittering, so a full-state settle time would be meaningless.
  bool settle_on_positions = false;
  double settle_tol = 2e-2;
};

template <class State>
struct ClosedLoopResult {
  bool balanced = false;       ///< finished upright with |s - s_ref| < balance_tol
  bool fell = false;           ///< a link passed fall_angle (run stopped early)
  double peak_force = 0.0;     ///< max |F| commanded [N]
  double saturated_time = 0.0; ///< total time the force sat at its limit [s]
  double settle_time = 0.0;    ///< last time |s - s_ref| > balance_tol (or |q - q_ref| > settle_tol) [s]
  double max_x = 0.0;          ///< largest cart position reached [m]
  double min_x = 0.0;          ///< smallest cart position reached [m]
  double rms_theta = 0.0;      ///< sqrt(mean(th1^2 + th2^2)) over t >= stats_start [rad]
  double rms_x_error = 0.0;    ///< sqrt(mean((x - x_ref)^2)) over t >= stats_start [m]
  double rms_force = 0.0;      ///< sqrt(mean(F^2)) over t >= stats_start [N]
  State final_state = State::Zero();
};

/// Simulate u = controller.compute(s) on `sys` with RK4 from s0.
///
/// `System`: State, Input, derivative(s, u)          (plant or LinearPlant)
/// `Controller`: compute(s) -> Input, force_limit()  (LqrController, LqiController, ...)
/// The controller is taken by forwarding reference: stateful controllers (LQI,
/// observers) update their internal state, and temporaries are accepted.
template <class System, class Controller>
ClosedLoopResult<typename System::State> simulate_closed_loop(const System& sys,
                                                              Controller&& controller,
                                                              typename System::State s0,
                                                              const ClosedLoopOptions& opt) {
  //   u_k = controller(s_k),   s_{k+1} = RK4(s_k, u_k + d + w_k, dt)
  using State = typename System::State;
  using Input = typename System::Input;

  std::mt19937_64 rng(opt.noise_seed);
  std::normal_distribution<double> unit_normal(0.0, 1.0);
  State s_ref = State::Zero();
  s_ref(0) = opt.x_ref;

  ClosedLoopResult<State> result;
  result.max_x = result.min_x = s0(0);
  State s = s0;
  double sum_th = 0.0, sum_x = 0.0, sum_f = 0.0;
  long n_stats = 0;
  const auto steps = std::lround(opt.duration / opt.dt);
  for (long k = 0; k < steps; ++k) {
    const double t = static_cast<double>(k) * opt.dt;
    const Input u = controller.compute(s);

    result.peak_force = std::fmax(result.peak_force, std::abs(u(0)));
    if (std::abs(u(0)) >= controller.force_limit()) result.saturated_time += opt.dt;
    const bool unsettled = opt.settle_on_positions
                               ? (s - s_ref).template head<3>().norm() > opt.settle_tol
                               : (s - s_ref).norm() > opt.balance_tol;
    if (unsettled) result.settle_time = t;
    if (t >= opt.stats_start) {
      sum_th += s(1) * s(1) + s(2) * s(2);
      sum_x += (s(0) - opt.x_ref) * (s(0) - opt.x_ref);
      sum_f += u(0) * u(0);
      ++n_stats;
    }

    Input applied = u;
    applied(0) += opt.disturbance_force;
    if (opt.force_noise_std > 0.0) applied(0) += opt.force_noise_std * unit_normal(rng);
    s = rk4_step(sys, s, applied, opt.dt);

    result.max_x = std::fmax(result.max_x, s(0));
    result.min_x = std::fmin(result.min_x, s(0));
    if (!s.allFinite() || std::abs(s(1)) > opt.fall_angle || std::abs(s(2)) > opt.fall_angle) {
      result.fell = true;
      break;
    }
  }
  if (n_stats > 0) {
    result.rms_theta = std::sqrt(sum_th / n_stats);
    result.rms_x_error = std::sqrt(sum_x / n_stats);
    result.rms_force = std::sqrt(sum_f / n_stats);
  }
  result.final_state = s;
  result.balanced = !result.fell && (s - s_ref).norm() < opt.balance_tol;
  return result;
}

}  // namespace dip
