#pragma once

#include "dip/sim/rk4.hpp"

#include <Eigen/Dense>

#include <cmath>

namespace dip {

struct ClosedLoopOptions {
  double duration = 10.0;        ///< simulated time [s]
  double dt = 1e-3;              ///< control and integration step [s]
  double balance_tol = 1e-2;     ///< |s| below this at the end counts as balanced
  double fall_angle = 1.5707963267948966;  ///< |theta| beyond this (90 deg) = fallen, stop early
};

template <class State>
struct ClosedLoopResult {
  bool balanced = false;       ///< finished upright with |s| < balance_tol
  bool fell = false;           ///< a link passed fall_angle (run stopped early)
  double peak_force = 0.0;     ///< max |F| applied [N]
  double saturated_time = 0.0; ///< total time the force sat at its limit [s]
  double settle_time = 0.0;    ///< last time |s| was above balance_tol [s]
  State final_state = State::Zero();
};

/// Simulate u = controller.compute(s) on `sys` with RK4 from s0.
///
/// `System`: State, Input, derivative(s, u)          (plant or LinearPlant)
/// `Controller`: compute(s) -> Input, force_limit()  (LqrController, LqiController)
/// The controller is taken by forwarding reference: stateful controllers (LQI)
/// update their internal state, and temporaries are accepted.
template <class System, class Controller>
ClosedLoopResult<typename System::State> simulate_closed_loop(const System& sys,
                                                              Controller&& controller,
                                                              typename System::State s0,
                                                              const ClosedLoopOptions& opt) {
  //   u_k = controller(s_k),   s_{k+1} = RK4(s_k, u_k, dt)
  using State = typename System::State;
  using Input = typename System::Input;

  ClosedLoopResult<State> result;
  State s = s0;
  const auto steps = std::lround(opt.duration / opt.dt);
  for (long k = 0; k < steps; ++k) {
    const double t = static_cast<double>(k) * opt.dt;
    const Input u = controller.compute(s);

    result.peak_force = std::fmax(result.peak_force, std::abs(u(0)));
    if (std::abs(u(0)) >= controller.force_limit()) result.saturated_time += opt.dt;
    if (s.norm() > opt.balance_tol) result.settle_time = t;

    s = rk4_step(sys, s, u, opt.dt);

    if (!s.allFinite() || std::abs(s(1)) > opt.fall_angle || std::abs(s(2)) > opt.fall_angle) {
      result.fell = true;
      break;
    }
  }
  result.final_state = s;
  result.balanced = !result.fell && s.norm() < opt.balance_tol;
  return result;
}

}  // namespace dip
