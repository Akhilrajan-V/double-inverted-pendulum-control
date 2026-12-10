#pragma once

namespace dip {

/// One classical Runge-Kutta 4 step with the input held constant over the step
/// (zero-order hold, as a digital controller applies it).
///
/// `System` is any type that provides:
///   - `State`, `Input`: fixed-size Eigen vector types
///   - `State derivative(const State&, const Input&) const`
///
/// The intermediate stages are stored as concrete `State` values on purpose:
/// writing `auto k2 = ...` would capture an Eigen expression template that
/// still references temporaries, which is a classic source of silent bugs.
template <class System>
typename System::State rk4_step(const System& sys, const typename System::State& s,
                                const typename System::Input& u, double dt) {
  using State = typename System::State;
  const State k1 = sys.derivative(s, u);
  const State k2 = sys.derivative(s + 0.5 * dt * k1, u);
  const State k3 = sys.derivative(s + 0.5 * dt * k2, u);
  const State k4 = sys.derivative(s + dt * k3, u);
  return s + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
}

}  // namespace dip
