#pragma once

#include <Eigen/Dense>

namespace dip {

/// Physical parameters. Links are uniform rods; angles are absolute from vertical.
struct DipParams {
  double cart_mass = 1.5;     ///< M0 [kg]
  double m1 = 0.5;            ///< link 1 mass [kg]
  double l1 = 0.5;            ///< link 1 length [m]
  double m2 = 0.5;            ///< link 2 mass [kg]
  double l2 = 0.75;           ///< link 2 length [m]
  double g = 9.81;            ///< gravity [m/s^2]
  double cart_damping = 0.0;  ///< viscous cart friction b [N s/m]
};

/// Cart with two chained uniform rods, balanced about the upright equilibrium.
///
/// Configuration q = [x, th1, th2], state s = [q; qd], input u = [F].
/// Dynamics: M(q) qdd + C(q, qd) qd + G(q) = B F - b xd e1.
/// Derivation: docs/equations_of_motion.md.
///
/// All types are fixed-size, so no method allocates on the heap. That makes the
/// model safe to call from a real-time control loop.
class DoubleInvertedPendulum {
 public:
  static constexpr int kNq = 3;  ///< generalized coordinates
  static constexpr int kNx = 6;  ///< state dimension
  static constexpr int kNu = 1;  ///< input dimension

  using Config = Eigen::Matrix<double, kNq, 1>;
  using State = Eigen::Matrix<double, kNx, 1>;
  using Input = Eigen::Matrix<double, kNu, 1>;
  using MatQ = Eigen::Matrix<double, kNq, kNq>;
  using MatA = Eigen::Matrix<double, kNx, kNx>;
  using MatB = Eigen::Matrix<double, kNx, kNu>;

  struct Linearization {
    MatA A;
    MatB B;
  };

  /// @throws std::invalid_argument if any mass, length or g is not positive,
  ///         or if the damping is negative.
  explicit DoubleInvertedPendulum(const DipParams& params = DipParams{});

  const DipParams& params() const { return params_; }

  // --- Manipulator-form terms -------------------------------------------
  MatQ mass_matrix(const Config& q) const;
  MatQ coriolis_matrix(const Config& q, const Config& qd) const;
  Config gravity_vector(const Config& q) const;
  /// Generalized forces from the input and friction: B F - b xd e1.
  Config generalized_force(const Config& qd, const Input& u) const;

  // --- Dynamics ----------------------------------------------------------
  /// Solve M(q) qdd = tau - C qd - G for qdd.
  Config forward_dynamics(const Config& q, const Config& qd, const Input& u) const;
  /// Continuous-time state derivative sd = f(s, u).
  State derivative(const State& s, const Input& u) const;

  // --- Energy ------------------------------------------------------------
  double kinetic_energy(const State& s) const;
  double potential_energy(const State& s) const;
  double total_energy(const State& s) const;

  // --- Linear model ------------------------------------------------------
  /// Analytic Jacobians of f at s = 0, u = 0 (both links upright).
  Linearization linearize_upright() const;

  // --- State accessors ---------------------------------------------------
  static Config positions(const State& s) { return s.head<kNq>(); }
  static Config velocities(const State& s) { return s.tail<kNq>(); }

 private:
  /// Lumped inertial constants d1..d6 (see docs/equations_of_motion.md, section 3).
  struct Constants {
    double d1, d2, d3, d4, d5, d6;
  };

  DipParams params_;
  Constants d_;
};

}  // namespace dip
