#include "dip/plant/double_inverted_pendulum.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace dip {

namespace {

void require_positive(double value, const char* name) {
  if (!(value > 0.0)) {  // also rejects NaN
    throw std::invalid_argument(std::string("DipParams: ") + name + " must be > 0");
  }
}

}  // namespace

DoubleInvertedPendulum::DoubleInvertedPendulum(const DipParams& params) : params_(params) {
  require_positive(params.cart_mass, "cart_mass");
  require_positive(params.m1, "m1");
  require_positive(params.l1, "l1");
  require_positive(params.m2, "m2");
  require_positive(params.l2, "l2");
  require_positive(params.g, "g");
  if (!(params.cart_damping >= 0.0)) {
    throw std::invalid_argument("DipParams: cart_damping must be >= 0");
  }

  const double a1 = 0.5 * params.l1;  // centre of mass of link 1
  const double a2 = 0.5 * params.l2;  // centre of mass of link 2
  d_.d1 = params.cart_mass + params.m1 + params.m2;
  d_.d2 = params.m1 * a1 + params.m2 * params.l1;
  d_.d3 = params.m2 * a2;
  d_.d4 = params.m1 * params.l1 * params.l1 / 3.0 + params.m2 * params.l1 * params.l1;
  d_.d5 = params.m2 * params.l1 * a2;
  d_.d6 = params.m2 * params.l2 * params.l2 / 3.0;
}

DoubleInvertedPendulum::MatQ DoubleInvertedPendulum::mass_matrix(const Config& q) const {
  const double c1 = std::cos(q(1));
  const double c2 = std::cos(q(2));
  const double c12 = std::cos(q(1) - q(2));

  MatQ M;
  M << d_.d1,      d_.d2 * c1,  d_.d3 * c2,
       d_.d2 * c1, d_.d4,       d_.d5 * c12,
       d_.d3 * c2, d_.d5 * c12, d_.d6;
  return M;
}

DoubleInvertedPendulum::MatQ DoubleInvertedPendulum::coriolis_matrix(const Config& q,
                                                                     const Config& qd) const {
  const double s1 = std::sin(q(1));
  const double s2 = std::sin(q(2));
  const double s12 = std::sin(q(1) - q(2));

  // Christoffel-symbol form: makes (Mdot - 2C) skew-symmetric.
  MatQ C;
  C << 0.0, -d_.d2 * s1 * qd(1),  -d_.d3 * s2 * qd(2),
       0.0,  0.0,                   d_.d5 * s12 * qd(2),
       0.0, -d_.d5 * s12 * qd(1),  0.0;
  return C;
}

DoubleInvertedPendulum::Config DoubleInvertedPendulum::gravity_vector(const Config& q) const {
  const double g = params_.g;
  return Config(0.0, -d_.d2 * g * std::sin(q(1)), -d_.d3 * g * std::sin(q(2)));
}

DoubleInvertedPendulum::Config DoubleInvertedPendulum::generalized_force(const Config& qd,
                                                                         const Input& u) const {
  return Config(u(0) - params_.cart_damping * qd(0), 0.0, 0.0);
}

DoubleInvertedPendulum::Config DoubleInvertedPendulum::forward_dynamics(const Config& q,
                                                                        const Config& qd,
                                                                        const Input& u) const {
  const Config rhs = generalized_force(qd, u) - coriolis_matrix(q, qd) * qd - gravity_vector(q);
  // M is symmetric positive definite: Cholesky (LLT) is the cheapest stable solve.
  return mass_matrix(q).llt().solve(rhs);
}

DoubleInvertedPendulum::State DoubleInvertedPendulum::derivative(const State& s,
                                                                 const Input& u) const {
  const Config q = positions(s);
  const Config qd = velocities(s);
  State sd;
  sd << qd, forward_dynamics(q, qd, u);
  return sd;
}

double DoubleInvertedPendulum::kinetic_energy(const State& s) const {
  const Config q = positions(s);
  const Config qd = velocities(s);
  return 0.5 * qd.dot(mass_matrix(q) * qd);
}

double DoubleInvertedPendulum::potential_energy(const State& s) const {
  // V = d2 g cos(th1) + d3 g cos(th2); zero reference at the pivot height.
  return params_.g * (d_.d2 * std::cos(s(1)) + d_.d3 * std::cos(s(2)));
}

double DoubleInvertedPendulum::total_energy(const State& s) const {
  return kinetic_energy(s) + potential_energy(s);
}

DoubleInvertedPendulum::Linearization DoubleInvertedPendulum::linearize_upright() const {
  // At q = 0, qd = 0: C qd has no first-order term, M -> M0, G -> Gq q.
  const MatQ M0 = mass_matrix(Config::Zero());
  const Eigen::LLT<MatQ> M0_llt(M0);

  MatQ Gq = MatQ::Zero();
  Gq(1, 1) = -d_.d2 * params_.g;
  Gq(2, 2) = -d_.d3 * params_.g;

  MatQ Dq = MatQ::Zero();  // velocity-dependent generalized forces: -b xd
  Dq(0, 0) = -params_.cart_damping;

  Linearization lin;
  lin.A.setZero();
  lin.A.topRightCorner<kNq, kNq>().setIdentity();
  lin.A.bottomLeftCorner<kNq, kNq>() = M0_llt.solve(-Gq);
  lin.A.bottomRightCorner<kNq, kNq>() = M0_llt.solve(Dq);

  lin.B.setZero();
  lin.B.bottomRows<kNq>() = M0_llt.solve(Config::UnitX());
  return lin;
}

}  // namespace dip
