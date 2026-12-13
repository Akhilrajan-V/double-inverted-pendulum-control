#pragma once

#include "dip/estimation/noisy_encoders.hpp"
#include "dip/plant/double_inverted_pendulum.hpp"

#include <Eigen/Dense>

namespace dip {

/// Discrete-time state observer for the linearized pendulum, predict/update form.
///
///   predict:  s_hat <- Ad s_hat + Bd u
///   update:   s_hat <- s_hat + L (y - C s_hat)
///
/// Estimation error e = s - s_hat evolves as e_k = (I - L C) Ad e_{k-1} (+ noise),
/// so the observer converges iff the spectral radius of (I - L C) Ad is < 1.
/// Used for both the Luenberger observer (L from luenberger_gain) and the
/// steady-state Kalman filter (L from steady_state_kalman).
class LinearObserver {
 public:
  using State = DoubleInvertedPendulum::State;
  using Input = DoubleInvertedPendulum::Input;
  using Output = NoisyEncoders::Output;
  using MatA = Eigen::Matrix<double, 6, 6>;
  using MatB = Eigen::Matrix<double, 6, 1>;
  using MatC = NoisyEncoders::MatC;
  using MatL = Eigen::Matrix<double, 6, 3>;

  /// @throws std::invalid_argument on wrong shapes (Ad 6x6, Bd 6x1, L 6x3).
  LinearObserver(const Eigen::MatrixXd& Ad, const Eigen::MatrixXd& Bd, const Eigen::MatrixXd& L,
                 const State& s0 = State::Zero());

  void predict(const Input& u);
  void update(const Output& y);
  void reset(const State& s0) { s_hat_ = s0; }

  const State& estimate() const { return s_hat_; }
  const MatL& gain() const { return L_; }

 private:
  MatA Ad_;
  MatB Bd_;
  MatC C_;
  MatL L_;
  State s_hat_;
};

/// Luenberger gain with a prescribed convergence rate.
///
/// Solves the dual LQR problem on the shifted model (A^T + alpha I, C^T) with unit
/// weights, which puts every eigenvalue of A - Lc C left of -alpha; then Ld = Lc dt
/// for the discrete update (valid while |lambda| dt << 1).
/// @returns 6 x 3 discrete gain.
/// @throws std::invalid_argument if alpha < 0 or dt <= 0.
Eigen::MatrixXd luenberger_gain(const Eigen::MatrixXd& A, const Eigen::MatrixXd& C,
                                double alpha, double dt);

struct KalmanGain {
  Eigen::MatrixXd L;        ///< n x p steady-state gain
  Eigen::MatrixXd P_prior;  ///< steady-state covariance after predict
  Eigen::MatrixXd P_post;   ///< steady-state covariance after update
  int iterations = 0;
};

/// Steady-state discrete Kalman gain by iterating the Riccati recursion to convergence:
///
///   P- = Ad P Ad^T + Qd,   L = P- C^T (C P- C^T + R)^-1,   P = (I - L C) P-
///
/// @param Qd  process-noise covariance (n x n),  R  measurement-noise covariance (p x p)
/// @throws std::invalid_argument on bad shapes, std::runtime_error if not converged.
KalmanGain steady_state_kalman(const Eigen::MatrixXd& Ad, const Eigen::MatrixXd& C,
                               const Eigen::MatrixXd& Qd, const Eigen::MatrixXd& R,
                               int max_iterations = 200000, double tolerance = 1e-12);

/// Time-varying discrete Kalman filter; its gain converges to steady_state_kalman.
///
///   predict:  s- = Ad s + Bd u,          P- = Ad P Ad^T + Qd
///   update:   L = P- C^T (C P- C^T + R)^-1,
///             s = s- + L (y - C s-),     P = (I - L C) P- (I - L C)^T + L R L^T
class KalmanFilter {
 public:
  using State = LinearObserver::State;
  using Input = LinearObserver::Input;
  using Output = LinearObserver::Output;
  using MatA = LinearObserver::MatA;
  using MatB = LinearObserver::MatB;
  using MatC = LinearObserver::MatC;
  using MatL = LinearObserver::MatL;
  using MatR = NoisyEncoders::MatR;

  /// @throws std::invalid_argument on wrong shapes.
  KalmanFilter(const Eigen::MatrixXd& Ad, const Eigen::MatrixXd& Bd, const Eigen::MatrixXd& Qd,
               const Eigen::MatrixXd& R, const State& s0, const Eigen::MatrixXd& P0);

  void predict(const Input& u);
  void update(const Output& y);
  void reset(const State& s0) { s_hat_ = s0; }

  const State& estimate() const { return s_hat_; }
  const MatA& covariance() const { return P_; }
  const MatL& gain() const { return L_; }

 private:
  MatA Ad_;
  MatB Bd_;
  MatA Qd_;
  MatR R_;
  MatC C_;
  State s_hat_;
  MatA P_;
  MatL L_ = MatL::Zero();
};

}  // namespace dip
