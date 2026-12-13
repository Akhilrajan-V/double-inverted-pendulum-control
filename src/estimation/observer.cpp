#include "dip/estimation/observer.hpp"

#include "dip/control/lqr.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace dip {

namespace {

void require_shape(const Eigen::MatrixXd& M, Eigen::Index r, Eigen::Index c, const char* what) {
  if (M.rows() != r || M.cols() != c) {
    throw std::invalid_argument(std::string(what) + " must be " + std::to_string(r) + " x " +
                                std::to_string(c));
  }
}

}  // namespace

// ----------------------------------------------------------------- LinearObserver

LinearObserver::LinearObserver(const Eigen::MatrixXd& Ad, const Eigen::MatrixXd& Bd,
                               const Eigen::MatrixXd& L, const State& s0)
    : C_(NoisyEncoders::output_matrix()), s_hat_(s0) {
  require_shape(Ad, 6, 6, "LinearObserver: Ad");
  require_shape(Bd, 6, 1, "LinearObserver: Bd");
  require_shape(L, 6, 3, "LinearObserver: L");
  Ad_ = Ad;
  Bd_ = Bd;
  L_ = L;
}

void LinearObserver::predict(const Input& u) {
  //   s_hat <- Ad s_hat + Bd u
  s_hat_ = Ad_ * s_hat_ + Bd_ * u;
}

void LinearObserver::update(const Output& y) {
  //   s_hat <- s_hat + L (y - C s_hat)
  s_hat_ += L_ * (y - C_ * s_hat_);
}

Eigen::MatrixXd luenberger_gain(const Eigen::MatrixXd& A, const Eigen::MatrixXd& C,
                                double alpha, double dt) {
  //   Lc^T = lqr(A^T + alpha I, C^T, I, I)   =>   Re eig(A - Lc C) < -alpha,   Ld = Lc dt
  if (!(alpha >= 0.0)) throw std::invalid_argument("luenberger_gain: alpha must be >= 0");
  if (!(dt > 0.0)) throw std::invalid_argument("luenberger_gain: dt must be positive");
  const Eigen::Index n = A.rows();
  const Eigen::Index p = C.rows();
  const Eigen::MatrixXd As = A.transpose() + alpha * Eigen::MatrixXd::Identity(n, n);
  const LqrDesign dual = design_lqr(As, C.transpose(), Eigen::MatrixXd::Identity(n, n),
                                    Eigen::MatrixXd::Identity(p, p));
  return dual.K.transpose() * dt;
}

// ----------------------------------------------------------------- Kalman

KalmanGain steady_state_kalman(const Eigen::MatrixXd& Ad, const Eigen::MatrixXd& C,
                               const Eigen::MatrixXd& Qd, const Eigen::MatrixXd& R,
                               int max_iterations, double tolerance) {
  //   P- = Ad P Ad^T + Qd,   L = P- C^T (C P- C^T + R)^-1,   P = (I - L C) P-
  const Eigen::Index n = Ad.rows();
  const Eigen::Index p = C.rows();
  require_shape(Ad, n, n, "steady_state_kalman: Ad");
  require_shape(C, p, n, "steady_state_kalman: C");
  require_shape(Qd, n, n, "steady_state_kalman: Qd");
  require_shape(R, p, p, "steady_state_kalman: R");

  const Eigen::MatrixXd I = Eigen::MatrixXd::Identity(n, n);
  Eigen::MatrixXd P = Qd;
  for (int k = 1; k <= max_iterations; ++k) {
    const Eigen::MatrixXd P_prior = Ad * P * Ad.transpose() + Qd;
    const Eigen::MatrixXd S = C * P_prior * C.transpose() + R;
    const Eigen::MatrixXd L = S.llt().solve(C * P_prior).transpose();
    Eigen::MatrixXd P_post = (I - L * C) * P_prior;
    P_post = 0.5 * (P_post + P_post.transpose());

    const double change = (P_post - P).norm() / std::fmax(P_post.norm(), 1e-300);
    P = P_post;
    if (!P.allFinite()) break;
    if (change < tolerance) {
      KalmanGain kg;
      kg.L = L;
      kg.P_prior = P_prior;
      kg.P_post = P_post;
      kg.iterations = k;
      return kg;
    }
  }
  throw std::runtime_error("steady_state_kalman: Riccati recursion did not converge");
}

KalmanFilter::KalmanFilter(const Eigen::MatrixXd& Ad, const Eigen::MatrixXd& Bd,
                           const Eigen::MatrixXd& Qd, const Eigen::MatrixXd& R, const State& s0,
                           const Eigen::MatrixXd& P0)
    : C_(NoisyEncoders::output_matrix()), s_hat_(s0) {
  require_shape(Ad, 6, 6, "KalmanFilter: Ad");
  require_shape(Bd, 6, 1, "KalmanFilter: Bd");
  require_shape(Qd, 6, 6, "KalmanFilter: Qd");
  require_shape(R, 3, 3, "KalmanFilter: R");
  require_shape(P0, 6, 6, "KalmanFilter: P0");
  Ad_ = Ad;
  Bd_ = Bd;
  Qd_ = Qd;
  R_ = R;
  P_ = P0;
}

void KalmanFilter::predict(const Input& u) {
  //   s- = Ad s + Bd u,   P- = Ad P Ad^T + Qd
  s_hat_ = Ad_ * s_hat_ + Bd_ * u;
  P_ = Ad_ * P_ * Ad_.transpose() + Qd_;
}

void KalmanFilter::update(const Output& y) {
  //   L = P- C^T (C P- C^T + R)^-1,   s = s- + L (y - C s-)
  //   P = (I - L C) P- (I - L C)^T + L R L^T      (Joseph form: stays symmetric PSD)
  const MatR S = C_ * P_ * C_.transpose() + R_;
  L_ = S.llt().solve(C_ * P_).transpose();
  s_hat_ += L_ * (y - C_ * s_hat_);
  const MatA IKC = MatA::Identity() - L_ * C_;
  P_ = IKC * P_ * IKC.transpose() + L_ * R_ * L_.transpose();
}

}  // namespace dip
