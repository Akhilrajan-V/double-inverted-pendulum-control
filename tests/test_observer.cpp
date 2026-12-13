#include "dip/control/lqr.hpp"
#include "dip/control/lqr_controller.hpp"
#include "dip/estimation/noisy_encoders.hpp"
#include "dip/estimation/observer.hpp"
#include "dip/math/discretize.hpp"
#include "dip/plant/double_inverted_pendulum.hpp"
#include "dip/sim/rk4.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>

namespace {

using Plant = dip::DoubleInvertedPendulum;
using Eigen::MatrixXd;
constexpr double kDt = 1e-3;
constexpr double kDeg = 3.14159265358979323846 / 180.0;
constexpr double kAlpha = 20.0;  // Luenberger: all error poles left of -20 rad/s

const Plant::Linearization& lin() {
  static const Plant::Linearization l = Plant().linearize_upright();
  return l;
}

const dip::DiscreteModel& dmodel() {
  static const dip::DiscreteModel d = dip::discretize_zoh(lin().A, lin().B, kDt);
  return d;
}

MatrixXd C() { return dip::NoisyEncoders::output_matrix(); }

double spectral_radius(const MatrixXd& M) {
  return M.eigenvalues().cwiseAbs().maxCoeff();
}

/// Encoder noise used throughout: 0.5 mm on the cart, 1 mrad on each angle.
dip::NoisyEncoders::Output encoder_sigma() { return {5e-4, 1e-3, 1e-3}; }

/// Random force on the cart, held for one sample: the disturbance the plant really
/// sees in the comparison runs, and what the Kalman filter is told to expect.
constexpr double kSigmaW = 2.0;  // [N]

/// Kalman process noise Qd = sigma_w^2 Bd Bd^T plus a small floor for linearization error.
MatrixXd process_noise() {
  const double sigma_w = kSigmaW;
  return sigma_w * sigma_w * dmodel().Bd * dmodel().Bd.transpose() +
         1e-10 * MatrixXd::Identity(6, 6);
}

MatrixXd lqr_gain() {
  const MatrixXd Q =
      Eigen::VectorXd((Eigen::VectorXd(6) << 10, 100, 100, 1, 1, 1).finished()).asDiagonal();
  return dip::design_lqr(lin().A, lin().B, Q, MatrixXd::Constant(1, 1, 0.1)).K;
}

struct EstimationRun {
  double rms_velocity_error = 0.0;   ///< over t >= t_settle
  double rms_position_error = 0.0;
  double final_error = 0.0;          ///< |s - s_hat| at the end
};

/// Nonlinear plant balanced by LQR on the TRUE state (so only estimation is judged);
/// the observer runs alongside on noisy encoder readings, starting from s_hat = 0.
/// sigma_w > 0 adds a random cart force w_k ~ N(0, sigma_w^2) that the observer
/// cannot see (it only knows the commanded u).
template <class Observer>
EstimationRun run_estimation(Observer& obs, const dip::NoisyEncoders::Output& sigma,
                             double duration = 5.0, double t_settle = 1.0,
                             double sigma_w = 0.0) {
  const Plant plant;
  const dip::LqrController ctrl(lqr_gain(), 40.0);
  dip::NoisyEncoders enc(sigma, 11);
  std::mt19937_64 rng(23);
  std::normal_distribution<double> force_noise(0.0, 1.0);
  Plant::State s = Plant::State::Zero();
  s(1) = 5.0 * kDeg;
  s(2) = -3.0 * kDeg;

  double sum_v = 0.0, sum_q = 0.0;
  long n = 0;
  const long steps = std::lround(duration / kDt);
  for (long k = 0; k < steps; ++k) {
    obs.update(enc.measure(s));
    const Plant::State e = s - obs.estimate();
    if (k * kDt >= t_settle) {
      sum_q += e.head<3>().squaredNorm();
      sum_v += e.tail<3>().squaredNorm();
      ++n;
    }
    const Plant::Input u = ctrl.compute(s);
    obs.predict(u);
    const Plant::Input w(sigma_w * force_noise(rng));
    s = dip::rk4_step(plant, s, Plant::Input(u + w), kDt);
  }
  EstimationRun r;
  r.rms_position_error = std::sqrt(sum_q / n);
  r.rms_velocity_error = std::sqrt(sum_v / n);
  r.final_error = (s - obs.estimate()).norm();
  return r;
}

dip::LinearObserver make_luenberger() {
  return dip::LinearObserver(dmodel().Ad, dmodel().Bd,
                             dip::luenberger_gain(lin().A, C(), kAlpha, kDt));
}

dip::LinearObserver make_steady_kalman() {
  const dip::NoisyEncoders enc(encoder_sigma());
  const dip::KalmanGain kg = dip::steady_state_kalman(dmodel().Ad, C(), process_noise(),
                                                      enc.covariance());
  return dip::LinearObserver(dmodel().Ad, dmodel().Bd, kg.L);
}

// ---------------------------------------------------------------- discretization

TEST(ObserverStep4Discretize, DoubleIntegratorIsExact) {
  // x_dd = u:  Ad = [1 dt; 0 1],  Bd = [dt^2/2; dt].
  const MatrixXd A = (MatrixXd(2, 2) << 0, 1, 0, 0).finished();
  const MatrixXd B = (MatrixXd(2, 1) << 0, 1).finished();
  const double dt = 0.1;
  const dip::DiscreteModel d = dip::discretize_zoh(A, B, dt);
  EXPECT_NEAR((d.Ad - (MatrixXd(2, 2) << 1, dt, 0, 1).finished()).norm(), 0.0, 1e-14);
  EXPECT_NEAR((d.Bd - (MatrixXd(2, 1) << dt * dt / 2, dt).finished()).norm(), 0.0, 1e-14);
}

TEST(ObserverStep4Discretize, PendulumPolesMapToExpLambdaDt) {
  // eig(Ad) = exp(eig(A) dt): compare sorted real parts (all poles are real here).
  Eigen::VectorXd cont = lin().A.eigenvalues().real();
  Eigen::VectorXd disc = dmodel().Ad.eigenvalues().real();
  for (Eigen::Index i = 0; i < 6; ++i) cont(i) = std::exp(cont(i) * kDt);
  std::sort(cont.data(), cont.data() + 6);
  std::sort(disc.data(), disc.data() + 6);
  EXPECT_LT((cont - disc).cwiseAbs().maxCoeff(), 1e-9) << cont.transpose() << "\n" << disc.transpose();
}

TEST(ObserverStep4Discretize, RejectsBadArguments) {
  EXPECT_THROW(dip::discretize_zoh(MatrixXd::Ones(2, 3), MatrixXd::Ones(2, 1), kDt),
               std::invalid_argument);
  EXPECT_THROW(dip::discretize_zoh(MatrixXd::Ones(2, 2), MatrixXd::Ones(2, 1), 0.0),
               std::invalid_argument);
}

// ---------------------------------------------------------------- Luenberger

TEST(ObserverStep4Luenberger, ContinuousErrorPolesLeftOfMinusAlpha) {
  const MatrixXd Lc = dip::luenberger_gain(lin().A, C(), kAlpha, kDt) / kDt;
  const Eigen::VectorXcd poles = (lin().A - Lc * C()).eigenvalues();
  for (Eigen::Index i = 0; i < poles.size(); ++i) {
    EXPECT_LT(poles(i).real(), -kAlpha) << poles(i);
  }
}

TEST(ObserverStep4Luenberger, DiscreteErrorDynamicsContract) {
  // e_k = (I - L C) Ad e_{k-1}: spectral radius < exp(-alpha dt) up to O(dt^2).
  const MatrixXd L = dip::luenberger_gain(lin().A, C(), kAlpha, kDt);
  const MatrixXd E = (MatrixXd::Identity(6, 6) - L * C()) * dmodel().Ad;
  EXPECT_LT(spectral_radius(E), std::exp(-0.95 * kAlpha * kDt));
}

TEST(ObserverStep4Luenberger, ConvergesFromWrongInitialEstimate) {
  // Noiseless encoders: the estimate (starting at 0) locks onto the true state.
  dip::LinearObserver obs = make_luenberger();
  const EstimationRun r = run_estimation(obs, dip::NoisyEncoders::Output::Zero(), 3.0);
  EXPECT_LT(r.final_error, 1e-4);
}

TEST(ObserverStep4Luenberger, RejectsBadArguments) {
  EXPECT_THROW(dip::luenberger_gain(lin().A, C(), -1.0, kDt), std::invalid_argument);
  EXPECT_THROW(dip::LinearObserver(dmodel().Ad, dmodel().Bd, MatrixXd::Ones(6, 2)),
               std::invalid_argument);
}

// ---------------------------------------------------------------- Kalman

TEST(ObserverStep5Kalman, SteadyStateGainIsStableAndCovarianceValid) {
  const dip::NoisyEncoders enc(encoder_sigma());
  const dip::KalmanGain kg =
      dip::steady_state_kalman(dmodel().Ad, C(), process_noise(), enc.covariance());
  EXPECT_GT(kg.iterations, 1);
  // Covariances symmetric positive definite; the update shrinks uncertainty.
  EXPECT_LT((kg.P_post - kg.P_post.transpose()).norm(), 1e-12 * kg.P_post.norm());
  EXPECT_GT(kg.P_post.llt().info() == Eigen::Success, 0);
  EXPECT_LT(kg.P_post.trace(), kg.P_prior.trace());
  // Fixed point of the recursion.
  const MatrixXd P_next = dmodel().Ad * kg.P_post * dmodel().Ad.transpose() + process_noise();
  EXPECT_LT((P_next - kg.P_prior).norm(), 1e-9 * kg.P_prior.norm());
  // Error dynamics stable.
  EXPECT_LT(spectral_radius((MatrixXd::Identity(6, 6) - kg.L * C()) * dmodel().Ad), 1.0);
}

TEST(ObserverStep5Kalman, ScalarClosedForm) {
  // Random walk x_{k+1} = x_k + w, y = x + v, q = r = 1:
  // P- = (1 + sqrt(5)) / 2 (golden ratio), L = P- / (P- + 1).
  const MatrixXd one = MatrixXd::Ones(1, 1);
  const dip::KalmanGain kg = dip::steady_state_kalman(one, one, one, one);
  const double phi = (1.0 + std::sqrt(5.0)) / 2.0;
  EXPECT_NEAR(kg.P_prior(0, 0), phi, 1e-10);
  EXPECT_NEAR(kg.L(0, 0), phi / (phi + 1.0), 1e-10);
}

TEST(ObserverStep5Kalman, TimeVaryingGainConvergesToSteadyState) {
  const dip::NoisyEncoders enc(encoder_sigma());
  const dip::KalmanGain kg =
      dip::steady_state_kalman(dmodel().Ad, C(), process_noise(), enc.covariance());
  dip::KalmanFilter kf(dmodel().Ad, dmodel().Bd, process_noise(), enc.covariance(),
                       Plant::State::Zero(), 1e-2 * MatrixXd::Identity(6, 6));
  for (int k = 0; k < 20000; ++k) {
    kf.predict(Plant::Input::Zero());
    kf.update(dip::NoisyEncoders::Output::Zero());
  }
  EXPECT_LT((MatrixXd(kf.gain()) - kg.L).norm(), 1e-6 * kg.L.norm());
  EXPECT_LT((MatrixXd(kf.covariance()) - kg.P_post).norm(), 1e-6 * kg.P_post.norm());
}

TEST(ObserverStep5Kalman, ConvergesFromWrongInitialEstimate) {
  dip::KalmanFilter kf(dmodel().Ad, dmodel().Bd, process_noise(),
                       dip::NoisyEncoders(encoder_sigma()).covariance(), Plant::State::Zero(),
                       1e-2 * MatrixXd::Identity(6, 6));
  const EstimationRun r = run_estimation(kf, dip::NoisyEncoders::Output::Zero(), 3.0);
  EXPECT_LT(r.final_error, 1e-3);
}

// ---------------------------------------------------------------- comparison

TEST(ObserverStep5Comparison, KalmanBeatsLuenbergerUnderSameNoise) {
  // Same encoder noise and the same random cart force (the one the Kalman filter
  // was designed for) for both observers.
  dip::LinearObserver luen = make_luenberger();
  dip::LinearObserver kal = make_steady_kalman();
  const EstimationRun rl = run_estimation(luen, encoder_sigma(), 5.0, 1.0, kSigmaW);
  const EstimationRun rk = run_estimation(kal, encoder_sigma(), 5.0, 1.0, kSigmaW);
  RecordProperty("luenberger_rms_velocity", std::to_string(rl.rms_velocity_error));
  RecordProperty("kalman_rms_velocity", std::to_string(rk.rms_velocity_error));
  std::printf("  RMS velocity error: Luenberger %.4f, Kalman %.4f (finite difference ~1.41)\n",
              rl.rms_velocity_error, rk.rms_velocity_error);
  std::printf("  RMS position error: Luenberger %.2e, Kalman %.2e\n", rl.rms_position_error,
              rk.rms_position_error);

  EXPECT_LT(rk.rms_velocity_error, rl.rms_velocity_error);
  EXPECT_LT(rk.rms_position_error, rl.rms_position_error);
  // Both observers are far better than differentiating the encoders (sqrt(2) sigma / dt).
  EXPECT_LT(rl.rms_velocity_error, 0.5 * std::sqrt(2.0) * 1e-3 / kDt);
}

}  // namespace
