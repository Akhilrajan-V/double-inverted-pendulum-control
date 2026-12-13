#include "dip/control/controller_suite.hpp"

#include "dip/control/lqi.hpp"
#include "dip/control/lqi_controller.hpp"
#include "dip/control/lqr.hpp"
#include "dip/control/lqr_controller.hpp"
#include "dip/estimation/observer.hpp"
#include "dip/math/discretize.hpp"

#include <stdexcept>
#include <utility>

namespace dip {

const char* to_string(ControllerKind kind) {
  switch (kind) {
    case ControllerKind::Lqr: return "LQR (full state)";
    case ControllerKind::Lqi: return "LQI (full state)";
    case ControllerKind::LqrLuenberger: return "LQR + Luenberger";
    case ControllerKind::Lqg: return "LQG (LQR + Kalman)";
    case ControllerKind::LqgIntegral: return "LQG + integral";
  }
  return "unknown";
}

namespace {

using State = Controller::State;
using Input = Controller::Input;

void apply_reference(LqrController&, double) {}
void apply_reference(LqiController& law, double x_ref) { law.set_reference(x_ref); }

/// u = law(s): ideal sensors.
template <class Law>
class FullStateController final : public Controller {
 public:
  FullStateController(Law law, ControllerKind kind) : initial_(law), law_(law), kind_(kind) {}

  Input compute(const State& s) override {
    last_ = s;
    return law_.compute(s);
  }
  void reset() override {
    const double x_ref = x_ref_;
    law_ = initial_;
    apply_reference(law_, x_ref);
    last_ = State::Zero();
  }
  void set_reference(double x_ref) override {
    x_ref_ = x_ref;
    apply_reference(law_, x_ref);
  }
  const State& estimate() const override { return last_; }
  bool uses_observer() const override { return false; }
  double force_limit() const override { return law_.force_limit(); }
  ControllerKind kind() const override { return kind_; }

 private:
  Law initial_;
  Law law_;
  ControllerKind kind_;
  double x_ref_ = 0.0;
  State last_ = State::Zero();
};

/// y = C s + v,  update(y),  u = law(s_hat),  predict(u): output feedback.
/// The first tick after a reset seeds the estimate with the measured positions
/// (velocities 0): the encoders already tell us where the links are.
template <class Law, class Observer>
class OutputFeedbackController final : public Controller {
 public:
  OutputFeedbackController(Law law, Observer obs, NoisyEncoders sensor, ControllerKind kind)
      : law0_(law), law_(law), obs0_(obs), obs_(obs), sensor0_(sensor), sensor_(sensor),
        kind_(kind) {}

  Input compute(const State& s) override {
    const NoisyEncoders::Output y = sensor_.measure(s);
    if (!initialized_) {
      State s0 = State::Zero();
      s0.head<3>() = y;
      obs_.reset(s0);
      initialized_ = true;
    }
    obs_.update(y);
    const Input u = law_.compute(obs_.estimate());
    obs_.predict(u);
    return u;
  }
  void reset() override {
    law_ = law0_;
    apply_reference(law_, x_ref_);
    obs_ = obs0_;
    sensor_ = sensor0_;
    initialized_ = false;
  }
  void set_reference(double x_ref) override {
    x_ref_ = x_ref;
    apply_reference(law_, x_ref);
  }
  const State& estimate() const override { return obs_.estimate(); }
  bool uses_observer() const override { return true; }
  double force_limit() const override { return law_.force_limit(); }
  ControllerKind kind() const override { return kind_; }

 private:
  Law law0_, law_;
  Observer obs0_, obs_;
  NoisyEncoders sensor0_, sensor_;
  ControllerKind kind_;
  double x_ref_ = 0.0;
  bool initialized_ = false;
};

template <class Law, class Observer>
std::unique_ptr<Controller> output_feedback(Law law, Observer obs, const SuiteConfig& cfg,
                                            ControllerKind kind) {
  return std::make_unique<OutputFeedbackController<Law, Observer>>(
      std::move(law), std::move(obs), NoisyEncoders(cfg.encoder_sigma, cfg.sensor_seed), kind);
}

}  // namespace

std::unique_ptr<Controller> make_controller(ControllerKind kind, const SuiteConfig& cfg) {
  const DoubleInvertedPendulum model(cfg.design_params);
  const auto lin = model.linearize_upright();
  const Eigen::MatrixXd R = Eigen::MatrixXd::Constant(1, 1, cfg.r);
  const Eigen::MatrixXd Q = cfg.q_diag.asDiagonal();

  auto lqr = [&] { return LqrController(design_lqr(lin.A, lin.B, Q, R).K, cfg.force_limit); };
  auto lqi = [&] {
    Eigen::MatrixXd Cr = Eigen::MatrixXd::Zero(1, 6);
    Cr(0, 0) = 1.0;
    Eigen::VectorXd q7(7);
    q7 << cfg.q_diag, cfg.q_integral;
    const LqiDesign d = design_lqi(lin.A, lin.B, Cr, q7.asDiagonal(), R);
    return LqiController(d.Ks, d.Ki(0, 0), cfg.dt, cfg.force_limit);
  };

  const DiscreteModel dm = discretize_zoh(lin.A, lin.B, cfg.dt);
  const Eigen::MatrixXd C = NoisyEncoders::output_matrix();
  auto kalman = [&] {
    //   Qd = sigma_w^2 Bd Bd^T (+ small floor),   R = diag(sigma_enc^2)
    const Eigen::MatrixXd Qd = cfg.kalman_force_std * cfg.kalman_force_std * dm.Bd *
                                   dm.Bd.transpose() +
                               1e-10 * Eigen::MatrixXd::Identity(6, 6);
    const Eigen::MatrixXd Rv = NoisyEncoders(cfg.encoder_sigma).covariance();
    return KalmanFilter(dm.Ad, dm.Bd, Qd, Rv, State::Zero(), 1e-2 * Eigen::MatrixXd::Identity(6, 6));
  };

  switch (kind) {
    case ControllerKind::Lqr:
      return std::make_unique<FullStateController<LqrController>>(lqr(), kind);
    case ControllerKind::Lqi:
      return std::make_unique<FullStateController<LqiController>>(lqi(), kind);
    case ControllerKind::LqrLuenberger:
      return output_feedback(
          lqr(), LinearObserver(dm.Ad, dm.Bd, luenberger_gain(lin.A, C, cfg.luenberger_alpha, cfg.dt)),
          cfg, kind);
    case ControllerKind::Lqg:
      return output_feedback(lqr(), kalman(), cfg, kind);
    case ControllerKind::LqgIntegral:
      return output_feedback(lqi(), kalman(), cfg, kind);
  }
  throw std::invalid_argument("make_controller: unknown kind");
}

}  // namespace dip
