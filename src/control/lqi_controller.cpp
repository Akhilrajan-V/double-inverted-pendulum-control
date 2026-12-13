#include "dip/control/lqi_controller.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace dip {

LqiController::LqiController(const Eigen::MatrixXd& Ks, double ki, double dt, double force_limit)
    : ki_(ki), dt_(dt), force_limit_(force_limit) {
  if (Ks.rows() != 1 || Ks.cols() != DoubleInvertedPendulum::kNx) {
    throw std::invalid_argument("LqiController: Ks must be 1 x 6");
  }
  if (!std::isfinite(ki)) throw std::invalid_argument("LqiController: ki must be finite");
  if (!(dt > 0.0)) throw std::invalid_argument("LqiController: dt must be positive");
  if (!(force_limit > 0.0)) throw std::invalid_argument("LqiController: force_limit must be positive");
  Ks_ = Ks;
}

LqiController::Input LqiController::compute(const State& s) {
  //   e = x - x_ref,   F = sat(-Ks (s - s_ref) - ki z),   z_{k+1} = z_k + e dt
  //   anti-windup: hold z while saturated if integrating would push further past the limit
  const double e = s(0) - x_ref_;
  State s_ref = State::Zero();
  s_ref(0) = x_ref_;
  const double F_raw = -(Ks_ * (s - s_ref))(0) - ki_ * z_;
  const double F = std::clamp(F_raw, -force_limit_, force_limit_);

  const double dF_dz_step = -ki_ * e;
  const bool pushing_up = F_raw > force_limit_ && dF_dz_step > 0.0;
  const bool pushing_down = F_raw < -force_limit_ && dF_dz_step < 0.0;
  if (!pushing_up && !pushing_down) z_ += e * dt_;
  return Input(F);
}

}  // namespace dip
