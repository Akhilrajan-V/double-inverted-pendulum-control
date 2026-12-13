#include "dip/control/lqr_controller.hpp"

#include <algorithm>
#include <stdexcept>

namespace dip {

LqrController::LqrController(const Eigen::MatrixXd& K, double force_limit)
    : force_limit_(force_limit) {
  if (K.rows() != 1 || K.cols() != DoubleInvertedPendulum::kNx) {
    throw std::invalid_argument("LqrController: K must be 1 x 6");
  }
  if (!(force_limit > 0.0)) {
    throw std::invalid_argument("LqrController: force_limit must be > 0");
  }
  K_ = K;
}

LqrController::Input LqrController::compute(const State& s) const {
  //   F = sat(-K s),   |F| <= force_limit
  const double F = -K_ * s;
  return Input(std::clamp(F, -force_limit_, force_limit_));
}

}  // namespace dip
