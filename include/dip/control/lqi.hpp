#pragma once

#include <Eigen/Dense>

namespace dip {

/// Plant augmented with integrators of the tracked outputs.
///
///   d/dt [s]   [ A   0 ] [s]   [B]
///        [z] = [ Cr  0 ] [z] + [0] u      (z_dot = Cr s - r, r enters separately)
struct AugmentedModel {
  Eigen::MatrixXd A;  ///< (n+p) x (n+p)
  Eigen::MatrixXd B;  ///< (n+p) x m
};

/// LQI design: LQR on the augmented model, gain split into state and integral parts.
///
///   u = -Ks s - Ki z
struct LqiDesign {
  Eigen::MatrixXd Ks;                 ///< m x n state gain
  Eigen::MatrixXd Ki;                 ///< m x p integral gain
  Eigen::MatrixXd P;                  ///< (n+p) x (n+p) CARE solution of the augmented model
  Eigen::VectorXcd closed_loop_poles; ///< eigenvalues of A_aug - B_aug [Ks Ki]
};

/// Build the augmented (A, B) for integrating p tracked outputs y_r = Cr s.
/// @param A  n x n,  B  n x m,  Cr  p x n
/// @throws std::invalid_argument on inconsistent shapes.
AugmentedModel augment_integral(const Eigen::MatrixXd& A, const Eigen::MatrixXd& B,
                                const Eigen::MatrixXd& Cr);

/// Design LQI gains. Q is (n+p) x (n+p) (last p entries weight the integrators), R is m x m.
/// @throws std::invalid_argument on bad shapes.
LqiDesign design_lqi(const Eigen::MatrixXd& A, const Eigen::MatrixXd& B,
                     const Eigen::MatrixXd& Cr, const Eigen::MatrixXd& Q,
                     const Eigen::MatrixXd& R);

}  // namespace dip
