#include "dip/control/care.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace dip {

// ---------------------------------------------------------------------------
// Input validation (provided)
// ---------------------------------------------------------------------------
void validate_care_inputs(const Eigen::MatrixXd& A, const Eigen::MatrixXd& B,
                          const Eigen::MatrixXd& Q, const Eigen::MatrixXd& R) {
  const Eigen::Index n = A.rows();
  const Eigen::Index m = B.cols();
  auto fail = [](const std::string& msg) { throw std::invalid_argument("CARE: " + msg); };

  if (n == 0 || A.cols() != n) fail("A must be square and non-empty");
  if (B.rows() != n || m == 0) fail("B must have the same number of rows as A");
  if (Q.rows() != n || Q.cols() != n) fail("Q must be n x n");
  if (R.rows() != m || R.cols() != m) fail("R must be m x m");
  if (!Q.isApprox(Q.transpose(), 1e-12)) fail("Q must be symmetric");
  if (!R.isApprox(R.transpose(), 1e-12)) fail("R must be symmetric");
  if (R.llt().info() != Eigen::Success) fail("R must be positive definite");
}

// ---------------------------------------------------------------------------
// Step 1: Hamiltonian matrix
// ---------------------------------------------------------------------------
Eigen::MatrixXd care_hamiltonian(const Eigen::MatrixXd& A, const Eigen::MatrixXd& B,
                                 const Eigen::MatrixXd& Q, const Eigen::MatrixXd& R) {
  validate_care_inputs(A, B, Q, R);

  //   H = [  A    -B R^-1 B^T ]
  //       [ -Q    -A^T        ]
  const Eigen::Index n = A.rows();
  const Eigen::MatrixXd X = R.llt().solve(B.transpose());  // R^-1 B^T without inverting R
  Eigen::MatrixXd H(2 * n, 2 * n);
  H.topLeftCorner(n, n) = A;
  H.topRightCorner(n, n) = -B * X;
  H.bottomLeftCorner(n, n) = -Q;
  H.bottomRightCorner(n, n) = -A.transpose();
  return H;
}

// ---------------------------------------------------------------------------
// Step 2: matrix sign function
// ---------------------------------------------------------------------------
MatrixSignResult matrix_sign(const Eigen::MatrixXd& H, const CareOptions& options) {
  //   Z_0 = H,   Z_{k+1} = 1/2 (c_k Z_k + (c_k Z_k)^-1),   c_k = |det Z_k|^(-1/N)
  //   converges to sign(H): stable eigenvalues -> -1, unstable -> +1
  const double N = static_cast<double>(H.rows());
  Eigen::MatrixXd Z = H;
  for (int k = 0; k < options.max_iterations; ++k) {
    const Eigen::PartialPivLU<Eigen::MatrixXd> lu(Z);
    const double det = std::abs(lu.determinant());
    if (!(det > 0.0) || !std::isfinite(det)) {
      throw std::runtime_error(
          "matrix_sign: singular iterate (H has eigenvalues on the imaginary axis?)");
    }
    const double c = std::pow(det, -1.0 / N);
    const Eigen::MatrixXd Znext = 0.5 * (c * Z + lu.inverse() / c);
    if (!Znext.allFinite()) {
      throw std::runtime_error("matrix_sign: iteration produced NaN/Inf");
    }
    if ((Znext - Z).lpNorm<1>() <= options.tolerance * Znext.lpNorm<1>()) {
      return MatrixSignResult{Znext, k + 1};
    }
    Z = Znext;
  }
  throw std::runtime_error("matrix_sign: did not converge in " +
                           std::to_string(options.max_iterations) + " iterations");
}

// ---------------------------------------------------------------------------
// Step 3: extract P from sign(H)
// ---------------------------------------------------------------------------
Eigen::MatrixXd care_from_sign(const Eigen::MatrixXd& W) {
  //   W [I; P] = -[I; P]   =>   [ W12     ] P = - [ W11 + I ]
  //                             [ W22 + I ]       [ W21     ]
  const Eigen::Index n = W.rows() / 2;
  const Eigen::MatrixXd I = Eigen::MatrixXd::Identity(n, n);

  Eigen::MatrixXd lhs(2 * n, n);
  lhs.topRows(n) = W.topRightCorner(n, n);
  lhs.bottomRows(n) = W.bottomRightCorner(n, n) + I;

  Eigen::MatrixXd rhs(2 * n, n);
  rhs.topRows(n) = -(W.topLeftCorner(n, n) + I);
  rhs.bottomRows(n) = -W.bottomLeftCorner(n, n);

  const Eigen::MatrixXd P = lhs.colPivHouseholderQr().solve(rhs);  // least squares
  return 0.5 * (P + P.transpose());
}

// ---------------------------------------------------------------------------
// Step 4: residual
// ---------------------------------------------------------------------------
double care_residual(const Eigen::MatrixXd& A, const Eigen::MatrixXd& B,
                     const Eigen::MatrixXd& Q, const Eigen::MatrixXd& R,
                     const Eigen::MatrixXd& P) {
  //   max | A^T P + P A - P B R^-1 B^T P + Q |
  const Eigen::MatrixXd X = R.llt().solve(B.transpose() * P);  // R^-1 B^T P
  const Eigen::MatrixXd res = A.transpose() * P + P * A - P * B * X + Q;
  return res.cwiseAbs().maxCoeff();
}

// ---------------------------------------------------------------------------
// Step 5: full solver
// ---------------------------------------------------------------------------
CareSolution solve_care(const Eigen::MatrixXd& A, const Eigen::MatrixXd& B,
                        const Eigen::MatrixXd& Q, const Eigen::MatrixXd& R,
                        const CareOptions& options) {
  //   H -> W = sign(H) -> P,   then verify the CARE residual
  const Eigen::MatrixXd H = care_hamiltonian(A, B, Q, R);
  const MatrixSignResult sign = matrix_sign(H, options);

  CareSolution sol;
  sol.P = care_from_sign(sign.sign);
  sol.sign_iterations = sign.iterations;
  sol.residual = care_residual(A, B, Q, R, sol.P);
  if (!sol.P.allFinite()) {
    throw std::runtime_error("solve_care: solution contains NaN/Inf (system not stabilizable?)");
  }
  return sol;
}

}  // namespace dip
