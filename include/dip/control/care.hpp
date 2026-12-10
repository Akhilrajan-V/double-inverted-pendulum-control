#pragma once

#include <Eigen/Dense>

namespace dip {

/// Continuous-time algebraic Riccati equation (CARE):
///
///     A^T P + P A - P B R^{-1} B^T P + Q = 0
///
/// solved with the matrix sign function of the Hamiltonian matrix.
///
/// Dynamic-size matrices are fine here: the gain is designed once, offline,
/// not inside the real-time loop.
///
/// The solver is built in five testable steps (tests/test_care.cpp):
///   1. care_hamiltonian   build the 2n x 2n Hamiltonian matrix H
///   2. matrix_sign        compute sign(H) by Newton iteration
///   3. care_from_sign     read P out of sign(H)
///   4. care_residual      measure how well P satisfies the CARE
///   5. solve_care         chain steps 1-4

struct CareOptions {
  int max_iterations = 100;  ///< Newton iterations allowed for sign(H)
  double tolerance = 1e-13;  ///< relative change that counts as converged
};

struct MatrixSignResult {
  Eigen::MatrixXd sign;  ///< sign(H)
  int iterations = 0;    ///< Newton iterations used
};

struct CareSolution {
  Eigen::MatrixXd P;        ///< stabilizing solution, symmetric positive semidefinite
  int sign_iterations = 0;  ///< Newton iterations used by matrix_sign
  double residual = 0.0;    ///< max |A^T P + P A - P B R^-1 B^T P + Q|
};

/// Checks shapes (A n x n, B n x m, Q n x n, R m x m), symmetry of Q and R,
/// and that R is positive definite.
/// @throws std::invalid_argument describing the first problem found.
void validate_care_inputs(const Eigen::MatrixXd& A, const Eigen::MatrixXd& B,
                          const Eigen::MatrixXd& Q, const Eigen::MatrixXd& R);

/// Step 1: H = [ A, -B R^-1 B^T ; -Q, -A^T ].
Eigen::MatrixXd care_hamiltonian(const Eigen::MatrixXd& A, const Eigen::MatrixXd& B,
                                 const Eigen::MatrixXd& Q, const Eigen::MatrixXd& R);

/// Step 2: sign(H) by the scaled Newton iteration Z <- (cZ + (cZ)^-1) / 2.
/// @throws std::runtime_error if it does not converge (e.g. H has eigenvalues
///         on the imaginary axis, where sign() is undefined).
MatrixSignResult matrix_sign(const Eigen::MatrixXd& H, const CareOptions& options = CareOptions{});

/// Step 3: solve [W12; W22 + I] P = -[W11 + I; W21] in the least-squares sense,
/// where W = sign(H) is split into n x n blocks. Returns the symmetrized P.
Eigen::MatrixXd care_from_sign(const Eigen::MatrixXd& W);

/// Step 4: max-abs entry of A^T P + P A - P B R^-1 B^T P + Q.
double care_residual(const Eigen::MatrixXd& A, const Eigen::MatrixXd& B,
                     const Eigen::MatrixXd& Q, const Eigen::MatrixXd& R,
                     const Eigen::MatrixXd& P);

/// Step 5: full solver.
CareSolution solve_care(const Eigen::MatrixXd& A, const Eigen::MatrixXd& B,
                        const Eigen::MatrixXd& Q, const Eigen::MatrixXd& R,
                        const CareOptions& options = CareOptions{});

}  // namespace dip
