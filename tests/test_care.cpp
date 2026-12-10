// Tests for the CARE solver, grouped by build step.
// Run one step at a time:  dip_tests --gtest_filter=CareStep1*

#include "dip/control/care.hpp"
#include "dip/plant/double_inverted_pendulum.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>

namespace {

using Eigen::MatrixXd;

MatrixXd mat(std::initializer_list<std::initializer_list<double>> rows) {
  MatrixXd M(static_cast<Eigen::Index>(rows.size()),
             static_cast<Eigen::Index>(rows.begin()->size()));
  Eigen::Index i = 0;
  for (const auto& r : rows) {
    Eigen::Index j = 0;
    for (double v : r) M(i, j++) = v;
    ++i;
  }
  return M;
}

/// The nominal double inverted pendulum and the weights used for the reference gain.
struct DipProblem {
  MatrixXd A, B, Q, R;
  DipProblem() {
    const dip::DoubleInvertedPendulum plant;
    const auto lin = plant.linearize_upright();
    A = lin.A;
    B = lin.B;
    Q = Eigen::VectorXd((Eigen::VectorXd(6) << 10, 100, 100, 1, 1, 1).finished()).asDiagonal();
    R = mat({{0.1}});
  }
};

/// J = [0 I; -I 0]. H is Hamiltonian exactly when J H is symmetric.
MatrixXd symplectic_j(Eigen::Index n) {
  MatrixXd J = MatrixXd::Zero(2 * n, 2 * n);
  J.topRightCorner(n, n).setIdentity();
  J.bottomLeftCorner(n, n) = -MatrixXd::Identity(n, n);
  return J;
}

// ===========================================================================
// Step 1: Hamiltonian
// ===========================================================================

TEST(CareStep1Hamiltonian, RejectsBadShapes) {
  EXPECT_THROW(dip::care_hamiltonian(MatrixXd::Identity(2, 2), MatrixXd::Ones(3, 1),
                                     MatrixXd::Identity(2, 2), mat({{1}})),
               std::invalid_argument);
  EXPECT_THROW(dip::care_hamiltonian(MatrixXd::Identity(2, 2), MatrixXd::Ones(2, 1),
                                     MatrixXd::Identity(2, 2), mat({{-1}})),
               std::invalid_argument);
}

TEST(CareStep1Hamiltonian, BlocksAreCorrect) {
  const MatrixXd A = mat({{1, 2}, {3, 4}});
  const MatrixXd B = mat({{0}, {1}});
  const MatrixXd Q = mat({{5, 0}, {0, 6}});
  const MatrixXd R = mat({{2}});
  const MatrixXd H = dip::care_hamiltonian(A, B, Q, R);
  ASSERT_EQ(H.rows(), 4);
  ASSERT_EQ(H.cols(), 4);
  const MatrixXd expected = mat({{1, 2, 0, 0},
                                 {3, 4, 0, -0.5},
                                 {-5, 0, -1, -3},
                                 {0, -6, -2, -4}});
  EXPECT_LT((H - expected).cwiseAbs().maxCoeff(), 1e-14) << "H =\n" << H;
}

TEST(CareStep1Hamiltonian, HasHamiltonianStructure) {
  const DipProblem p;
  const MatrixXd H = dip::care_hamiltonian(p.A, p.B, p.Q, p.R);
  const MatrixXd JH = symplectic_j(6) * H;
  EXPECT_LT((JH - JH.transpose()).cwiseAbs().maxCoeff(), 1e-12);
}

TEST(CareStep1Hamiltonian, EigenvaluesSplitEvenlyAcrossImaginaryAxis) {
  const DipProblem p;
  const MatrixXd H = dip::care_hamiltonian(p.A, p.B, p.Q, p.R);
  const Eigen::VectorXcd eig = H.eigenvalues();
  int stable = 0, unstable = 0;
  for (Eigen::Index i = 0; i < eig.size(); ++i) {
    if (eig(i).real() < -1e-9) ++stable;
    if (eig(i).real() > 1e-9) ++unstable;
  }
  EXPECT_EQ(stable, 6);
  EXPECT_EQ(unstable, 6);
}

// ===========================================================================
// Step 2: matrix sign function
// ===========================================================================

TEST(CareStep2Sign, DiagonalMatrix) {
  const MatrixXd D = Eigen::Vector3d(-2.0, 3.0, -0.5).asDiagonal();
  const auto r = dip::matrix_sign(D);
  const MatrixXd expected = Eigen::Vector3d(-1.0, 1.0, -1.0).asDiagonal();
  EXPECT_LT((r.sign - expected).cwiseAbs().maxCoeff(), 1e-12) << r.sign;
}

TEST(CareStep2Sign, SimilarityTransformedMatrix) {
  const MatrixXd T = mat({{1, 2, 0}, {0, 1, 3}, {1, 0, 1}});
  const MatrixXd D = Eigen::Vector3d(-1.0, -4.0, 2.5).asDiagonal();
  const MatrixXd S = Eigen::Vector3d(-1.0, -1.0, 1.0).asDiagonal();
  const MatrixXd Tinv = T.inverse();
  const auto r = dip::matrix_sign(T * D * Tinv);
  EXPECT_LT((r.sign - T * S * Tinv).cwiseAbs().maxCoeff(), 1e-10) << r.sign;
}

TEST(CareStep2Sign, SignOfHamiltonianIsAnInvolutionThatCommutes) {
  const DipProblem p;
  const MatrixXd H = dip::care_hamiltonian(p.A, p.B, p.Q, p.R);
  const auto r = dip::matrix_sign(H);
  const MatrixXd I = MatrixXd::Identity(12, 12);
  EXPECT_LT((r.sign * r.sign - I).cwiseAbs().maxCoeff(), 1e-8);
  EXPECT_LT((r.sign * H - H * r.sign).cwiseAbs().maxCoeff() / H.cwiseAbs().maxCoeff(), 1e-8);
  EXPECT_LT(r.iterations, 50);
}

TEST(CareStep2Sign, ThrowsOnImaginaryAxisEigenvalues) {
  const MatrixXd rotation = mat({{0, 1}, {-1, 0}});  // eigenvalues +-i
  EXPECT_THROW(dip::matrix_sign(rotation), std::runtime_error);
}

// ===========================================================================
// Step 3: extract P
// ===========================================================================

TEST(CareStep3Extract, ScalarProblemMatchesClosedForm) {
  // a = b = q = r = 1:  2p - p^2 + 1 = 0  ->  p = 1 + sqrt(2)
  const MatrixXd one = mat({{1}});
  const auto W = dip::matrix_sign(dip::care_hamiltonian(one, one, one, one)).sign;
  const MatrixXd P = dip::care_from_sign(W);
  ASSERT_EQ(P.rows(), 1);
  EXPECT_NEAR(P(0, 0), 1.0 + std::sqrt(2.0), 1e-12);
}

TEST(CareStep3Extract, DoubleIntegratorMatchesClosedForm) {
  const MatrixXd A = mat({{0, 1}, {0, 0}});
  const MatrixXd B = mat({{0}, {1}});
  const MatrixXd Q = MatrixXd::Identity(2, 2);
  const MatrixXd R = mat({{1}});
  const auto W = dip::matrix_sign(dip::care_hamiltonian(A, B, Q, R)).sign;
  const MatrixXd P = dip::care_from_sign(W);
  const double s3 = std::sqrt(3.0);
  EXPECT_LT((P - mat({{s3, 1}, {1, s3}})).cwiseAbs().maxCoeff(), 1e-10) << P;
}

TEST(CareStep3Extract, ResultIsSymmetric) {
  const DipProblem p;
  const auto W = dip::matrix_sign(dip::care_hamiltonian(p.A, p.B, p.Q, p.R)).sign;
  const MatrixXd P = dip::care_from_sign(W);
  EXPECT_EQ((P - P.transpose()).cwiseAbs().maxCoeff(), 0.0);
}

// ===========================================================================
// Step 4: residual
// ===========================================================================

TEST(CareStep4Residual, ZeroForExactScalarSolution) {
  const MatrixXd one = mat({{1}});
  EXPECT_NEAR(dip::care_residual(one, one, one, one, mat({{1.0 + std::sqrt(2.0)}})), 0.0, 1e-14);
}

TEST(CareStep4Residual, NonZeroForWrongSolution) {
  const MatrixXd one = mat({{1}});
  // 2p - p^2 + 1 at p = 1 is 2.
  EXPECT_NEAR(dip::care_residual(one, one, one, one, one), 2.0, 1e-14);
}

// ===========================================================================
// Step 5: full solver on the double inverted pendulum
// ===========================================================================

TEST(CareStep5Solve, MatchesScipyReferenceGain) {
  const DipProblem p;
  const auto sol = dip::solve_care(p.A, p.B, p.Q, p.R);
  const MatrixXd K = p.R.llt().solve(p.B.transpose() * sol.P);
  // scipy.linalg.solve_continuous_are with the same A, B, Q, R.
  const Eigen::RowVectorXd K_ref = (Eigen::RowVectorXd(6) << 10.0, -247.403618063, 352.9791573376,
                                    16.5903782632, -1.6659903657, 57.1445779347)
                                       .finished();
  EXPECT_LT((K - K_ref).cwiseAbs().maxCoeff() / K_ref.cwiseAbs().maxCoeff(), 1e-8)
      << "K =\n" << K;
}

TEST(CareStep5Solve, SolutionIsStabilizingAndAccurate) {
  const DipProblem p;
  const auto sol = dip::solve_care(p.A, p.B, p.Q, p.R);
  EXPECT_LT(sol.residual, 1e-8 * p.Q.cwiseAbs().maxCoeff());

  const Eigen::SelfAdjointEigenSolver<MatrixXd> eigP(sol.P);
  EXPECT_GT(eigP.eigenvalues().minCoeff(), 0.0) << "P must be positive definite";

  const MatrixXd K = p.R.llt().solve(p.B.transpose() * sol.P);
  const Eigen::VectorXcd cl = (p.A - p.B * K).eigenvalues();
  for (Eigen::Index i = 0; i < cl.size(); ++i) {
    EXPECT_LT(cl(i).real(), 0.0) << "closed-loop pole " << cl(i);
  }
}

}  // namespace
