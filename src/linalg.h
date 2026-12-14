// Linear algebra without BLAS or LAPACK. The package links neither (no Fortran runtime is needed to install it), and
// Armadillo is compiled with ARMA_DONT_USE_BLAS and ARMA_DONT_USE_LAPACK (src/Makevars).
//
// The working model's solves, decompositions and large products are Eigen's, on Armadillo's memory.
// The refits of a user's lm or glm multiply the design by the coefficients with matvec_r(), which adds the columns in
// the order of the reference BLAS dgemv that R's %*% calls, so a refit gives what R's glm.fit() gives under R's
// default BLAS.

#ifndef CVVAR_LINALG_H
#define CVVAR_LINALG_H

#include <RcppArmadillo.h>
#include <RcppEigen.h>
#include <cmath>

namespace la {

typedef Eigen::Map<const Eigen::MatrixXd> CMapM;
typedef Eigen::Map<const Eigen::VectorXd> CMapV;
typedef Eigen::Map<Eigen::MatrixXd> MapM;
typedef Eigen::Map<Eigen::VectorXd> MapV;

inline CMapM cm(const arma::mat& A) { return CMapM(A.memptr(), A.n_rows, A.n_cols); }
inline CMapV cv(const arma::vec& a) { return CMapV(a.memptr(), a.n_elem); }
inline MapM wm(arma::mat& A) { return MapM(A.memptr(), A.n_rows, A.n_cols); }
inline MapV wv(arma::vec& a) { return MapV(a.memptr(), a.n_elem); }

// A b and A' b
inline arma::vec mv(const arma::mat& A, const arma::vec& b) {
  arma::vec z(A.n_rows); if (A.n_rows == 0) return z;
  if (A.n_cols == 0) { z.zeros(); return z; }
  wv(z).noalias() = cm(A) * cv(b); return z;
}
inline arma::vec tmv(const arma::mat& A, const arma::vec& b) {
  arma::vec z(A.n_cols); if (A.n_cols == 0) return z;
  if (A.n_rows == 0) { z.zeros(); return z; }
  wv(z).noalias() = cm(A).transpose() * cv(b); return z;
}
// A B
inline arma::mat mm(const arma::mat& A, const arma::mat& B) {
  arma::mat Z(A.n_rows, B.n_cols); if (Z.n_elem == 0) return Z;
  if (A.n_cols == 0) { Z.zeros(); return Z; }
  wm(Z).noalias() = cm(A) * cm(B); return Z;
}
// Zt' Zt (the Gram matrix of the columns of Zt), both triangles filled
inline arma::mat gram_t(const arma::mat& Zt) {
  const arma::uword n = Zt.n_cols; arma::mat K(n, n, arma::fill::zeros); if (n == 0 || Zt.n_rows == 0) return K;
  MapM k = wm(K); k.selfadjointView<Eigen::Lower>().rankUpdate(cm(Zt).transpose());
  k.triangularView<Eigen::StrictlyUpper>() = k.transpose(); return K;
}

// Solves H x = b for a symmetric H: Cholesky, and LU with partial pivoting when H is not positive definite (as
// Armadillo's solve() with likely_sympd and no_approx). False when H is singular or the solution is not finite.
inline bool sym_solve(const arma::mat& H, const arma::vec& b, arma::vec& x) {
  const arma::uword d = H.n_rows; x.set_size(d); if (d == 0) return true;
  Eigen::LLT<Eigen::MatrixXd> llt(cm(H));
  if (llt.info() == Eigen::Success) { wv(x) = llt.solve(cv(b)); return x.is_finite(); }
  Eigen::FullPivLU<Eigen::MatrixXd> lu(cm(H));
  if (!lu.isInvertible()) return false;
  wv(x) = lu.solve(cv(b)); return x.is_finite();
}

// Thin singular value decomposition A = U diag(d) V' (divide and conquer), singular values decreasing
inline bool svd_thin(const arma::mat& A, arma::mat& U, arma::vec& d, arma::mat& V) {
  if (A.n_elem == 0) return false;
  Eigen::BDCSVD<Eigen::MatrixXd> s(cm(A), Eigen::ComputeThinU | Eigen::ComputeThinV);
  const Eigen::MatrixXd& u = s.matrixU(); const Eigen::MatrixXd& v = s.matrixV(); const Eigen::VectorXd& sv = s.singularValues();
  U.set_size(u.rows(), u.cols()); V.set_size(v.rows(), v.cols()); d.set_size(sv.size());
  wm(U) = u; wm(V) = v; wv(d) = sv;
  return U.is_finite() && V.is_finite() && d.is_finite();
}

// X b in the order of the reference BLAS dgemv ('N', alpha = 1, beta = 0) that R's %*% calls for a matrix times a
// vector: the result starts at zero and each column with a nonzero coefficient is added in turn. R's reference BLAS is
// Fortran built with the compiler's defaults, which fuse z + t * x into one rounding wherever the processor has a fused
// multiply-add (Apple Silicon); this loop is left to fuse the same way, unlike the rest of cvvar (no_fma.h).
inline arma::vec matvec_r(const arma::mat& X, const arma::vec& b) {
#ifdef __clang__
#pragma STDC FP_CONTRACT ON
#endif
  const arma::uword n = X.n_rows, p = X.n_cols; arma::vec z(n, arma::fill::zeros);
  const double* x = X.memptr(); double* zz = z.memptr();
  for (arma::uword j = 0; j < p; ++j) {
    const double t = b[j]; if (t == 0.0) continue;
    const double* xj = x + j * n; for (arma::uword i = 0; i < n; ++i) zz[i] += t * xj[i];
  }
  return z;
}

}  // namespace la

#endif
