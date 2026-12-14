// The working model's covariate distribution, fitted in C++ (R/xgen.R's .xgen_fit()):
// normal scores of the continuous columns, their regression on the binary columns, and a
// probabilistic PCA covariance of a rank chosen by cross-validated Gaussian likelihood. The computation is R's code's;
// the matrix operations are Eigen's, so the results agree with the R code to rounding. The fold draw is R's sample()
// from the task seed (rrng.h).

#include "no_fma.h"
#include <RcppEigen.h>
// [[Rcpp::depends(RcppEigen)]]
#include <vector>
#include <algorithm>
#include <cmath>
#include "rrng.h"

namespace {

typedef std::vector<double> Vec;
struct Mat { int r = 0, c = 0; Vec v; Mat() {} Mat(int r_, int c_, double x = 0.0) : r(r_), c(c_), v((std::size_t) r_ * c_, x) {}
  double& operator()(int i, int j) { return v[i + (std::size_t) r * j]; } double operator()(int i, int j) const { return v[i + (std::size_t) r * j]; } };

typedef Eigen::Map<const Eigen::MatrixXd> CMap; typedef Eigen::Map<Eigen::MatrixXd> WMap;
inline CMap em(const Mat& x) { return CMap(x.v.data(), x.r, x.c); }
inline WMap ew(Mat& x) { return WMap(x.v.data(), x.r, x.c); }

// x %*% y
Mat matprod(const Mat& x, const Mat& y) {
  Mat z(x.r, y.c); if (x.r == 0 || x.c == 0 || y.r == 0 || y.c == 0) return z;
  ew(z).noalias() = em(x) * em(y); return z;
}
// crossprod(x)
Mat symcrossprod(const Mat& x) {
  Mat z(x.c, x.c); if (x.r == 0 || x.c == 0) return z;
  WMap w = ew(z); w.selfadjointView<Eigen::Lower>().rankUpdate(em(x).transpose());
  w.triangularView<Eigen::StrictlyUpper>() = w.transpose(); return z;
}
// crossprod(x, y)
Mat crossprod(const Mat& x, const Mat& y) {
  Mat z(x.c, y.c); if (x.r == 0 || x.c == 0 || y.r == 0 || y.c == 0) return z;
  ew(z).noalias() = em(x).transpose() * em(y); return z;
}
Mat transpose(const Mat& x) { Mat t(x.c, x.r); for (int i = 0; i < x.r; ++i) for (int j = 0; j < x.c; ++j) t(j, i) = x(i, j); return t; }
// solve(a, b): LU with partial pivoting
Mat solve(const Mat& a, const Mat& b) {
  Eigen::FullPivLU<Eigen::MatrixXd> lu(em(a)); if (!lu.isInvertible()) Rcpp::stop("solve: singular matrix");
  Mat B(b.r, b.c); ew(B) = lu.solve(em(b)); return B;
}
// eigen(x, symmetric = TRUE): values decreasing, vectors in that order
void eigen_sym(const Mat& x, Vec& values, Mat& vectors) {
  const int n = x.r; Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(em(x));
  if (es.info() != Eigen::Success) Rcpp::stop("eigen: the eigendecomposition failed");
  const Eigen::VectorXd& ev = es.eigenvalues(); const Eigen::MatrixXd& V = es.eigenvectors();      // increasing
  values.resize(n); vectors = Mat(n, n);
  for (int k = 0; k < n; ++k) { values[k] = ev[n - 1 - k]; for (int i = 0; i < n; ++i) vectors(i, k) = V(i, n - 1 - k); }
}
// chol(x): the upper triangular U with x = U'U; false when x is not positive definite
bool chol_upper(const Mat& x, Mat& U) {
  Eigen::LLT<Eigen::MatrixXd> llt(em(x)); if (llt.info() != Eigen::Success) return false;
  U = Mat(x.r, x.c); ew(U) = llt.matrixU(); return true;
}
// R's mean() of doubles: long double sum, then the correction pass
double rmean(const Vec& x) {
  long double s = 0; for (double v : x) s += v; s /= x.size();
  if (std::isfinite((double) s)) { long double t = 0; for (double v : x) t += (v - s); s += t / x.size(); }
  return (double) s;
}
// cov(x) (cov.c, complete observations)
Mat cov(const Mat& x) {
  const int n = x.r, nc = x.c; Mat ans(nc, nc); Vec xm(nc);
  for (int i = 0; i < nc; ++i) {
    long double sum = 0; for (int k = 0; k < n; ++k) sum += x(k, i);
    long double tmp = sum / n;
    if (std::isfinite((double) tmp)) { sum = 0; for (int k = 0; k < n; ++k) sum += (x(k, i) - tmp); tmp = tmp + sum / n; }
    xm[i] = (double) tmp;
  }
  for (int i = 0; i < nc; ++i) for (int j = 0; j <= i; ++j) {
    const long double xxm = xm[i], yym = xm[j];        // long double in R's cov.c, so the differences are formed in long double
    long double sum = 0; for (int k = 0; k < n; ++k) sum += (x(k, i) - xxm) * (x(k, j) - yym);
    ans(j, i) = ans(i, j) = (double) (sum / (n - 1));
  }
  return ans;
}
// .make_pd(): symmetrize and floor the eigenvalues
Mat make_pd(const Mat& S, double floor_eigen = 1e-5) {
  const int q = S.r; Mat S2(q, q); for (int i = 0; i < q; ++i) for (int j = 0; j < q; ++j) S2(i, j) = (S(i, j) + S(j, i)) / 2;
  Vec vals; Mat V; eigen_sym(S2, vals, V); for (double& v : vals) v = std::max(v, floor_eigen);
  Mat tV = transpose(V); for (int i = 0; i < q; ++i) for (int j = 0; j < q; ++j) tV(i, j) = vals[i] * tV(i, j);
  return matprod(V, tV);
}
// .ppca_covariance(), in two parts: the floored covariance of the residuals and its eigendecomposition, which do not
// depend on the rank (computed once per training fold for all ranks), and the rank's covariance from them. The floored
// covariance S = V diag(vals) V' has the eigendecomposition (vals, V) itself, so one decomposition gives both. The
// rank's covariance has eigenvalues at least psi >= floor_eigen (rank < q) or is S (rank >= q), so the R code's
// final .make_pd() leaves it as it is.
struct PpcaBase { Mat S; Vec vals; Mat U; };
PpcaBase ppca_base(const Mat& R, double floor_eigen = 1e-5) {
  PpcaBase b; const Mat C = cov(R); const int q = C.r;
  Mat C2(q, q); for (int i = 0; i < q; ++i) for (int j = 0; j < q; ++j) C2(i, j) = (C(i, j) + C(j, i)) / 2;
  eigen_sym(C2, b.vals, b.U); for (double& v : b.vals) v = std::max(v, floor_eigen);
  Mat tV = transpose(b.U); for (int i = 0; i < q; ++i) for (int j = 0; j < q; ++j) tV(i, j) = b.vals[i] * tV(i, j);
  b.S = matprod(b.U, tV);
  return b;
}
Mat symmetrized(const Mat& A) { const int q = A.r; Mat S(q, q); for (int i = 0; i < q; ++i) for (int j = 0; j < q; ++j) S(i, j) = (A(i, j) + A(j, i)) / 2; return S; }
Mat ppca_from(const PpcaBase& b, int rank, double floor_eigen = 1e-5) {
  const Mat& S = b.S; const Vec& vals = b.vals; const Mat& U = b.U; const int q = S.r;
  if (rank >= q) return symmetrized(S);
  if (rank <= 0) { Mat D(q, q); double m = std::max(rmean(vals), floor_eigen); for (int i = 0; i < q; ++i) D(i, i) = m; return D; }
  Vec tail(vals.begin() + rank, vals.end()); double psi = std::max(rmean(tail), floor_eigen);
  Mat Ur(q, rank); for (int j = 0; j < rank; ++j) for (int i = 0; i < q; ++i) Ur(i, j) = U(i, j);
  Mat Dg(rank, rank); for (int j = 0; j < rank; ++j) Dg(j, j) = std::sqrt(std::max(vals[j] - psi, 0.0));
  Mat load = matprod(Ur, Dg); Mat LL = matprod(load, transpose(load));
  for (int i = 0; i < q; ++i) LL(i, i) = LL(i, i) + psi;
  return symmetrized(LL);
}
Mat ppca_covariance(const Mat& R, int rank, double floor_eigen = 1e-5) {
  if (R.c == 1) { Mat out(1, 1); out(0, 0) = std::max(cov(R)(0, 0), floor_eigen); return out; }
  return ppca_from(ppca_base(R, floor_eigen), rank, floor_eigen);
}
// .gaussian_nll(): log det(Sigma) + r' Sigma^-1 r averaged over the rows r of R, halved. The covariances passed here
// have eigenvalues at least the floor, so the R code's .make_pd() leaves them as they are; the log-determinant and the
// quadratic forms come from the Cholesky factor L (Sigma = L L', r' Sigma^-1 r = |L^-1 r|^2).
double gaussian_nll(const Mat& R, const Mat& Sigma) {
  Eigen::LLT<Eigen::MatrixXd> llt(em(Sigma)); if (llt.info() != Eigen::Success) Rcpp::stop("gaussian_nll: the covariance is not positive definite");
  const Eigen::MatrixXd& L = llt.matrixLLT(); double ld = 0.0; for (int i = 0; i < Sigma.r; ++i) ld += 2.0 * std::log(L(i, i));
  Eigen::MatrixXd Y = em(R).transpose(); llt.matrixL().solveInPlace(Y);           // q x n: column i is L^-1 r_i
  Vec terms(R.r); for (int i = 0; i < R.r; ++i) terms[i] = ld + Y.col(i).squaredNorm();
  return 0.5 * rmean(terms);
}
Mat rows_of(const Mat& x, const std::vector<int>& idx) { Mat y(idx.size(), x.c); for (int j = 0; j < x.c; ++j) for (std::size_t r = 0; r < idx.size(); ++r) y(r, j) = x(idx[r], j); return y; }
Mat latent_design(const Mat& D) { Mat W(D.r, D.c + 1, 1.0); for (int j = 0; j < D.c; ++j) for (int i = 0; i < D.r; ++i) W(i, j + 1) = D(i, j); return W; }
Mat fit_latent_mean(const Mat& D, const Mat& Z, const std::vector<int>& idx, double ridge) {
  Mat W = latent_design(rows_of(D, idx)); Mat A = symcrossprod(W); for (int j = 1; j < A.r; ++j) A(j, j) = A(j, j) + ridge;
  return solve(A, crossprod(W, rows_of(Z, idx)));
}
Mat residual(const Mat& D, const Mat& Z, const std::vector<int>& idx, const Mat& B) {
  Mat Zr = rows_of(Z, idx), F = matprod(latent_design(rows_of(D, idx)), B);
  for (std::size_t t = 0; t < Zr.v.size(); ++t) Zr.v[t] = Zr.v[t] - F.v[t];
  return Zr;
}
Rcpp::NumericMatrix to_r(const Mat& m) { Rcpp::NumericMatrix out(m.r, m.c); std::copy(m.v.begin(), m.v.end(), out.begin()); return out; }

}  // namespace

// The covariate distribution's fit: the list .xgen_fit() returns.
// [[Rcpp::export(.xgen_fit_cpp)]]
Rcpp::List xgen_fit_cpp(const Rcpp::NumericMatrix& Xin, int seed, int max_rank = 5, int cv_folds = 5, double ridge = 1e-6) {
  const int n = Xin.nrow(), p = Xin.ncol();
  std::vector<int> bin_idx, cont_idx;
  for (int j = 0; j < p; ++j) {
    std::vector<double> u; for (int i = 0; i < n; ++i) { double v = Xin(i, j); if (R_finite(v)) u.push_back(v); }
    std::sort(u.begin(), u.end()); u.erase(std::unique(u.begin(), u.end()), u.end());
    bool bin = u.size() <= 2; for (double v : u) if (v != 0.0 && v != 1.0) bin = false;
    (bin ? bin_idx : cont_idx).push_back(j);
  }
  if (cont_idx.empty()) Rcpp::stop("The working model's covariate distribution needs at least one continuous covariate.");
  const int q = cont_idx.size(); Mat D(n, bin_idx.size()), Z(n, q);
  for (std::size_t b = 0; b < bin_idx.size(); ++b) for (int i = 0; i < n; ++i) D(i, b) = Xin(i, bin_idx[b]);
  Rcpp::List maps(q); Rcpp::NumericVector zgrid(n); for (int i = 0; i < n; ++i) zgrid[i] = R::qnorm(((i + 1) - 0.5) / n, 0.0, 1.0, 1, 0);
  for (int k = 0; k < q; ++k) {                       // normal scores: ranks with ties averaged
    const int j = cont_idx[k]; std::vector<int> o(n); for (int i = 0; i < n; ++i) o[i] = i;
    std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return Xin(a, j) < Xin(b, j); });
    std::vector<double> xs(n); for (int i = 0; i < n; ++i) xs[i] = Xin(o[i], j);
    for (int s = 0; s < n;) { int e = s; while (e + 1 < n && xs[e + 1] == xs[s]) ++e; double r = (s + e + 2) / 2.0;
      for (int t = s; t <= e; ++t) Z(o[t], k) = R::qnorm((r - 0.5) / n, 0.0, 1.0, 1, 0); s = e + 1; }
    maps[k] = Rcpp::List::create(Rcpp::Named("z") = Rcpp::clone(zgrid), Rcpp::Named("x") = Rcpp::NumericVector(xs.begin(), xs.end()));
  }
  cv_folds = std::min(cv_folds, std::max(2, (int) std::floor(n / 25.0)));
  rrng::MT g(seed); std::vector<int> perm = g.sample_int(n); std::vector<int> f(n);
  for (int i = 0; i < n; ++i) f[i] = ((perm[i] - 1) % cv_folds) + 1;
  std::vector<int> ranks; for (int r = 0; r <= std::min(max_rank, std::max(0, q - 1)); ++r) ranks.push_back(r);
  if (std::find(ranks.begin(), ranks.end(), q) == ranks.end()) ranks.push_back(q);
  std::vector<std::vector<int>> trs(cv_folds), vas(cv_folds);
  for (int i = 0; i < n; ++i) for (int k = 0; k < cv_folds; ++k) (f[i] == k + 1 ? vas[k] : trs[k]).push_back(i);
  std::vector<Mat> Rtr(cv_folds), Rva(cv_folds);
  for (int k = 0; k < cv_folds; ++k) { Mat B = fit_latent_mean(D, Z, trs[k], ridge); Rtr[k] = residual(D, Z, trs[k], B); Rva[k] = residual(D, Z, vas[k], B); }
  Rcpp::NumericVector scores(ranks.size()); Rcpp::CharacterVector snames(ranks.size());
  std::vector<PpcaBase> bases(cv_folds); if (q > 1) for (int k = 0; k < cv_folds; ++k) bases[k] = ppca_base(Rtr[k]);
  for (std::size_t ii = 0; ii < ranks.size(); ++ii) {
    Vec fl(cv_folds);
    for (int k = 0; k < cv_folds; ++k) fl[k] = gaussian_nll(Rva[k], q > 1 ? ppca_from(bases[k], ranks[ii]) : ppca_covariance(Rtr[k], ranks[ii]));
    scores[ii] = rmean(fl); snames[ii] = std::to_string(ranks[ii]);
  }
  scores.attr("names") = snames;
  int best = 0; for (std::size_t ii = 1; ii < ranks.size(); ++ii) if (scores[ii] < scores[best]) best = ii;
  const int rank_sel = ranks[best];
  std::vector<int> all(n); for (int i = 0; i < n; ++i) all[i] = i;
  Mat B = fit_latent_mean(D, Z, all, ridge); Mat R = residual(D, Z, all, B);
  Mat Sigma = ppca_covariance(R, rank_sel);
  Mat C; if (!chol_upper(Sigma, C)) Rcpp::stop("chol: the covariance is not positive definite");
  Rcpp::CharacterVector cn = Rcpp::colnames(Xin), cont_names(q); for (int k = 0; k < q; ++k) cont_names[k] = cn[cont_idx[k]];
  Rcpp::IntegerVector bi(bin_idx.size()), ci(q); for (std::size_t b = 0; b < bin_idx.size(); ++b) bi[b] = bin_idx[b] + 1; for (int k = 0; k < q; ++k) ci[k] = cont_idx[k] + 1;
  // the dimnames R gives D (X[, bin_idx]) and B (solve(crossprod(cbind(1, D)), crossprod(cbind(1, D), Z)))
  const int nb = bin_idx.size(); Rcpp::CharacterVector bin_names(nb), brow(nb + 1); brow[0] = "";
  for (int b = 0; b < nb; ++b) { bin_names[b] = cn[bin_idx[b]]; brow[b + 1] = cn[bin_idx[b]]; }
  Rcpp::NumericMatrix Dr = to_r(D), Br = to_r(B);
  if (nb > 0) Dr.attr("dimnames") = Rcpp::List::create(R_NilValue, bin_names);   // R builds an empty D without names
  Br.attr("dimnames") = Rcpp::List::create(nb > 0 ? (SEXP) brow : R_NilValue, cont_names);
  return Rcpp::List::create(Rcpp::Named("X") = Xin, Rcpp::Named("n_obs") = n, Rcpp::Named("p") = p, Rcpp::Named("D") = Dr,
                            Rcpp::Named("bin_idx") = bi, Rcpp::Named("cont_idx") = ci, Rcpp::Named("maps") = maps, Rcpp::Named("B") = Br,
                            Rcpp::Named("Sigma") = to_r(Sigma), Rcpp::Named("chol_Sigma") = to_r(C), Rcpp::Named("rank") = rank_sel,
                            Rcpp::Named("rank_scores") = scores, Rcpp::Named("col_names") = cn, Rcpp::Named("cont_names") = cont_names);
}

// .smooth_fit(X, cont_idx): the smoothing step's bandwidth, column means, t(chol()) of the floored covariance, and
// whether the floor changed it (an eigenvalue of the covariance below the floor).
// [[Rcpp::export(.smooth_fit_cpp)]]
Rcpp::List smooth_fit_cpp(const Rcpp::NumericMatrix& X, const Rcpp::IntegerVector& cont_idx) {
  const int n = X.nrow(), q = cont_idx.size(); Mat Xc(n, q);
  for (int k = 0; k < q; ++k) for (int i = 0; i < n; ++i) Xc(i, k) = X(i, cont_idx[k] - 1);
  Mat S = cov(Xc), Spd = make_pd(S);
  Mat S2(q, q); for (int j = 0; j < q; ++j) for (int i = 0; i < q; ++i) S2(i, j) = (S(i, j) + S(j, i)) / 2;
  bool changed = false;
  { Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(em(S2), Eigen::EigenvaluesOnly);
    if (es.info() != Eigen::Success) Rcpp::stop("eigen: the eigendecomposition failed");
    for (int k = 0; k < q; ++k) if (es.eigenvalues()[k] < 1e-5) changed = true; }
  Mat C; if (!chol_upper(Spd, C)) Rcpp::stop("chol: the covariance is not positive definite");
  Rcpp::NumericMatrix L(q, q); for (int j = 0; j < q; ++j) for (int i = 0; i < q; ++i) L(i, j) = C(j, i);
  Rcpp::NumericVector xbar(q);                         // colMeans(): one long double pass per column
  for (int k = 0; k < q; ++k) { long double sum = 0; for (int i = 0; i < n; ++i) sum += Xc(i, k); sum /= n; xbar[k] = (double) sum; }
  SEXP dn = Rf_getAttrib(X, R_DimNamesSymbol);
  if (!Rf_isNull(dn) && !Rf_isNull(VECTOR_ELT(dn, 1))) {
    Rcpp::CharacterVector cn(VECTOR_ELT(dn, 1)), nm(q); for (int k = 0; k < q; ++k) nm[k] = cn[cont_idx[k] - 1]; xbar.attr("names") = nm;
  }
  return Rcpp::List::create(Rcpp::Named("b") = std::pow((double) n, -1.0 / 3.0), Rcpp::Named("xbar") = xbar, Rcpp::Named("L") = L,
                            Rcpp::Named("cont_idx") = cont_idx, Rcpp::Named("make_pd_changed") = changed);
}

