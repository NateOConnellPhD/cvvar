// The working model's covariate distribution, fitted in C++ (R/xgen.R's .xgen_fit()):
// normal scores of the continuous columns, their regression on the binary columns, and a
// probabilistic PCA covariance of a rank chosen by cross-validated Gaussian likelihood. Every matrix operation is the
// one R's code makes, with R's own BLAS and LAPACK called as R calls them (matprod, crossprod, symcrossprod, cov,
// eigen's La_rs, determinant, solve, chol), and sums as R's sum(), rowSums() and mean(); the fold draw is R's
// sample() from the task seed (rrng.h).

#define USE_FC_LEN_T
#include <Rcpp.h>
#include <Rconfig.h>
#include <R_ext/BLAS.h>
#include <R_ext/Lapack.h>
#ifndef FCONE
#define FCONE
#endif
#include <vector>
#include <algorithm>
#include <cmath>
#include "rrng.h"

namespace {

typedef std::vector<double> Vec;
struct Mat { int r = 0, c = 0; Vec v; Mat() {} Mat(int r_, int c_, double x = 0.0) : r(r_), c(c_), v((std::size_t) r_ * c_, x) {}
  double& operator()(int i, int j) { return v[i + (std::size_t) r * j]; } double operator()(int i, int j) const { return v[i + (std::size_t) r * j]; } };

// x %*% y (array.c matprod, no NaN)
Mat matprod(const Mat& x, const Mat& y) {
  Mat z(x.r, y.c); int nrx = x.r, ncx = x.c, nry = y.r, ncy = y.c, ione = 1; double one = 1.0, zero = 0.0;
  if (nrx == 0 || ncx == 0 || nry == 0 || ncy == 0) return z;
  if (ncy == 1) F77_CALL(dgemv)("N", &nrx, &ncx, &one, x.v.data(), &nrx, y.v.data(), &ione, &zero, z.v.data(), &ione FCONE);
  else if (nrx == 1) F77_CALL(dgemv)("T", &nry, &ncy, &one, y.v.data(), &nry, x.v.data(), &ione, &zero, z.v.data(), &ione FCONE);
  else F77_CALL(dgemm)("N", "N", &nrx, &ncy, &ncx, &one, x.v.data(), &nrx, y.v.data(), &nry, &zero, z.v.data(), &nrx FCONE FCONE);
  return z;
}
// crossprod(x) (symcrossprod)
Mat symcrossprod(const Mat& x) {
  int nr = x.r, nc = x.c; Mat z(nc, nc); double one = 1.0, zero = 0.0;
  if (nr == 0 || nc == 0) return z;
  F77_CALL(dsyrk)("U", "T", &nc, &nr, &one, x.v.data(), &nr, &zero, z.v.data(), &nc FCONE FCONE);
  for (int i = 1; i < nc; i++) for (int j = 0; j < i; j++) z(i, j) = z(j, i);
  return z;
}
// crossprod(x, y)
Mat crossprod(const Mat& x, const Mat& y) {
  Mat z(x.c, y.c); int nrx = x.r, ncx = x.c, nry = y.r, ncy = y.c, ione = 1; double one = 1.0, zero = 0.0;
  if (nrx == 0 || ncx == 0 || nry == 0 || ncy == 0) return z;
  if (ncy == 1) F77_CALL(dgemv)("T", &nrx, &ncx, &one, x.v.data(), &nrx, y.v.data(), &ione, &zero, z.v.data(), &ione FCONE);
  else if (ncx == 1) F77_CALL(dgemv)("T", &nry, &ncy, &one, y.v.data(), &nry, x.v.data(), &ione, &zero, z.v.data(), &ione FCONE);
  else F77_CALL(dgemm)("T", "N", &ncx, &ncy, &nrx, &one, x.v.data(), &nrx, y.v.data(), &nry, &zero, z.v.data(), &ncx FCONE FCONE);
  return z;
}
Mat transpose(const Mat& x) { Mat t(x.c, x.r); for (int i = 0; i < x.r; ++i) for (int j = 0; j < x.c; ++j) t(j, i) = x(i, j); return t; }
// solve(a, b) (La_solve: dgesv on copies)
Mat solve(const Mat& a, const Mat& b) {
  int n = a.r, p = b.c, info = 0; Vec av = a.v; Mat B = b; std::vector<int> ipiv(n);
  F77_CALL(dgesv)(&n, &p, av.data(), &n, ipiv.data(), B.v.data(), &n, &info);
  if (info != 0) Rcpp::stop("solve: singular matrix");
  return B;
}
Mat identity(int n) { Mat I(n, n); for (int i = 0; i < n; ++i) I(i, i) = 1.0; return I; }
// eigen(x, symmetric = TRUE): values decreasing, vectors in that order (La_rs, then rev)
void eigen_sym(const Mat& x, Vec& values, Mat& vectors) {
  int n = x.r, il = 0, iu = 0, m = 0, info = 0, lwork = -1, liwork = -1, itmp = 0; double vl = 0, vu = 0, abstol = 0, tmp = 0;
  Vec rx = x.v, rv(n); Mat rz(n, n); std::vector<int> isuppz(2 * (std::size_t) n);
  F77_CALL(dsyevr)("V", "A", "L", &n, rx.data(), &n, &vl, &vu, &il, &iu, &abstol, &m, rv.data(), rz.v.data(), &n, isuppz.data(), &tmp, &lwork, &itmp, &liwork, &info FCONE FCONE FCONE);
  lwork = (int) tmp; liwork = itmp; Vec work(lwork); std::vector<int> iwork(liwork);
  F77_CALL(dsyevr)("V", "A", "L", &n, rx.data(), &n, &vl, &vu, &il, &iu, &abstol, &m, rv.data(), rz.v.data(), &n, isuppz.data(), work.data(), &lwork, iwork.data(), &liwork, &info FCONE FCONE FCONE);
  if (info != 0) Rcpp::stop("eigen: dsyevr failed");
  values.resize(n); vectors = Mat(n, n);
  for (int k = 0; k < n; ++k) { values[k] = rv[n - 1 - k]; for (int i = 0; i < n; ++i) vectors(i, k) = rz(i, n - 1 - k); }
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
// depend on the rank (computed once per training fold for all ranks), and the rank's covariance from them
struct PpcaBase { Mat S; Vec vals; Mat U; };
PpcaBase ppca_base(const Mat& R, double floor_eigen = 1e-5) {
  PpcaBase b; b.S = make_pd(cov(R), floor_eigen); eigen_sym(b.S, b.vals, b.U); for (double& v : b.vals) v = std::max(v, floor_eigen);
  return b;
}
Mat ppca_from(const PpcaBase& b, int rank, double floor_eigen = 1e-5) {
  const Mat& S = b.S; const Vec& vals = b.vals; const Mat& U = b.U; const int q = S.r;
  if (rank >= q) return make_pd(S, floor_eigen);
  if (rank <= 0) { Mat D(q, q); double m = std::max(rmean(vals), floor_eigen); for (int i = 0; i < q; ++i) D(i, i) = m; return D; }
  Vec tail(vals.begin() + rank, vals.end()); double psi = std::max(rmean(tail), floor_eigen);
  Mat Ur(q, rank); for (int j = 0; j < rank; ++j) for (int i = 0; i < q; ++i) Ur(i, j) = U(i, j);
  Mat Dg(rank, rank); for (int j = 0; j < rank; ++j) Dg(j, j) = std::sqrt(std::max(vals[j] - psi, 0.0));
  Mat load = matprod(Ur, Dg); Mat LL = matprod(load, transpose(load));
  for (int i = 0; i < q; ++i) LL(i, i) = LL(i, i) + psi;
  return make_pd(LL, floor_eigen);
}
Mat ppca_covariance(const Mat& R, int rank, double floor_eigen = 1e-5) {
  if (R.c == 1) { Mat out(1, 1); out(0, 0) = std::max(cov(R)(0, 0), floor_eigen); return out; }
  return ppca_from(ppca_base(R, floor_eigen), rank, floor_eigen);
}
// .gaussian_nll()
double gaussian_nll(const Mat& R, const Mat& Sigma0) {
  Mat Sigma = make_pd(Sigma0); const int q = Sigma.r;
  int n = q, info = 0; Vec a = Sigma.v; std::vector<int> jpvt(n); F77_CALL(dgetrf)(&n, &n, a.data(), &n, jpvt.data(), &info);
  double ld; if (info > 0) ld = R_NegInf; else { ld = 0.0; for (int i = 0; i < n; ++i) { double d = a[i * (std::size_t) (n + 1)]; ld += std::log(d < 0 ? -d : d); } }
  Mat Sinv = solve(Sigma, identity(q)); Mat RS = matprod(R, Sinv);
  Vec terms(R.r);
  { std::vector<long double> rs(R.r, 0.0L); for (int j = 0; j < R.c; ++j) for (int i = 0; i < R.r; ++i) rs[i] += RS(i, j) * R(i, j);
    for (int i = 0; i < R.r; ++i) terms[i] = ld + (double) rs[i]; }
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
  Mat C = Sigma; for (int j = 0; j < q; ++j) for (int i = j + 1; i < q; ++i) C(i, j) = 0.0;     // chol(): dpotrf on the upper triangle
  int nq = q, info = 0; F77_CALL(dpotrf)("U", &nq, C.v.data(), &nq, &info FCONE);
  if (info != 0) Rcpp::stop("chol: the covariance is not positive definite");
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
// whether the floor changed it (eigen(only.values = TRUE), which R computes with dsyevr's JOBZ = "N").
// [[Rcpp::export(.smooth_fit_cpp)]]
Rcpp::List smooth_fit_cpp(const Rcpp::NumericMatrix& X, const Rcpp::IntegerVector& cont_idx) {
  const int n = X.nrow(), q = cont_idx.size(); Mat Xc(n, q);
  for (int k = 0; k < q; ++k) for (int i = 0; i < n; ++i) Xc(i, k) = X(i, cont_idx[k] - 1);
  Mat S = cov(Xc), Spd = make_pd(S);
  Mat S2(q, q); for (int j = 0; j < q; ++j) for (int i = 0; i < q; ++i) S2(i, j) = (S(i, j) + S(j, i)) / 2;
  bool changed = false;
  {
    int nn = q, il = 0, iu = 0, m = 0, info = 0, lwork = -1, liwork = -1, itmp = 0; double vl = 0, vu = 0, abstol = 0, tmp = 0, dz = 0;
    Vec rx = S2.v, rv(q); std::vector<int> isuppz(2 * (std::size_t) q);
    F77_CALL(dsyevr)("N", "A", "L", &nn, rx.data(), &nn, &vl, &vu, &il, &iu, &abstol, &m, rv.data(), &dz, &nn, isuppz.data(), &tmp, &lwork, &itmp, &liwork, &info FCONE FCONE FCONE);
    lwork = (int) tmp; liwork = itmp; Vec work(lwork); std::vector<int> iwork(liwork);
    F77_CALL(dsyevr)("N", "A", "L", &nn, rx.data(), &nn, &vl, &vu, &il, &iu, &abstol, &m, rv.data(), &dz, &nn, isuppz.data(), work.data(), &lwork, iwork.data(), &liwork, &info FCONE FCONE FCONE);
    if (info != 0) Rcpp::stop("eigen: dsyevr failed");
    for (double v : rv) if (v < 1e-5) changed = true;
  }
  Mat C = Spd; for (int j = 0; j < q; ++j) for (int i = j + 1; i < q; ++i) C(i, j) = 0.0;
  int nq = q, info = 0; F77_CALL(dpotrf)("U", &nq, C.v.data(), &nq, &info FCONE);
  if (info > 0) Rcpp::stop("the leading minor of order %d is not positive", info);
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

