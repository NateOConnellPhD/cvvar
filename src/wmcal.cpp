// The working model's calibration datasets in C++: one calibration dataset's draws (covariates, smoothing step,
// uniforms, folds) from its task seeds with the copy of R's generator, then its CV score at every slope factor.
// The R code it replaces (.wm_cal_r(), .wm_count_r() in R/working_model.R) made the same draws in the same order on
// R's generator; the products are Eigen's (linalg.h).

#include "no_fma.h"
#include "linalg.h"
#include "rrng.h"
#include "seeds.h"
// [[Rcpp::depends(RcppArmadillo, RcppEigen)]]

Rcpp::NumericMatrix draw_covariates_mt(const Rcpp::List& xg, int m, rrng::MT& g);
Rcpp::NumericVector ridge_cal_brier(const arma::mat& X, const arma::vec& U, const arma::vec& xb, const arma::vec& a,
                                    const arma::vec& s, const arma::ivec& foldid, double lambda, int min_count, double lava_u);
Rcpp::NumericVector ridge_cal_pois(const arma::mat& X, const arma::vec& U, const arma::vec& xb, const arma::vec& a, const arma::vec& s,
                                   const arma::vec& phi, const arma::ivec& foldid, double lambda, bool observed);

namespace {

// x %*% y for column-major x (nrx x ncx) and y (nry x ncy), nry = ncx
inline std::vector<double> matprod(const double* x, int nrx, int ncx, const double* y, int nry, int ncy) {
  std::vector<double> z((std::size_t) nrx * ncy, 0.0);
  if (nrx == 0 || ncx == 0 || nry == 0 || ncy == 0) return z;
  la::MapM(z.data(), nrx, ncy).noalias() = la::CMapM(x, nrx, ncx) * la::CMapM(y, nry, ncy);
  return z;
}

// One calibration dataset's covariates: the draw on the dataset stream, then the smoothing step (.smooth_x()) with
// its normal draws on their own stream.
arma::mat cal_covariates(const Rcpp::List& xg, SEXP smooth, int n, rrng::MT& g, int smooth_seed) {
  Rcpp::NumericMatrix Xd = draw_covariates_mt(xg, n, g);
  arma::mat Xs(Xd.begin(), Xd.nrow(), Xd.ncol());
  if (!Rf_isNull(smooth)) {
    Rcpp::List sm(smooth); Rcpp::NumericVector xbar = sm["xbar"]; Rcpp::NumericMatrix L = sm["L"]; Rcpp::IntegerVector ci = sm["cont_idx"];
    const double b = Rcpp::as<double>(sm["b"]); const int q = ci.size();
    rrng::MT gs(smooth_seed); std::vector<double> E((std::size_t) n * q); for (double& e : E) e = gs.norm_rand();
    std::vector<double> tL((std::size_t) q * q); for (int i = 0; i < q; ++i) for (int j = 0; j < q; ++j) tL[i + (std::size_t) q * j] = L(j, i);
    std::vector<double> EL = matprod(E.data(), n, q, tL.data(), q, q);
    const double sc = std::sqrt(1 + b * b);
    for (int k = 0; k < q; ++k) for (int i = 0; i < n; ++i) {
      double& v = Xs(i, ci[k] - 1); v = ((v - xbar[k]) + b * EL[i + (std::size_t) n * k]) / sc + xbar[k];
    }
  }
  return Xs;
}
std::vector<int> folds_of(rrng::MT& g, const std::vector<int>& idx, int nf, std::vector<int>& fid) {
  std::vector<int> perm = g.sample_int(idx.size());
  for (std::size_t t = 0; t < idx.size(); ++t) fid[idx[t]] = ((perm[t] - 1) % nf) + 1;
  return perm;
}

}  // namespace

// Binary calibration dataset r (.wm_cal_r()): its CV Brier score at each slope factor s with intercept a; NA where
// a class has fewer than 2 observations for the folds.
// ex (wm_haven(expand = TRUE, refit = TRUE), R/wm_binary.R): a product or square of two standardized covariates that is
// part of the index, a + b * (z1 * z2 - center) / scale, or several of them in ex$terms. With ex$fit the ridge fit whose
// CV Brier score is returned has the terms as further covariates; without it that fit stays on the covariates alone.
// [[Rcpp::export(.wm_cal_r_cpp)]]
Rcpp::NumericVector wm_cal_r_cpp(const Rcpp::List& xg, SEXP smooth, const arma::vec& b, double a1, const arma::vec& a, const arma::vec& s,
                                 double lambda, int n, double base, int r, SEXP ex = R_NilValue) {
  rrng::MT g(seeds::task(base, "wm_cal_data", r));
  arma::mat Xs = cal_covariates(xg, smooth, n, g, seeds::task(base, "smooth_x", r, 2));
  arma::vec U(n); for (int i = 0; i < n; ++i) U[i] = g.unif_rand();
  std::vector<double> xbv = matprod(Xs.memptr(), n, Xs.n_cols, b.memptr(), b.n_elem, 1); arma::vec xbs(xbv);
  bool fit_term = false; double lava_u = 0.0; arma::mat zc;                     // one column for each term (ex itself, or the terms of ex$terms)
  if (!Rf_isNull(ex)) {
    const Rcpp::List e(ex); const bool many = e.containsElementNamed("terms") && !Rf_isNull(e["terms"]);
    const Rcpp::List tl = many ? Rcpp::List(e["terms"]) : Rcpp::List::create(e); const int nt = tl.size();
    zc.set_size(n, nt);
    for (int k = 0; k < nt; ++k) {
      const Rcpp::List t = tl[k]; const Rcpp::IntegerVector pr2 = t["pair"]; const Rcpp::NumericVector mu = t["mu"], sd = t["sd"];
      const double ea = t["a"], eb = t["b"], ec = t["center"], es = t["scale"]; const int j1 = pr2[0] - 1, j2 = pr2[1] - 1;
      for (int i = 0; i < n; ++i) { zc(i, k) = (((Xs(i, j1) - mu[0]) / sd[0]) * ((Xs(i, j2) - mu[1]) / sd[1]) - ec) / es; xbs[i] += ea + eb * zc(i, k); }
    }
    fit_term = e.containsElementNamed("fit") && Rcpp::as<bool>(e["fit"]);
    if (e.containsElementNamed("lava") && !Rf_isNull(e["lava"])) lava_u = Rcpp::as<double>(e["lava"]);  // the score is the LAVA fit's, at this threshold
  }
  std::vector<int> cases, controls; for (int i = 0; i < n; ++i) (U[i] < R::plogis(a1 + xbs[i], 0.0, 1.0, 1, 0) ? cases : controls).push_back(i);
  const int nf = std::min<int>(10, std::min(cases.size(), controls.size()));
  if (nf < 2) return Rcpp::NumericVector(s.n_elem, NA_REAL);
  rrng::MT gf(seeds::task(base, "wm_cal_folds", r)); std::vector<int> fid(n);
  folds_of(gf, cases, nf, fid); folds_of(gf, controls, nf, fid);
  arma::ivec fv(n); for (int i = 0; i < n; ++i) fv[i] = fid[i];
  if (fit_term && zc.n_cols) { const arma::mat Xa = arma::join_rows(Xs, zc); return ridge_cal_brier(Xa, U, xbs, a, s, fv, lambda, 3, lava_u); }
  return ridge_cal_brier(Xs, U, xbs, a, s, fv, lambda, 3, lava_u);
}

// Count calibration dataset r (.wm_count_r()): ridge's CV Poisson deviance at each grid value.
// [[Rcpp::export(.wm_count_r_cpp)]]
Rcpp::NumericVector wm_count_r_cpp(const Rcpp::List& xg, SEXP smooth, const arma::vec& b, const arma::vec& a, const arma::vec& s, const arma::vec& phi,
                                   double lambda, int n, double base, int r) {
  rrng::MT g(seeds::task(base, "wm_cal_data", r));
  arma::mat Xs = cal_covariates(xg, smooth, n, g, seeds::task(base, "smooth_x", r, 2));
  arma::vec U(n); for (int i = 0; i < n; ++i) U[i] = g.unif_rand();
  rrng::MT gf(seeds::task(base, "wm_cal_folds", r)); std::vector<int> all(n); for (int i = 0; i < n; ++i) all[i] = i;
  std::vector<int> fid(n); folds_of(gf, all, 10, fid);
  arma::ivec fv(n); for (int i = 0; i < n; ++i) fv[i] = fid[i];
  std::vector<double> xbv = matprod(Xs.memptr(), n, Xs.n_cols, b.memptr(), b.n_elem, 1);
  return ridge_cal_pois(Xs, U, arma::vec(xbv), a, s, phi, fv, lambda, false);
}

// The working model's ridge CV folds (.ridge_binary(), .ridge_continuous(), .ridge_count()): nrep columns of
// sample(rep(seq_len(nfold), length.out = n)) on the stream set.seed(seed), or, when y is given, the same draw
// within the 1s and then within the 0s of each column.
// [[Rcpp::export(.ridge_folds_cpp)]]
Rcpp::IntegerMatrix ridge_folds_cpp(int seed, int n, int nfold, int nrep, Rcpp::Nullable<Rcpp::IntegerVector> y = R_NilValue) {
  rrng::MT g(seed); Rcpp::IntegerMatrix fid(n, nrep); std::vector<int> f(n);
  std::vector<int> ones, zeros, all(n); for (int i = 0; i < n; ++i) all[i] = i;
  if (y.isNotNull()) { Rcpp::IntegerVector yy(y); for (int i = 0; i < n; ++i) { if (yy[i] == 1) ones.push_back(i); else if (yy[i] == 0) zeros.push_back(i); } }
  for (int r = 0; r < nrep; ++r) {
    std::fill(f.begin(), f.end(), 0);
    if (y.isNotNull()) { folds_of(g, ones, nfold, f); folds_of(g, zeros, nfold, f); } else folds_of(g, all, nfold, f);
    for (int i = 0; i < n; ++i) fid(i, r) = f[i];
  }
  return fid;
}
