// lm and glm fits in C++: the computation of stats::lm.fit() and stats::glm.fit().
//
// glm.fit's iteratively reweighted least squares, step for step: its starting values, its working response and
// weights, its least-squares solve with columns that are negligible in order dropped (LINPACK dqrdc2, tolerance
// min(1e-7, epsilon / 1000)), its step halving, and its convergence rule |dev - devold| / (|dev| + 0.1) < epsilon.
// The families and links are those of R's family objects, with their numerical clamps.
// lm.fit is one such solve with tolerance 1e-7.
//
// Family codes: see glm_core.h (16 * family + link, + 256 for quasi families).

#include "no_fma.h"
#include <RcppArmadillo.h>
#include <Rmath.h>
// [[Rcpp::depends(RcppArmadillo)]]

#include "glm_core.h"
using namespace glmcore;


// One fit: coefficients (NA for dropped columns), whether it converged, number of warnings glm.fit would give.
// [[Rcpp::export(.glm_fit_cpp)]]
Rcpp::List glm_fit_cpp(const arma::mat& X, const arma::vec& y, int fam, bool is_lm, double epsilon = 1e-8, int maxit = 25) {
  GlmFit f = fit_any(X, y, fam, is_lm, epsilon, maxit);
  if (f.failed) return Rcpp::List::create(Rcpp::Named("ok") = false);
  Rcpp::NumericVector b(X.n_cols);
  for (arma::uword j = 0; j < X.n_cols; ++j) b[j] = f.kept[j] ? f.coef[j] : NA_REAL;
  return Rcpp::List::create(Rcpp::Named("ok") = true, Rcpp::Named("coef") = b, Rcpp::Named("rank") = f.rank,
                            Rcpp::Named("converged") = f.converged, Rcpp::Named("n_warn") = f.n_warn);
}

// Predictions on the response scale from coefficients (NA coefficients count as 0, as predict.lm does).
// [[Rcpp::export(.glm_predict_cpp)]]
arma::vec glm_predict_cpp(const arma::mat& X, Rcpp::NumericVector coef, int fam) {
  arma::vec b(coef.size()); for (int j = 0; j < coef.size(); ++j) b[j] = Rcpp::NumericVector::is_na(coef[j]) ? 0.0 : coef[j];
  arma::vec eta = la::matvec_r(X, b); for (arma::uword i = 0; i < eta.n_elem; ++i) eta[i] = linkinv(eta[i], fam);
  return eta;
}

// A whole K-fold run: held-out predictions for every row (NA in folds whose fit failed) and per-fold counts.
// codes: n x f integer matrix of factor codes (1..L, 0 for none) for the refit failure rules of lm()/glm().
// [[Rcpp::export(.glm_cv_cpp)]]
Rcpp::List glm_cv_cpp(const arma::mat& X, const arma::vec& y, const arma::ivec& folds, int K, int fam, bool is_lm,
                      double epsilon, int maxit, const arma::imat& codes) {
  const arma::uword n = y.n_elem; arma::vec pred(n); pred.fill(NA_REAL);
  int no_pred = 0, rank_def = 0, not_conv = 0, n_warn = 0;
  for (int k = 1; k <= K; ++k) {
    arma::uvec te = arma::find(folds == k); if (te.n_elem == 0) continue;
    arma::uvec tr = arma::find(folds != k);
    if (codes.n_cols > 0 && !factor_ok(codes, tr, te)) { ++no_pred; continue; }
    GlmFit f = fit_any(X.rows(tr), y.elem(tr), fam, is_lm, epsilon, maxit);
    if (f.failed) { ++no_pred; continue; }
    if (f.rank < int(X.n_cols)) ++rank_def;
    if (!f.converged) ++not_conv;
    n_warn += f.n_warn;
    arma::vec eta = la::matvec_r(arma::mat(X.rows(te)), f.coef); bool fin = true;
    for (arma::uword r = 0; r < te.n_elem; ++r) { double m = linkinv(eta[r], fam); if (!std::isfinite(m)) fin = false; pred[te[r]] = m; }
    if (!fin) { for (arma::uword r = 0; r < te.n_elem; ++r) pred[te[r]] = NA_REAL; ++no_pred; }
  }
  return Rcpp::List::create(Rcpp::Named("p") = pred, Rcpp::Named("n_no_pred") = no_pred, Rcpp::Named("n_rank_deficient") = rank_def,
                            Rcpp::Named("n_not_converged") = not_conv, Rcpp::Named("n_warn") = n_warn);
}
