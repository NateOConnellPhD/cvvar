// A draw of m rows from the working model, in C++: the covariates (binary columns as
// observed rows drawn with replacement, continuous columns from the Gaussian copula given them, mapped back through
// the empirical normal-score maps), the smoothing step, and the outcome. The draws on R's generator are made in the
// order R's code makes them (sample.int with replacement, rnorm filling an m x q matrix by column, runif or
// sample.int for the outcome), so the result is the R code's. The normal draws of the smoothing step come from
// their own streams and are passed in.

#include "no_fma.h"
#include <Rcpp.h>
#include <Rmath.h>
#include <R_ext/Random.h>
#include <vector>
#include "rrng.h"
#include "rrng_dist.h"

namespace {

// stats::approx(x, y, xout = v, rule = 2, ties = "ordered") for one value (R's approx1)
inline double approx1(double v, const double* x, const double* y, int n) {
  if (n == 0) return R_NaN;
  int i = 0, j = n - 1;
  if (v < x[i]) return y[0];
  if (v > x[j]) return y[n - 1];
  while (i < j - 1) { int ij = (i + j) / 2; if (v < x[ij]) j = ij; else i = ij; }
  if (v == x[j]) return y[j];
  if (v == x[i]) return y[i];
  return y[i] + (y[j] - y[i]) * ((v - x[i]) / (x[j] - x[i]));
}

}  // namespace

// R's own generator, for draws on the session's stream
struct RGlobal { double unif_index(double n) { return R_unif_index(n); } double norm_rand() { return ::norm_rand(); } double unif_rand() { return ::unif_rand(); } };

// The covariates of m rows, on a generator (R's, or rrng::MT) in the order of the R code.
template <class G> Rcpp::NumericMatrix draw_covariates_g(const Rcpp::List& xg, int m, G& g) {
  const Rcpp::NumericMatrix D = xg["D"], Bm = xg["B"], Cs = xg["chol_Sigma"];
  const Rcpp::List maps = xg["maps"];
  const Rcpp::IntegerVector bin_idx = xg["bin_idx"], cont_idx = xg["cont_idx"];
  const int n_obs = Rcpp::as<int>(xg["n_obs"]), p = Rcpp::as<int>(xg["p"]), nb = D.ncol(), q = Bm.ncol();
  Rcpp::NumericMatrix X(m, p);
  std::vector<int> rows(m, 0);
  if (nb > 0) for (int i = 0; i < m; ++i) rows[i] = (int) g.unif_index((double) n_obs);
  std::vector<double> Z(m * q);
  for (int k = 0; k < q; ++k) for (int i = 0; i < m; ++i) {
    double s = Bm(0, k); for (int b = 0; b < nb; ++b) s += D(rows[i], b) * Bm(1 + b, k); Z[i + m * k] = s;
  }
  std::vector<double> E(m * q); for (int t = 0; t < m * q; ++t) E[t] = g.norm_rand();
  for (int k = 0; k < q; ++k) for (int i = 0; i < m; ++i) { double s = 0; for (int j = 0; j < q; ++j) s += E[i + m * j] * Cs(j, k); Z[i + m * k] += s; }
  for (int b = 0; b < (int) bin_idx.size(); ++b) for (int i = 0; i < m; ++i) X(i, bin_idx[b] - 1) = D(rows[i], b);
  for (int k = 0; k < (int) cont_idx.size(); ++k) {
    Rcpp::List mp = maps[k]; Rcpp::NumericVector mz = mp["z"], mx = mp["x"];
    for (int i = 0; i < m; ++i) X(i, cont_idx[k] - 1) = approx1(Z[i + m * k], mz.begin(), mx.begin(), mz.size());
  }
  Rcpp::CharacterVector cn = xg["col_names"]; Rcpp::colnames(X) = cn;
  return X;
}

Rcpp::NumericMatrix draw_covariates(const Rcpp::List& xg, int m) { RGlobal g; return draw_covariates_g(xg, m, g); }
Rcpp::NumericMatrix draw_covariates_mt(const Rcpp::List& xg, int m, rrng::MT& g) { return draw_covariates_g(xg, m, g); }

// [[Rcpp::export(.xgen_draw_cpp)]]
Rcpp::NumericMatrix xgen_draw_cpp(const Rcpp::List& xg, int m) { Rcpp::RNGScope scope; return draw_covariates(xg, m); }

// fw: the fitted working model (R list). Esm: m x q normal draws of the smoothing step (or 0 x 0); e0: m normal
// draws for the smoothed error (or empty). Returns list(X, y, sigma_ratio_max); y is NULL when a binary draw does
// not reach min_cases of each class in max_tries.
template <class G> Rcpp::List wm_draw_g(const Rcpp::List& fw, int m, const Rcpp::NumericMatrix& Esm, const Rcpp::NumericVector& e0,
                                         int min_cases, int max_tries, G& g) {
  const Rcpp::List xg = fw["xgen"];
  const int p = Rcpp::as<int>(xg["p"]);
  Rcpp::NumericMatrix X = draw_covariates_g(xg, m, g);
  // smoothing step on the continuous columns
  if (fw.containsElementNamed("smooth") && !Rf_isNull(fw["smooth"]) && Esm.nrow() == m) {
    Rcpp::List sm = fw["smooth"]; Rcpp::NumericVector xbar = sm["xbar"]; Rcpp::NumericMatrix L = sm["L"]; Rcpp::IntegerVector ci = sm["cont_idx"];
    double b = Rcpp::as<double>(sm["b"]), sc = std::sqrt(1.0 + b * b); const int qq = ci.size();
    for (int k = 0; k < qq; ++k) for (int i = 0; i < m; ++i) {
      double s = 0; for (int j = 0; j < qq; ++j) s += Esm(i, j) * L(k, j);
      double& v = X(i, ci[k] - 1); v = (v - xbar[k] + b * s) / sc + xbar[k];
    }
  }
  // outcome
  const bool binary = Rcpp::as<bool>(fw["binary"]);
  const std::string kind = fw.containsElementNamed("kind") ? Rcpp::as<std::string>(fw["kind"]) : (binary ? "binary" : "real");
  Rcpp::RObject y = R_NilValue; double smax = NA_REAL;
  if (kind == "count") {          // negative binomial with mean exp(a + x'b) and dispersion phi; Poisson at phi = 0
    const Rcpp::List cw = fw["count"]; double a = cw["a"], phi = cw["phi"]; Rcpp::NumericVector b = cw["b"];
    Rcpp::NumericVector yy(m);
    for (int i = 0; i < m; ++i) { double s = a; for (int j = 0; j < p; ++j) s += X(i, j) * b[j]; double mu = std::exp(s); yy[i] = phi > 0 ? rrng::rnbinom_mu(g, 1.0 / phi, mu) : rrng::rpois(g, mu); }
    y = yy;
  } else if (binary) {
    Rcpp::NumericVector th = fw["theta"]; std::vector<double> pr(m);
    for (int i = 0; i < m; ++i) { double s = th[0]; for (int j = 0; j < p; ++j) s += X(i, j) * th[1 + j]; pr[i] = R::plogis(s, 0.0, 1.0, 1, 0); }
    for (int t = 0; t < max_tries; ++t) {
      Rcpp::IntegerVector yy(m); int s = 0;
      for (int i = 0; i < m; ++i) { yy[i] = g.unif_rand() < pr[i] ? 1 : 0; s += yy[i]; }
      if (s >= min_cases && m - s >= min_cases) { y = yy; break; }
    }
  } else {
    const Rcpp::List wm = fw["wm"]; const std::string type = Rcpp::as<std::string>(wm["type"]);
    const Rcpp::List rg = fw["ridge"]; double b0 = rg["beta0"], sig = rg["sigma"]; Rcpp::NumericVector be = rg["beta"];
    Rcpp::NumericVector yy(m);
    if (type == "ridge") {
      for (int i = 0; i < m; ++i) { double s = b0; for (int j = 0; j < p; ++j) s += X(i, j) * be[j]; yy[i] = s; }
      for (int i = 0; i < m; ++i) yy[i] += sig * g.norm_rand();
    } else {
      const Rcpp::List vf = fw["varfun"]; double c2 = vf["c2"], vb0 = vf["beta0"]; Rcpp::NumericVector vb = vf["beta"];
      Rcpp::NumericVector u = fw["u"]; std::vector<double> s(m); double mx = R_NegInf;
      for (int i = 0; i < m; ++i) { double t = vb0; for (int j = 0; j < p; ++j) t += X(i, j) * vb[j]; s[i] = std::sqrt(c2 * std::exp(t)); if (s[i] > mx) mx = s[i]; }
      smax = mx / sig;
      std::vector<double> uu(m); for (int i = 0; i < m; ++i) uu[i] = u[(int) g.unif_index((double) u.size())];
      bool smooth = fw.containsElementNamed("smooth") && !Rf_isNull(fw["smooth"]) && e0.size() == m;
      if (smooth) { Rcpp::List sm = fw["smooth"]; double b = Rcpp::as<double>(sm["b"]); for (int i = 0; i < m; ++i) uu[i] = (uu[i] + b * e0[i]) / std::sqrt(1 + b * b); }
      for (int i = 0; i < m; ++i) { double t = b0; for (int j = 0; j < p; ++j) t += X(i, j) * be[j]; yy[i] = t + s[i] * uu[i]; }
    }
    if (kind == "positive") for (int i = 0; i < m; ++i) yy[i] = std::exp(yy[i]);   // the working model of log y
    y = yy;
  }
  return Rcpp::List::create(Rcpp::Named("X") = X, Rcpp::Named("y") = y, Rcpp::Named("sigma_ratio_max") = smax);
}

// [[Rcpp::export(.wm_draw_cpp)]]
Rcpp::List wm_draw_cpp(const Rcpp::List& fw, int m, const Rcpp::NumericMatrix& Esm, const Rcpp::NumericVector& e0,
                       int min_cases, int max_tries) {
  Rcpp::RNGScope scope; RGlobal g;
  return wm_draw_g(fw, m, Esm, e0, min_cases, max_tries, g);
}

// One synthetic dataset (.wm_synthetic()), with every draw on the copy of R's generator: the dataset's stream
// (seed_data) for the covariates and the outcome, and their own streams for the smoothing step's normal draws of the
// covariates (seed_x) and of the errors (seed_e). The session's generator is not touched.
// [[Rcpp::export(.wm_synthetic_cpp)]]
Rcpp::List wm_synthetic_cpp(const Rcpp::List& fw, int m, int seed_data, int seed_x, int seed_e, int min_cases, int max_tries) {
  Rcpp::NumericMatrix Esm(0, 0); Rcpp::NumericVector e0(0);
  const bool binary = Rcpp::as<bool>(fw["binary"]);
  const std::string kind = fw.containsElementNamed("kind") && !Rf_isNull(fw["kind"]) ? Rcpp::as<std::string>(fw["kind"]) : (binary ? "binary" : "real");
  if (fw.containsElementNamed("smooth") && !Rf_isNull(fw["smooth"])) {
    const Rcpp::List sm = fw["smooth"]; const int q = Rcpp::IntegerVector(sm["cont_idx"]).size();
    rrng::MT gx(seed_x); Esm = Rcpp::NumericMatrix(m, q); for (R_xlen_t t = 0; t < (R_xlen_t) m * q; ++t) Esm[t] = gx.norm_rand();
    const Rcpp::List wm = fw["wm"];
    if ((kind == "real" || kind == "positive") && Rcpp::as<std::string>(wm["type"]) != "ridge") {
      rrng::MT ge(seed_e); e0 = Rcpp::NumericVector(m); for (int i = 0; i < m; ++i) e0[i] = ge.norm_rand();
    }
  }
  rrng::MT g(seed_data);
  return wm_draw_g(fw, m, Esm, e0, min_cases, max_tries, g);
}
