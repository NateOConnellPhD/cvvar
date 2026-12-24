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

// The matrix products below read their column-major operands in memory order: the loop over rows is innermost, and
// KB columns of the product are accumulated per pass over the left operand. Each entry is still summed over j in
// increasing order, as the loop "s = start; for (j) s += A(i, j) * w(j, k)" sums it, so the results are those of that
// loop bit for bit; only the order in which different entries are worked on changes.
constexpr int KB = 8;

// S[, c] = sum_j A[, j] w(j, k0 + c), c < kb, for A (m x r), each sum started at +0. Terms with w(j, k) == 0 are skipped:
// A is finite, so such a term is a signed zero, and a signed zero added to a sum that starts at +0 leaves it as it is
// (R's reference dgemm skips them too). This halves the work for the triangular factors used here.
template <class W> void colprod_block(const double* A, int m, int r, W w, int k0, int kb, std::vector<double>& S) {
  S.assign((std::size_t) m * kb, 0.0);
  for (int j = 0; j < r; ++j) {
    const double* aj = A + (std::size_t) m * j;
    for (int c = 0; c < kb; ++c) {
      const double wj = w(j, k0 + c); if (wj == 0.0) continue;
      double* s = S.data() + (std::size_t) m * c;
      for (int i = 0; i < m; ++i) s[i] += aj[i] * wj;
    }
  }
}

// eta[i] = a + sum_j X(i, j) b[j], summed over j in increasing order from a (no term skipped).
void lin_pred(const Rcpp::NumericMatrix& X, double a, const double* b, std::vector<double>& eta) {
  const int m = X.nrow(), p = X.ncol(); const double* x = X.begin(); eta.assign(m, a);
  for (int j = 0; j < p; ++j) { const double bj = b[j]; const double* xj = x + (std::size_t) m * j; for (int i = 0; i < m; ++i) eta[i] += xj[i] * bj; }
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
  // the latent mean: Z = cbind(1, D[rows, ]) %*% B
  std::vector<double> Dr((std::size_t) m * nb);
  for (int b = 0; b < nb; ++b) for (int i = 0; i < m; ++i) Dr[i + (std::size_t) m * b] = D(rows[i], b);
  std::vector<double> Z((std::size_t) m * q);
  for (int k = 0; k < q; ++k) {
    double* zk = Z.data() + (std::size_t) m * k; const double b0 = Bm(0, k); for (int i = 0; i < m; ++i) zk[i] = b0;
    for (int b = 0; b < nb; ++b) { const double w = Bm(1 + b, k); const double* db = Dr.data() + (std::size_t) m * b; for (int i = 0; i < m; ++i) zk[i] += db[i] * w; }
  }
  // plus E %*% chol(Sigma), E filled by column
  std::vector<double> E((std::size_t) m * q); for (std::size_t t = 0; t < E.size(); ++t) E[t] = g.norm_rand();
  std::vector<double> S;
  // A covariance mixture (xg$mix, R/xgen_mix.R, with one uniform per row in mix$u): the latent residuals U = E %*%
  // chol(Sigma) are kept, and in the columns mix$j a row's residual u is changed by u %*% Mpos (its uniform below one
  // half) or u %*% Mneg. Without a mixture the residuals are added to the mean as they are made.
  bool mixed = false; Rcpp::NumericMatrix Mpos, Mneg; Rcpp::IntegerVector mj; Rcpp::NumericVector mu;
  if (xg.containsElementNamed("mix") && !Rf_isNull(xg["mix"])) {
    const Rcpp::List mx = xg["mix"];
    if (mx.containsElementNamed("active") && Rcpp::as<bool>(mx["active"]) && mx.containsElementNamed("u") && !Rf_isNull(mx["u"])) {
      mu = Rcpp::as<Rcpp::NumericVector>(mx["u"]);
      if (mu.size() == m) { Mpos = Rcpp::as<Rcpp::NumericMatrix>(mx["Mpos"]); Mneg = Rcpp::as<Rcpp::NumericMatrix>(mx["Mneg"]); mj = Rcpp::as<Rcpp::IntegerVector>(mx["j"]);
                            mixed = Mpos.nrow() == q && Mneg.nrow() == q && Mpos.ncol() == mj.size() && Mneg.ncol() == mj.size(); }
    }
  }
  std::vector<double> U; if (mixed) U.assign((std::size_t) m * q, 0.0);
  for (int k0 = 0; k0 < q; k0 += KB) {
    const int kb = std::min(KB, q - k0);
    colprod_block(E.data(), m, q, [&](int j, int k) { return Cs(j, k); }, k0, kb, S);
    for (int c = 0; c < kb; ++c) {
      double* zk = (mixed ? U.data() : Z.data()) + (std::size_t) m * (k0 + c); const double* sc = S.data() + (std::size_t) m * c;
      for (int i = 0; i < m; ++i) zk[i] += sc[i];
    }
  }
  if (mixed) {
    const int kk = mj.size(); std::vector<double> dl((std::size_t) m * kk, 0.0);
    for (int c = 0; c < kk; ++c) for (int a = 0; a < q; ++a) {
      const double wp = Mpos(a, c), wn = Mneg(a, c); const double* ua = U.data() + (std::size_t) m * a; double* dc = dl.data() + (std::size_t) m * c;
      for (int i = 0; i < m; ++i) dc[i] += ua[i] * (mu[i] < 0.5 ? wp : wn);
    }
    for (int c = 0; c < kk; ++c) { double* uc = U.data() + (std::size_t) m * (mj[c] - 1); const double* dc = dl.data() + (std::size_t) m * c; for (int i = 0; i < m; ++i) uc[i] += dc[i]; }
    for (std::size_t t = 0; t < U.size(); ++t) Z[t] += U[t];
  }
  for (int b = 0; b < (int) bin_idx.size(); ++b) for (int i = 0; i < m; ++i) X(i, bin_idx[b] - 1) = Dr[i + (std::size_t) m * b];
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
  Rcpp::NumericMatrix X = draw_covariates_g(xg, m, g);
  // smoothing step on the continuous columns
  if (fw.containsElementNamed("smooth") && !Rf_isNull(fw["smooth"]) && Esm.nrow() == m) {
    Rcpp::List sm = fw["smooth"]; Rcpp::NumericVector xbar = sm["xbar"]; Rcpp::NumericMatrix L = sm["L"]; Rcpp::IntegerVector ci = sm["cont_idx"];
    double b = Rcpp::as<double>(sm["b"]), sc = std::sqrt(1.0 + b * b); const int qq = ci.size();
    std::vector<double> S;                         // Esm %*% t(L), KB columns at a time
    for (int k0 = 0; k0 < qq; k0 += KB) {
      const int kb = std::min(KB, qq - k0);
      colprod_block(Esm.begin(), m, qq, [&](int j, int k) { return L(k, j); }, k0, kb, S);
      for (int c = 0; c < kb; ++c) {
        const int k = k0 + c; const double* s = S.data() + (std::size_t) m * c;
        for (int i = 0; i < m; ++i) { double& v = X(i, ci[k] - 1); v = (v - xbar[k] + b * s[i]) / sc + xbar[k]; }
      }
    }
  }
  // outcome
  const bool binary = Rcpp::as<bool>(fw["binary"]);
  const std::string kind = fw.containsElementNamed("kind") ? Rcpp::as<std::string>(fw["kind"]) : (binary ? "binary" : "real");
  Rcpp::RObject y = R_NilValue; double smax = NA_REAL;
  if (kind == "count") {          // negative binomial with mean exp(a + x'b) and dispersion phi; Poisson at phi = 0
    const Rcpp::List cw = fw["count"]; double a = cw["a"], phi = cw["phi"]; Rcpp::NumericVector b = cw["b"];
    Rcpp::NumericVector yy(m);
    std::vector<double> eta; lin_pred(X, a, b.begin(), eta);
    for (int i = 0; i < m; ++i) { double mu = std::exp(eta[i]); yy[i] = phi > 0 ? rrng::rnbinom_mu(g, 1.0 / phi, mu) : rrng::rpois(g, mu); }
    y = yy;
  } else if (binary) {
    Rcpp::NumericVector th = fw["theta"]; std::vector<double> pr(m);
    std::vector<double> eta; lin_pred(X, th[0], th.begin() + 1, eta);
    // wm_haven(expand = TRUE): one product or square of two standardized covariates in the log odds (R/wm_binary.R)
    if (fw.containsElementNamed("expand_binary") && !Rf_isNull(fw["expand_binary"])) {
      const Rcpp::List ex = fw["expand_binary"];
      if (ex.containsElementNamed("active") && Rcpp::as<bool>(ex["active"])) {
        // one term (ex itself), or the terms of the refitted model (ex$terms, refit = TRUE)
        const bool many = ex.containsElementNamed("terms") && !Rf_isNull(ex["terms"]);
        const Rcpp::List tl = many ? Rcpp::List(ex["terms"]) : Rcpp::List::create(ex);
        for (int k = 0; k < tl.size(); ++k) {
          const Rcpp::List t = tl[k]; const Rcpp::IntegerVector pr2 = t["pair"]; const Rcpp::NumericVector mu = t["mu"], sd = t["sd"];
          const double ea = t["a"], eb = t["b"], ec = t["center"], es = t["scale"]; const int j1 = pr2[0] - 1, j2 = pr2[1] - 1;
          for (int i = 0; i < m; ++i) eta[i] += ea + eb * (((X(i, j1) - mu[0]) / sd[0]) * ((X(i, j2) - mu[1]) / sd[1]) - ec) / es;
        }
      }
    }
    for (int i = 0; i < m; ++i) pr[i] = R::plogis(eta[i], 0.0, 1.0, 1, 0);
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
      std::vector<double> eta; lin_pred(X, b0, be.begin(), eta);
      for (int i = 0; i < m; ++i) yy[i] = eta[i];
      for (int i = 0; i < m; ++i) yy[i] += sig * g.norm_rand();
    } else {
      const Rcpp::List vf = fw["varfun"]; double c2 = vf["c2"], vb0 = vf["beta0"]; Rcpp::NumericVector vb = vf["beta"];
      Rcpp::NumericVector u = fw["u"]; std::vector<double> s(m); double mx = R_NegInf;
      std::vector<double> eta; lin_pred(X, vb0, vb.begin(), eta);
      for (int i = 0; i < m; ++i) { s[i] = std::sqrt(c2 * std::exp(eta[i])); if (s[i] > mx) mx = s[i]; }
      smax = mx / sig;
      std::vector<double> uu(m); for (int i = 0; i < m; ++i) uu[i] = u[(int) g.unif_index((double) u.size())];
      bool smooth = fw.containsElementNamed("smooth") && !Rf_isNull(fw["smooth"]) && e0.size() == m;
      if (smooth) { Rcpp::List sm = fw["smooth"]; double b = Rcpp::as<double>(sm["b"]); for (int i = 0; i < m; ++i) uu[i] = (uu[i] + b * e0[i]) / std::sqrt(1 + b * b); }
      lin_pred(X, b0, be.begin(), eta);
      for (int i = 0; i < m; ++i) yy[i] = eta[i] + s[i] * uu[i];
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
