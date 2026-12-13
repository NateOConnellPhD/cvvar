// lm and glm fits (glm.fit's IRLS, lm.fit), shared by src/glm.cpp and the block engine.
#ifndef CVVAR_GLM_CORE_H
#define CVVAR_GLM_CORE_H
#include "linalg.h"
#include <Rmath.h>
#include <R_ext/RS.h>
#include <cfloat>
#include <algorithm>

// R's dqrls, declared as R_ext/Applic.h declares it. That header is not included because in some R versions it
// brings in R's BLAS header, whose complex routines clash with Armadillo's declarations under clang.
extern "C" void F77_NAME(dqrls)(double *x, int *n, int *p, double *y, int *ny, double *tol, double *b, double *rsd,
                                double *qty, int *k, int *jpvt, double *qraux, double *work);

namespace glmcore {

const double EPS = DBL_EPSILON;
const double THRESH = 30.0, MTHRESH = -30.0, INVEPS = 1.0 / DBL_EPSILON;

// Family code: 16 * family + link, plus 256 for the quasi version of a family (same computations; glm.fit's
// warnings about fitted values at 0 or 1 are for binomial and poisson only). lm uses code 0.
// family: 0 gaussian, 1 binomial, 2 poisson, 3 Gamma, 4 inverse.gaussian, 5 negative binomial (MASS::glm.nb; theta
//         estimated by fit_negbin(); the IRLS functions take it as th)
// link:   0 identity, 1 logit, 2 probit, 3 cloglog, 4 log, 5 inverse, 6 sqrt, 7 1/mu^2, 8 cauchit
inline int fam_of(int code) { return (code & 255) >> 4; }
inline int link_of(int code) { return code & 15; }
inline bool is_quasi(int code) { return code >= 256; }

// the link functions of make.link(), with their clamps
inline double linkinv(double eta, int code) {
  switch (link_of(code)) {
  case 0: return eta;
  case 1: { double t = eta < MTHRESH ? EPS : (eta > THRESH ? INVEPS : std::exp(eta)); return t / (1.0 + t); }
  case 2: { double th = -R::qnorm(EPS, 0.0, 1.0, 1, 0); double e = std::min(std::max(eta, -th), th); return R::pnorm(e, 0.0, 1.0, 1, 0); }
  case 3: return std::max(std::min(-std::expm1(-std::exp(eta)), 1.0 - EPS), EPS);
  case 4: return std::max(std::exp(eta), EPS);
  case 5: return 1.0 / eta;
  case 6: return eta * eta;
  case 7: return 1.0 / std::sqrt(eta);
  default: { double th = -R::qcauchy(EPS, 0.0, 1.0, 1, 0); double e = std::min(std::max(eta, -th), th); return R::pcauchy(e, 0.0, 1.0, 1, 0); }
  }
}
inline double mu_eta(double eta, int code) {
  switch (link_of(code)) {
  case 0: return 1.0;
  case 1: { double op = 1.0 + std::exp(eta); return (eta > THRESH || eta < MTHRESH) ? EPS : std::exp(eta) / (op * op); }
  case 2: return std::max(R::dnorm(eta, 0.0, 1.0, 0), EPS);
  case 3: { double e = std::min(eta, 700.0); return std::max(std::exp(e) * std::exp(-std::exp(e)), EPS); }
  case 4: return std::max(std::exp(eta), EPS);
  case 5: return -1.0 / (eta * eta);
  case 6: return 2.0 * eta;
  case 7: return -1.0 / (2.0 * std::pow(eta, 1.5));
  default: return std::max(R::dcauchy(eta, 0.0, 1.0, 0), EPS);
  }
}
inline double linkfun(double mu, int code) {
  switch (link_of(code)) {
  case 0: return mu;
  case 1: return std::log(mu / (1.0 - mu));
  case 2: return R::qnorm(mu, 0.0, 1.0, 1, 0);
  case 3: return std::log(-std::log(1.0 - mu));
  case 4: return std::log(mu);
  case 5: return 1.0 / mu;
  case 6: return std::sqrt(mu);
  case 7: return 1.0 / (mu * mu);
  default: return R::qcauchy(mu, 0.0, 1.0, 1, 0);
  }
}
inline bool valid_eta(const arma::vec& eta, int code) {
  const int l = link_of(code);
  if (l == 5) { for (double e : eta) if (!std::isfinite(e) || e == 0.0) return false; }
  if (l == 6 || l == 7) { for (double e : eta) if (!std::isfinite(e) || !(e > 0.0)) return false; }
  return true;
}
// the families' variance, deviance residuals, valid means and starting values
inline double variance(double mu, int code, double th = 0.0) {
  switch (fam_of(code)) { case 0: return 1.0; case 1: return mu * (1.0 - mu); case 2: return mu; case 3: return mu * mu; case 4: return mu * mu * mu; default: return mu + mu * mu / th; }
}
inline double ylogy(double y, double mu) { return y != 0.0 ? y * std::log(y / mu) : 0.0; }
inline double dev_resid(double y, double mu, int code, double th = 0.0) {
  switch (fam_of(code)) {
  case 5: return 2.0 * (y * std::log(std::max(1.0, y) / mu) - (y + th) * std::log((y + th) / (mu + th)));
  case 0: return (y - mu) * (y - mu);
  case 1: return 2.0 * (ylogy(y, mu) + ylogy(1.0 - y, 1.0 - mu));
  case 2: return y > 0 ? 2.0 * (y * std::log(y / mu) - (y - mu)) : 2.0 * mu;
  case 3: return -2.0 * (std::log(y == 0.0 ? 1.0 : y / mu) - (y - mu) / mu);
  default: return (y - mu) * (y - mu) / (y * mu * mu);
  }
}
inline bool valid_mu(const arma::vec& mu, int code) {
  const int f = fam_of(code);
  if (f == 5) { for (double m : mu) if (!(m > 0)) return false; return true; }
  if (f == 0 || f == 4) return true;
  for (double m : mu) { if (!std::isfinite(m)) return false; if (f == 1 ? !(m > 0 && m < 1) : !(m > 0)) return false; }
  return true;
}
// family$initialize: false where R stops (outcomes outside the family's support, or no valid start for the link)
inline bool init_ok(const arma::vec& y, int code) {
  const int f = fam_of(code), l = link_of(code);
  for (double v : y) {
    if (f == 0 && ((l == 5 && v == 0.0) || (l == 4 && v <= 0.0))) return false;
    if (f == 1 && (v < 0.0 || v > 1.0)) return false;
    if ((f == 2 || f == 5) && v < 0.0) return false;
    if ((f == 3 || f == 4) && v <= 0.0) return false;
  }
  return true;
}
inline double mustart(double y, int code) {
  switch (fam_of(code)) { case 1: return (y + 0.5) / 2.0; case 2: return y + 0.1; case 5: return y + (y == 0.0) / 6.0; default: return y; }
}

// Least squares of b on the columns of A through R's own dqrls (LINPACK dqrdc2 with its limited pivoting, then
// dqrsl), as lm.fit() and glm.fit() call it through Cdqrls: a column is dropped when its norm, after the reflections
// of the columns kept before it, is below tol times its original norm. Returns the coefficients (0 for dropped
// columns) and marks kept columns.
inline arma::vec ls_inorder(const arma::mat& A, const arma::vec& b, double tol, std::vector<char>& kept, int& rank) {
  int n = A.n_rows, p = A.n_cols, ny = 1, k = 0;
  static thread_local std::vector<double> x, y, coef, rsd, qty, qraux, work; static thread_local std::vector<int> jpvt;
  x.assign(A.memptr(), A.memptr() + (std::size_t) n * p); y.assign(b.memptr(), b.memptr() + n);
  coef.assign(p, 0.0); rsd.assign(n, 0.0); qty.assign(n, 0.0); qraux.assign(p, 0.0); work.assign(2 * (std::size_t) p, 0.0);
  jpvt.resize(p); for (int j = 0; j < p; ++j) jpvt[j] = j + 1;
  F77_CALL(dqrls)(x.data(), &n, &p, y.data(), &ny, &tol, coef.data(), rsd.data(), qty.data(), &k, jpvt.data(), qraux.data(), work.data());
  kept.assign(p, 0); rank = k; arma::vec out(p, arma::fill::zeros);
  for (int j = 0; j < p; ++j) out[jpvt[j] - 1] = coef[j];
  for (int j = 0; j < k; ++j) kept[jpvt[j] - 1] = 1;
  return out;
}

struct GlmFit { arma::vec coef; std::vector<char> kept; int rank; bool converged; bool failed; int n_warn; arma::vec mu; double theta = NA_REAL; };

// glm.fit(): th is the negative binomial's theta; etastart, if given, is the starting linear predictor.
inline GlmFit fit_irls(const arma::mat& X, const arma::vec& y, int fam, double epsilon, int maxit, double th = 0.0, const arma::vec* etastart = nullptr) {
  GlmFit out; out.converged = false; out.failed = false; out.n_warn = 0; out.rank = 0;
  const arma::uword n = X.n_rows, p = X.n_cols;
  arma::vec mu(n), eta(n);
  if (!init_ok(y, fam)) { out.failed = true; return out; }
  for (arma::uword i = 0; i < n; ++i) { eta[i] = etastart ? (*etastart)[i] : linkfun(mustart(y[i], fam), fam); mu[i] = linkinv(eta[i], fam); }
  if (!(valid_mu(mu, fam) && valid_eta(eta, fam))) { out.failed = true; return out; }
  auto devsum = [&]() { long double t = 0; for (arma::uword i = 0; i < n; ++i) t += dev_resid(y[i], mu[i], fam, th); return (double) t; };   // R's sum()
  double devold = devsum();
  double tol = std::min(1e-7, epsilon / 1000.0);
  arma::vec start(p, arma::fill::zeros), coefold; bool have_old = false, boundary = false; double dev = devold;
  for (int iter = 1; iter <= maxit; ++iter) {
    std::vector<arma::uword> good; good.reserve(n);
    arma::vec me(n);
    for (arma::uword i = 0; i < n; ++i) {
      double v = variance(mu[i], fam, th); if (!std::isfinite(v) || v == 0.0) { out.failed = true; return out; }
      me[i] = mu_eta(eta[i], fam); if (me[i] != 0.0) good.push_back(i);
    }
    if (good.empty()) { out.converged = false; out.n_warn++; break; }
    arma::uvec g(good); arma::mat A = X.rows(g); arma::vec z(g.n_elem), w(g.n_elem);
    for (arma::uword r = 0; r < g.n_elem; ++r) { arma::uword i = g[r]; z[r] = eta[i] + (y[i] - mu[i]) / me[i]; w[r] = std::sqrt(me[i] * me[i] / variance(mu[i], fam, th)); }
    A.each_col() %= w; z %= w;
    start = ls_inorder(A, z, tol, out.kept, out.rank);
    if (!start.is_finite()) {      // glm.fit: "non-finite coefficients", stops with the previous iteration's coefficients
      if (!have_old) { out.failed = true; return out; }
      out.converged = false; out.n_warn += 2; out.coef = coefold; out.mu = mu; return out;
    }
    eta = la::matvec_r(X, start); for (arma::uword i = 0; i < n; ++i) mu[i] = linkinv(eta[i], fam);
    dev = devsum();
    if (!std::isfinite(dev)) {
      if (!have_old) { out.failed = true; return out; }
      int ii = 1;
      while (!std::isfinite(dev)) {
        if (ii > maxit) { out.failed = true; return out; }
        ++ii; start = (start + coefold) / 2.0; eta = la::matvec_r(X, start);
        for (arma::uword i = 0; i < n; ++i) mu[i] = linkinv(eta[i], fam);
        dev = devsum();
      }
      boundary = true;
    }
    if (!(valid_eta(eta, fam) && valid_mu(mu, fam))) {
      if (!have_old) { out.failed = true; return out; }
      int ii = 1;
      while (!(valid_eta(eta, fam) && valid_mu(mu, fam))) {
        if (ii > maxit) { out.failed = true; return out; }
        ++ii; start = (start + coefold) / 2.0; eta = la::matvec_r(X, start);
        for (arma::uword i = 0; i < n; ++i) mu[i] = linkinv(eta[i], fam);
      }
      boundary = true;
      dev = devsum();
    }
    if (std::abs(dev - devold) / (std::abs(dev) + 0.1) < epsilon) { out.converged = true; break; }
    devold = dev; coefold = start; have_old = true;
  }
  out.coef = start; out.mu = mu;
  if (!out.converged) out.n_warn++;
  if (boundary) out.n_warn++;
  double e10 = 10.0 * EPS;
  if (!is_quasi(fam) && fam_of(fam) == 1) { for (double m : mu) if (m > 1.0 - e10 || m < e10) { out.n_warn++; break; } }
  if (!is_quasi(fam) && fam_of(fam) == 2) { for (double m : mu) if (m < e10) { out.n_warn++; break; } }
  return out;
}

// MASS::glm.nb(): a Poisson glm.fit, theta.ml(), then glm.fit with negative.binomial(theta) from the previous fit's
// linear predictor alternated with theta.ml() on the previous fitted values, until the change in the log-likelihood
// and theta is small. Sums as R's sum().
namespace nbdetail {
inline double lsum(const std::vector<double>& v) { long double s = 0; for (double x : v) s += x; return (double) s; }
// The distinct outcomes: the special functions of theta + y are computed once per distinct y and per call, and the
// functions of theta alone once per call; the values and the per-observation sums are those of R's vectorized code.
struct Distinct { std::vector<double> u; std::vector<int> idx; std::vector<double> lgy1; };
inline Distinct distinct(const arma::vec& y) {
  Distinct d; d.u.assign(y.begin(), y.end()); std::sort(d.u.begin(), d.u.end()); d.u.erase(std::unique(d.u.begin(), d.u.end()), d.u.end());
  d.idx.resize(y.n_elem); for (arma::uword i = 0; i < y.n_elem; ++i) d.idx[i] = std::lower_bound(d.u.begin(), d.u.end(), y[i]) - d.u.begin();
  d.lgy1.resize(d.u.size()); for (std::size_t k = 0; k < d.u.size(); ++k) d.lgy1[k] = R::lgammafn(d.u[k] + 1);
  return d;
}
inline double loglik(double th, const arma::vec& mu, const arma::vec& y, const Distinct& D) {
  std::vector<double> lg(D.u.size()); for (std::size_t k = 0; k < D.u.size(); ++k) lg[k] = R::lgammafn(th + D.u[k]);
  const double lgt = R::lgammafn(th), tlt = th * std::log(th);
  std::vector<double> t(y.n_elem);
  for (arma::uword i = 0; i < y.n_elem; ++i) { int k = D.idx[i]; t[i] = 1.0 * (lg[k] - lgt - D.lgy1[k] + tlt + y[i] * std::log(mu[i] + (y[i] == 0)) - (th + y[i]) * std::log(th + mu[i])); }
  return lsum(t);
}
// theta.ml(y, mu, n, weights = 1, limit): returns theta; warnings counted in nw
inline double theta_ml(const arma::vec& y, const arma::vec& mu, int limit, int& nw, const Distinct& D) {
  const arma::uword n = y.n_elem; std::vector<double> t(n), dg(D.u.size()), tg(D.u.size());
  for (arma::uword i = 0; i < n; ++i) { double r = y[i] / mu[i] - 1; t[i] = 1.0 * (r * r); }
  double t0 = (double) n / lsum(t), del = 1, info = NA_REAL; const double eps = std::pow(DBL_EPSILON, 0.25); int it = 0;
  while ((++it) < limit && std::abs(del) > eps) {
    t0 = std::abs(t0);
    for (std::size_t k = 0; k < D.u.size(); ++k) { dg[k] = R::digamma(t0 + D.u[k]); tg[k] = R::trigamma(t0 + D.u[k]); }
    const double dg0 = R::digamma(t0), tg0 = R::trigamma(t0), lt0 = std::log(t0);
    for (arma::uword i = 0; i < n; ++i) t[i] = 1.0 * (dg[D.idx[i]] - dg0 + lt0 + 1 - std::log(t0 + mu[i]) - (y[i] + t0) / (mu[i] + t0));
    double sc = lsum(t);
    for (arma::uword i = 0; i < n; ++i) { double d = mu[i] + t0; t[i] = 1.0 * (-tg[D.idx[i]] + tg0 - 1 / t0 + 2 / (mu[i] + t0) - (y[i] + t0) / (d * d)); }
    info = lsum(t); del = sc / info; t0 = t0 + del;
  }
  if (t0 < 0) { t0 = 0; nw++; }
  if (it == limit) nw++;
  return t0;
}
}  // namespace nbdetail
inline GlmFit fit_negbin(const arma::mat& X, const arma::vec& y, int fam, double epsilon, int maxit) {
  const int link = link_of(fam), pois = 16 * 2 + link;
  GlmFit fit = fit_irls(X, y, pois, epsilon, maxit); int nw = fit.n_warn;
  if (fit.failed) { fit.n_warn = nw; return fit; }
  arma::vec mu = fit.mu; const nbdetail::Distinct D = nbdetail::distinct(y);
  double th = nbdetail::theta_ml(y, mu, maxit, nw, D);
  int iter = 0; const double d1 = std::sqrt(2.0 * std::max(1.0, (double) y.n_elem - fit.rank)), d2 = 1.0; double del = 1.0;
  double Lm = nbdetail::loglik(th, mu, y, D), Lm0 = Lm + 2 * d1;
  while ((++iter) <= maxit && (std::abs(Lm0 - Lm) / d1 + std::abs(del) / d2) > epsilon) {
    arma::vec eta(mu.n_elem); for (arma::uword i = 0; i < mu.n_elem; ++i) eta[i] = linkfun(mu[i], fam);
    fit = fit_irls(X, y, fam, epsilon, maxit, th, &eta); nw += fit.n_warn;
    if (fit.failed) { fit.n_warn = nw; return fit; }
    double t0 = th;
    th = nbdetail::theta_ml(y, mu, maxit, nw, D);
    mu = fit.mu; del = t0 - th; Lm0 = Lm; Lm = nbdetail::loglik(th, mu, y, D);
  }
  if (iter > maxit) nw++;
  fit.n_warn = nw; fit.theta = th;
  return fit;
}
inline GlmFit fit_glm(const arma::mat& X, const arma::vec& y, int fam, double epsilon, int maxit) {
  return fam_of(fam) == 5 ? fit_negbin(X, y, fam, epsilon, maxit) : fit_irls(X, y, fam, epsilon, maxit);
}

inline GlmFit fit_lm(const arma::mat& X, const arma::vec& y) {
  GlmFit out; out.converged = true; out.failed = false; out.n_warn = 0;
  out.coef = ls_inorder(X, y, 1e-7, out.kept, out.rank);
  return out;
}

inline GlmFit fit_any(const arma::mat& X, const arma::vec& y, int fam, bool is_lm, double epsilon, int maxit) {
  return is_lm ? fit_lm(X, y) : fit_glm(X, y, fam, epsilon, maxit);
}

// R's lm()/glm() refit on a training set fails when a factor of the formula has fewer than two levels there,
// or a held-out row has a level the training set lacks (model.frame drops unused levels).
inline bool factor_ok(const arma::imat& codes, const arma::uvec& tr, const arma::uvec& te) {
  for (arma::uword f = 0; f < codes.n_cols; ++f) {
    int L = codes.col(f).max(); if (L <= 0) continue;
    std::vector<char> present(L + 1, 0); int np = 0;
    for (arma::uword i : tr) { int c = codes(i, f); if (c > 0 && !present[c]) { present[c] = 1; ++np; } }
    if (np < 2) return false;
    for (arma::uword i : te) { int c = codes(i, f); if (c > 0 && !present[c]) return false; }
  }
  return true;
}

}  // namespace glmcore
#endif
