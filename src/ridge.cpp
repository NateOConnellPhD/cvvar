// Ridge fits of the working model, in C++.
//
// Binary outcome: ridge logistic regression with glmnet's objective,
//   (1/n) sum_i {log(1 + exp(eta_i)) - y_i eta_i} + (lambda / 2) sum_j beta_j^2,
// on covariates standardized by their mean and 1/n standard deviation, intercept unpenalized,
// constant columns given coefficient 0. Solved by Newton's method with a backtracking line search,
// warm-started along a decreasing penalty path. Coefficients are returned on the original scale.
//
// Continuous outcome: ridge least squares in closed form through the SVD.
//
// Solves, decompositions and large products are Eigen's (linalg.h).

#include "no_fma.h"
#include "linalg.h"
// [[Rcpp::depends(RcppArmadillo, RcppEigen)]]

namespace {

inline double lse0(double x) { return x > 35.0 ? x : (x < -35.0 ? std::exp(x) : std::log1p(std::exp(x))); }
inline double expit(double x) { return 1.0 / (1.0 + std::exp(-x)); }

struct Std {                       // standardization of the non-constant columns of a training matrix
  arma::uvec keep; arma::rowvec mu, sd;
};

Std standardize_info(const arma::mat& X, bool population_sd) {
  Std s; const arma::uword n = X.n_rows, p = X.n_cols;
  arma::rowvec mu = arma::mean(X, 0), sd(p);
  for (arma::uword j = 0; j < p; ++j) {
    double ss = 0.0; for (arma::uword i = 0; i < n; ++i) { double d = X(i, j) - mu[j]; ss += d * d; }
    sd[j] = std::sqrt(ss / (population_sd ? double(n) : double(n - 1)));
  }
  std::vector<arma::uword> k; for (arma::uword j = 0; j < p; ++j) if (sd[j] > 0.0 && std::isfinite(sd[j])) k.push_back(j);
  s.keep = arma::uvec(k); s.mu = mu.cols(s.keep); s.sd = sd.cols(s.keep);
  return s;
}

arma::mat apply_std(const arma::mat& X, const Std& s) {
  arma::mat Z = X.cols(s.keep); Z.each_row() -= s.mu; Z.each_row() /= s.sd; return Z;
}

// Newton's method at one penalty on standardized covariates Z. theta = (intercept, slopes), updated in place.
// One exp and one log1p per observation per iteration: exp(eta) at the accepted point is kept for the next
// iteration's probabilities and weights. The Hessian is accumulated in one pass over the rows. Converged when the
// largest coefficient change is below tol. Returns false if it did not converge.
struct NewtonWork { arma::vec eta, e, eta_new, e_new, g, step, th_new; arma::mat H; std::vector<double> Hp; };

inline double obj_from(const arma::vec& eta, arma::vec& e, const arma::vec& y, const arma::vec& theta, double lambda) {
  const arma::uword n = y.n_elem, q = theta.n_elem - 1; double f = 0.0;
  for (arma::uword i = 0; i < n; ++i) {
    double ei = std::exp(std::min(eta[i], 700.0)); e[i] = ei;
    f += (eta[i] > 35.0 ? eta[i] : std::log1p(ei)) - y[i] * eta[i];
  }
  double pen = 0.0; for (arma::uword k = 1; k <= q; ++k) pen += theta[k] * theta[k];
  return f / double(n) + 0.5 * lambda * pen;
}

// Z is n x q; the work is done on its transpose so that each row is contiguous in memory.
// Four rows at a time: four independent sums, each in the order of a single row's.
inline void eta_from(const arma::mat& Zt, const arma::vec& theta, arma::vec& eta) {
  const arma::uword q = Zt.n_rows, n = Zt.n_cols; const double* zp = Zt.memptr(); const double* th = theta.memptr(); arma::uword i = 0;
  for (; i + 3 < n; i += 4) {
    const double *z0 = zp + i * q, *z1 = z0 + q, *z2 = z1 + q, *z3 = z2 + q; double s0 = th[0], s1 = th[0], s2 = th[0], s3 = th[0];
    for (arma::uword a = 0; a < q; ++a) { const double t = th[1 + a]; s0 += z0[a] * t; s1 += z1[a] * t; s2 += z2[a] * t; s3 += z3[a] * t; }
    eta[i] = s0; eta[i + 1] = s1; eta[i + 2] = s2; eta[i + 3] = s3;
  }
  for (; i < n; ++i) { const double* zi = zp + i * q; double s = th[0]; for (arma::uword a = 0; a < q; ++a) s += zi[a] * th[1 + a]; eta[i] = s; }
}

// With more columns than rows, the Newton step is solved in the rows' space instead (dual_step below): the same step,
// at a cost of O(n^3 + n q) per iteration rather than O(n q^2 + q^3), from the Gram matrix K = Z Z' of the rows,
// computed once per training matrix by the caller and passed in.
bool dual_step(const arma::mat& Zt, const arma::mat& K, const arma::vec& y, const arma::vec& e, const arma::vec& eta,
               const arma::vec& theta, double lambda, arma::vec& g, arma::vec& step);

bool newton_logit_t(const arma::mat& Zt, const arma::vec& y, double lambda, arma::vec& theta, int maxit = 100, double tol = 1e-8,
                    const arma::mat* K = nullptr) {
  const arma::uword q = Zt.n_rows, n = Zt.n_cols, d = q + 1; const double dn = double(n);
  static thread_local NewtonWork W;
  W.eta.set_size(n); W.e.set_size(n); W.eta_new.set_size(n); W.e_new.set_size(n); W.g.set_size(d);
  eta_from(Zt, theta, W.eta);
  double f = obj_from(W.eta, W.e, y, theta, lambda);
  const bool dual = K != nullptr && K->n_rows == n && q > n;
  if (!dual) W.H.set_size(d, d);
  std::vector<double> zw(d), zw2(d);
  W.Hp.resize(d * (d + 1) / 2);
  for (int it = 0; it < maxit; ++it) {
    if (dual) {
      if (!dual_step(Zt, *K, y, W.e, W.eta, theta, lambda, W.g, W.step)) return false;
    } else {
    W.g.zeros(); double* Hp = W.Hp.data(); std::fill(W.Hp.begin(), W.Hp.end(), 0.0); double* g = W.g.memptr(); const double* zp = Zt.memptr();
    // lower triangle packed by rows: H(r, c), c <= r, at Hp[r (r + 1) / 2 + c]. Each entry is summed over the
    // observations in order; observations are taken two at a time (each entry gets observation i's term, then
    // observation i + 1's) and entries two at a time, which leaves every sum's order unchanged.
    auto weights = [&](arma::uword i, double* zwi) {
      const double* zi = zp + i * q;
      double ei = W.e[i], pi = std::isinf(ei) ? 1.0 : ei / (1.0 + ei), wi = std::max(pi * (1.0 - pi), 1e-12), ri = y[i] - pi;
      zwi[0] = wi; g[0] -= ri;
      for (arma::uword a = 0; a < q; ++a) { zwi[1 + a] = wi * zi[a]; g[1 + a] -= ri * zi[a]; }
    };
    arma::uword i = 0;
    for (; i + 1 < n; i += 2) {
      weights(i, zw.data()); weights(i + 1, zw2.data());
      const double* za = zp + i * q; const double* zb = za + q; const double* wa = zw.data(); const double* wb = zw2.data();
      Hp[0] += wa[0]; Hp[0] += wb[0];
      for (arma::uword r = 1; r < d; ++r) {
        const double ra = za[r - 1], rb = zb[r - 1]; double* __restrict Hr = Hp + r * (r + 1) / 2; arma::uword c = 0;
        for (; c + 1 <= r; c += 2) { double h0 = Hr[c], h1 = Hr[c + 1]; h0 += wa[c] * ra; h1 += wa[c + 1] * ra; h0 += wb[c] * rb; h1 += wb[c + 1] * rb; Hr[c] = h0; Hr[c + 1] = h1; }
        if (c <= r) { double h0 = Hr[c]; h0 += wa[c] * ra; h0 += wb[c] * rb; Hr[c] = h0; }
      }
    }
    for (; i < n; ++i) {
      weights(i, zw.data()); const double* za = zp + i * q; const double* wa = zw.data();
      Hp[0] += wa[0];
      for (arma::uword r = 1; r < d; ++r) { const double ra = za[r - 1]; double* Hr = Hp + r * (r + 1) / 2; for (arma::uword c = 0; c <= r; ++c) Hr[c] += wa[c] * ra; }
    }
    for (arma::uword r = 0; r < d; ++r) for (arma::uword c = 0; c <= r; ++c) W.H(r, c) = Hp[r * (r + 1) / 2 + c];
    W.g /= dn; for (arma::uword c = 0; c < d; ++c) for (arma::uword r = c; r < d; ++r) W.H(r, c) /= dn;
    for (arma::uword a = 1; a <= q; ++a) { W.g[a] += lambda * theta[a]; W.H(a, a) += lambda; }
    for (arma::uword c = 0; c < d; ++c) for (arma::uword r = c + 1; r < d; ++r) W.H(c, r) = W.H(r, c);
    if (!la::sym_solve(W.H, -W.g, W.step)) return false;
    }
    if (arma::abs(W.step).max() < tol) { theta += W.step; return true; }     // converged: the last Newton step is taken whole
    double slope = arma::dot(W.g, W.step), t = 1.0, fnew = f, slack = 1e-12 * (1.0 + std::abs(f));
    for (int ls = 0; ls < 40; ++ls) {
      W.th_new = theta + t * W.step; eta_from(Zt, W.th_new, W.eta_new);
      fnew = obj_from(W.eta_new, W.e_new, y, W.th_new, lambda);
      if (fnew <= f + 1e-4 * t * slope + slack || !std::isfinite(slope)) break;
      t *= 0.5;
    }
    double change = t * arma::abs(W.step).max();
    theta = W.th_new; W.eta.swap(W.eta_new); W.e.swap(W.e_new); double df = f - fnew; f = fnew;
    if (change < tol || std::abs(df) < 1e-15 * (1.0 + std::abs(f))) return true;
  }
  return false;
}
inline bool newton_logit(const arma::mat& Z, const arma::vec& y, double lambda, arma::vec& theta) { arma::mat Zt = Z.t(); return newton_logit_t(Zt, y, lambda, theta); }

// The Newton step from the rows' side. Gradient g = (g0, g_b) with g0 = -sum(r) / n, g_b = -Z' r / n + lambda b
// (r = y - p), and Hessian blocks c = sum(w) / n, h = Z' w / n, A = Z' W Z / n + lambda I. By Woodbury,
// A^-1 v = (v - Z' M^-1 Z v) / lambda with M = K + n lambda W^-1 (n x n, positive definite), so the step
// (d0, d_b) solving H step = -g is d0 = (-g0 + h' A^-1 g_b) / (c - h' A^-1 h), d_b = -(A^-1 g_b + d0 A^-1 h).
// Z v for v = g_b and v = h comes from K: Z h = K w / n and Z g_b = -K r / n + lambda (eta - b0).
bool dual_step(const arma::mat& Zt, const arma::mat& K, const arma::vec& y, const arma::vec& e, const arma::vec& eta,
               const arma::vec& theta, double lambda, arma::vec& g, arma::vec& step) {
  const arma::uword q = Zt.n_rows, n = Zt.n_cols; const double dn = double(n);
  arma::vec r(n), w(n);
  for (arma::uword i = 0; i < n; ++i) {
    double ei = e[i], pi = std::isinf(ei) ? 1.0 : ei / (1.0 + ei);
    w[i] = std::max(pi * (1.0 - pi), 1e-12); r[i] = y[i] - pi;
  }
  const arma::vec beta = theta.tail(q);
  const arma::vec gb = -la::mv(Zt, r) / dn + lambda * beta, h = la::mv(Zt, w) / dn;
  const double g0 = -arma::accu(r) / dn, c = arma::accu(w) / dn;
  // M = K + n lambda W^-1 factored by Cholesky, and both right-hand sides solved with the factor
  static thread_local Eigen::MatrixXd M, sol; static thread_local Eigen::LLT<Eigen::MatrixXd> llt;
  M = la::cm(K); for (arma::uword i = 0; i < n; ++i) M(i, i) += (dn * lambda) / w[i];
  const arma::vec Zh = la::mv(K, w) / dn, Zg = -la::mv(K, r) / dn + lambda * (eta - theta[0]);
  sol.resize(n, 2); sol.col(0) = la::cv(Zg); sol.col(1) = la::cv(Zh);
  llt.compute(M); if (llt.info() != Eigen::Success) return false;
  llt.solveInPlace(sol);
  if (!sol.allFinite()) return false;
  const arma::vec m1(sol.col(0).data(), n), m2(sol.col(1).data(), n);
  // h' A^-1 g_b and h' A^-1 h, using h' Z' m = (Z h)' m
  const double hAg = (arma::dot(h, gb) - arma::dot(Zh, m1)) / lambda, hAh = (arma::dot(h, h) - arma::dot(Zh, m2)) / lambda;
  const double den = c - hAh;
  if (!(den > 0) || !std::isfinite(den)) return false;
  const double d0 = (-g0 + hAg) / den;
  const arma::vec db = -((gb + d0 * h) - la::mv(Zt, arma::vec(m1 + d0 * m2))) / lambda;
  g.set_size(q + 1); g[0] = g0; g.tail(q) = gb;
  step.set_size(q + 1); step[0] = d0; step.tail(q) = db;
  return std::isfinite(d0) && db.is_finite();
}

// Start for the next penalty of a path: the last two solutions extrapolated linearly (the penalties are geometric, so
// this follows the path to second order), unless that has a higher objective at the new penalty than the last
// solution. Only the start of Newton's method changes; the solution it converges to does not.
void path_start(const arma::mat& Zt, const arma::vec& y, double lambda, const arma::vec& prev, arma::vec& theta) {
  if (prev.n_elem != theta.n_elem) return;
  static thread_local arma::vec ex, eta, e;
  const arma::uword n = Zt.n_cols; eta.set_size(n); e.set_size(n);
  ex = 2.0 * theta - prev;
  eta_from(Zt, ex, eta); const double fx = obj_from(eta, e, y, ex, lambda);
  eta_from(Zt, theta, eta); const double f0 = obj_from(eta, e, y, theta, lambda);
  if (std::isfinite(fx) && fx < f0) theta = ex;
}

// The Gram matrix of the training rows when the dual step pays (more columns than rows), else empty
arma::mat gram_if_wide(const arma::mat& Zt) { return Zt.n_rows > Zt.n_cols ? la::gram_t(Zt) : arma::mat(); }
inline const arma::mat* gram_ptr(const arma::mat& K) { return K.n_elem ? &K : nullptr; }

// Coefficients on the original scale from standardized ones.
arma::vec to_original(const arma::vec& theta_std, const Std& s, arma::uword p) {
  arma::vec out(p + 1, arma::fill::zeros); arma::uword q = s.keep.n_elem; double a = theta_std[0];
  for (arma::uword k = 0; k < q; ++k) { double b = theta_std[1 + k] / s.sd[k]; out[1 + s.keep[k]] = b; a -= s.mu[k] * b; }
  out[0] = a; return out;
}

int min_class(const arma::vec& y) { arma::uword n1 = arma::accu(y); return int(std::min<arma::uword>(n1, y.n_elem - n1)); }

}  // namespace

// Ridge logistic path on one dataset: coefficients (original scale) at each penalty, in the order given
// (which should be decreasing), warm-started from the previous penalty. Columns of the result are penalties.
// [[Rcpp::export(.ridge_logit_path)]]
Rcpp::List ridge_logit_path(const arma::mat& X, const arma::vec& y, const arma::vec& lambda) {
  const arma::uword p = X.n_cols, L = lambda.n_elem; Std s = standardize_info(X, true); arma::mat Z = apply_std(X, s);
  const arma::uword q = Z.n_cols; arma::vec theta(q + 1, arma::fill::zeros); arma::mat Zt = Z.t();
  double ybar = arma::mean(y); theta[0] = std::log(ybar / (1.0 - ybar));
  arma::mat coef(p + 1, L); Rcpp::LogicalVector conv(L); arma::vec dev(L);
  double nulldev = 0.0; for (arma::uword i = 0; i < y.n_elem; ++i) nulldev += -2.0 * (y[i] * std::log(ybar) + (1 - y[i]) * std::log(1 - ybar));
  const arma::mat K = gram_if_wide(Zt); arma::vec prev, last;
  for (arma::uword l = 0; l < L; ++l) {
    if (l >= 2) path_start(Zt, y, lambda[l], prev, theta);
    conv[l] = newton_logit_t(Zt, y, lambda[l], theta, 100, 1e-8, gram_ptr(K));
    prev = last; last = theta;
    coef.col(l) = to_original(theta, s, p);
    arma::vec eta = theta[0] + la::mv(Z, arma::vec(theta.tail(q))); double d = 0.0;
    for (arma::uword i = 0; i < y.n_elem; ++i) d += 2.0 * (lse0(eta[i]) - y[i] * eta[i]);
    dev[l] = 1.0 - d / nulldev;
  }
  return Rcpp::List::create(Rcpp::Named("coef") = coef, Rcpp::Named("converged") = conv, Rcpp::Named("dev_ratio") = dev);
}

// glmnet's default penalty sequence for alpha = 0 and the deviance-ratio rules that end its path:
// lambda_max = max_j |z_j'(y - ybar)| / n / 0.001 on standardized columns, nlam values down to ratio lmr,
// path stopped after at least 5 penalties when the deviance ratio gains less than fdev or exceeds devmax.
// [[Rcpp::export(.ridge_logit_glmnet_path)]]
Rcpp::List ridge_logit_glmnet_path(const arma::mat& X, const arma::vec& y, int nlam = 100, double lmr = 1e-4,
                                   double fdev = 1e-5, double devmax = 0.999) {
  Std s = standardize_info(X, true); arma::mat Z = apply_std(X, s); const arma::uword n = y.n_elem, q = Z.n_cols, p = X.n_cols;
  double ybar = arma::mean(y); arma::vec r = y - ybar;
  double lmax = q > 0 ? arma::abs(la::tmv(Z, r)).max() / double(n) / 1e-3 : 1.0;
  arma::vec lam(nlam); for (int l = 0; l < nlam; ++l) lam[l] = lmax * std::pow(lmr, double(l) / double(nlam - 1));
  arma::vec theta(q + 1, arma::fill::zeros); theta[0] = std::log(ybar / (1.0 - ybar)); arma::mat Zt = Z.t();
  double nulldev = 0.0; for (arma::uword i = 0; i < n; ++i) nulldev += -2.0 * (y[i] * std::log(ybar) + (1 - y[i]) * std::log(1 - ybar));
  std::vector<double> dr; arma::mat coef(p + 1, nlam); int m = 0; bool ok = true;
  const arma::mat K = gram_if_wide(Zt); arma::vec prev, last;
  for (int l = 0; l < nlam; ++l) {
    if (l >= 2) path_start(Zt, y, lam[l], prev, theta);
    ok = newton_logit_t(Zt, y, lam[l], theta, 100, 1e-8, gram_ptr(K)) && ok;
    prev = last; last = theta;
    coef.col(l) = to_original(theta, s, p);
    arma::vec eta = theta[0] + la::mv(Z, arma::vec(theta.tail(q))); double d = 0.0;
    for (arma::uword i = 0; i < n; ++i) d += 2.0 * (lse0(eta[i]) - y[i] * eta[i]);
    dr.push_back(1.0 - d / nulldev); m = l + 1;
    if (m >= 5) { if (dr[l] - dr[l - 1] < fdev || dr[l] > devmax) break; }   // glmnet lognet: absolute gain
  }
  return Rcpp::List::create(Rcpp::Named("lambda") = lam.head(m), Rcpp::Named("coef") = coef.cols(0, m - 1), Rcpp::Named("ok") = ok);
}

// Mean squared error (y - p)^2 over all observations of K-fold CV, at every penalty of a path, for each repetition.
// foldid: n x nrep matrix of fold labels 1..K. Rows of the result are repetitions; a repetition in which some
// training set has fewer than 2 of either class is NA (glmnet refuses such a fit).
// [[Rcpp::export(.ridge_logit_cv_path)]]
arma::mat ridge_logit_cv_path(const arma::mat& X, const arma::vec& y, const arma::vec& lambda, const arma::imat& foldid) {
  const arma::uword n = y.n_elem, L = lambda.n_elem, nrep = foldid.n_cols;
  arma::mat out(nrep, L, arma::fill::value(arma::datum::nan));
  for (arma::uword r = 0; r < nrep; ++r) {
    int K = foldid.col(r).max(); arma::rowvec sse(L, arma::fill::zeros); bool ok = true;
    for (int k = 1; k <= K && ok; ++k) {
      arma::uvec te = arma::find(foldid.col(r) == k), tr = arma::find(foldid.col(r) != k);
      if (te.n_elem == 0) continue;
      arma::mat Xtr = X.rows(tr), Xte = X.rows(te); arma::vec ytr = y.elem(tr), yte = y.elem(te);
      if (min_class(ytr) < 2) { ok = false; break; }
      Std s = standardize_info(Xtr, true); arma::mat Zt = apply_std(Xtr, s).t(), Zte = apply_std(Xte, s);
      const arma::uword q = Zt.n_rows; arma::vec theta(q + 1, arma::fill::zeros); double yb = arma::mean(ytr); theta[0] = std::log(yb / (1 - yb));
      const arma::mat Kg = gram_if_wide(Zt); arma::vec prev, last;
      for (arma::uword l = 0; l < L; ++l) {
        if (l >= 2) path_start(Zt, ytr, lambda[l], prev, theta);
        newton_logit_t(Zt, ytr, lambda[l], theta, 100, 1e-8, gram_ptr(Kg));
        prev = last; last = theta;
        arma::vec eta = theta[0] + la::mv(Zte, arma::vec(theta.tail(q)));
        for (arma::uword i = 0; i < te.n_elem; ++i) { double e = yte[i] - expit(eta[i]); sse[l] += e * e; }
      }
    }
    if (ok) out.row(r) = sse / double(n);
  }
  return out;
}

// The calibration's CV Brier score of ridge at one penalty, for one synthetic (or the observed) dataset,
// at every slope factor: outcome j is 1{U < expit(a_j + s_j * xb)}. NA where a class has fewer than 3
// observations, or a training set fewer than 2 of a class, or a fold's fit fails.
// [[Rcpp::export(.ridge_cal_brier)]]
Rcpp::NumericVector ridge_cal_brier(const arma::mat& X, const arma::vec& U, const arma::vec& xb, const arma::vec& a,
                                    const arma::vec& s, const arma::ivec& foldid, double lambda, int min_count = 3) {
  const arma::uword n = U.n_elem, J = s.n_elem; Rcpp::NumericVector out(J, NA_REAL);
  int K = foldid.max();
  std::vector<arma::uvec> te(K), tr(K); std::vector<Std> st(K); std::vector<arma::mat> Z(K), Zte(K), G(K);
  for (int k = 1; k <= K; ++k) {
    te[k - 1] = arma::find(foldid == k); tr[k - 1] = arma::find(foldid != k);
    st[k - 1] = standardize_info(X.rows(tr[k - 1]), true);
    Z[k - 1] = apply_std(X.rows(tr[k - 1]), st[k - 1]).t(); Zte[k - 1] = apply_std(X.rows(te[k - 1]), st[k - 1]);
    G[k - 1] = gram_if_wide(Z[k - 1]);
  }
  // warm starts: each fold's fit starts from its solution at the previous slope factor (the outcomes share their
  // uniforms across slope factors, so the solutions are close). A fold whose training outcomes are those of its last
  // fit keeps that fit (Newton's method would stop at its first step, below tolerance) and its held-out predictions.
  std::vector<arma::vec> warm(K), ylast(K), etalast(K);
  for (arma::uword j = 0; j < J; ++j) {
    if (!std::isfinite(a[j])) continue;
    arma::vec yy(n); for (arma::uword i = 0; i < n; ++i) yy[i] = U[i] < expit(a[j] + s[j] * xb[i]) ? 1.0 : 0.0;
    if (min_class(yy) < min_count) continue;
    double sse = 0.0; bool ok = true;
    for (int k = 0; k < K && ok; ++k) {
      if (te[k].n_elem == 0) continue;
      arma::vec ytr = yy.elem(tr[k]);
      if (min_class(ytr) < 2 || Z[k].n_rows == 0) { ok = false; break; }
      const arma::uword q = Z[k].n_rows;
      if (!(warm[k].n_elem == q + 1 && arma::approx_equal(ytr, ylast[k], "absdiff", 0.0))) {
        arma::vec theta;
        if (warm[k].n_elem == q + 1) theta = warm[k]; else { theta.zeros(q + 1); double yb = arma::mean(ytr); theta[0] = std::log(yb / (1 - yb)); }
        if (!newton_logit_t(Z[k], ytr, lambda, theta, 100, 1e-8, gram_ptr(G[k]))) { ok = false; break; }
        warm[k] = theta; ylast[k] = ytr; etalast[k] = theta[0] + la::mv(Zte[k], arma::vec(theta.tail(q)));
      }
      const arma::vec& eta = etalast[k];
      for (arma::uword i = 0; i < te[k].n_elem; ++i) { double e = yy[te[k][i]] - expit(eta[i]); sse += e * e; }
    }
    if (ok) out[j] = sse / double(n);
  }
  return out;
}

// Ridge least squares, covariates standardized per training set (sd with n - 1),
// SVD closed form, penalty chosen by squared error over the CV folds in `foldid` (n x nrep, labels 1..K)
// on `nlam` penalties dmax2 * 10^seq(3, -5); error variance RSS / (n - 1 - df).
// [[Rcpp::export(.ridge_ls_cv)]]
Rcpp::List ridge_ls_cv(const arma::mat& X, const arma::vec& y, const arma::imat& foldid, int nlam = 100) {
  const arma::uword n = y.n_elem, p = X.n_cols, nrep = foldid.n_cols;
  Std sa = standardize_info(X, false); arma::mat Z = apply_std(X, sa);
  arma::mat Ua, Va; arma::vec da;
  if (Z.n_cols == 0 || !la::svd_thin(Z, Ua, da, Va)) return Rcpp::List::create(Rcpp::Named("ok") = false);
  double dmax2 = da.max() * da.max();
  if (!std::isfinite(dmax2) || dmax2 <= 0) return Rcpp::List::create(Rcpp::Named("ok") = false);
  arma::vec lam(nlam); for (int l = 0; l < nlam; ++l) lam[l] = dmax2 * std::pow(10.0, 3.0 - 8.0 * double(l) / double(nlam - 1));
  arma::mat sse(nrep, nlam, arma::fill::zeros);
  for (arma::uword r = 0; r < nrep; ++r) {
    int K = foldid.col(r).max();
    for (int k = 1; k <= K; ++k) {
      arma::uvec te = arma::find(foldid.col(r) == k), tr = arma::find(foldid.col(r) != k);
      if (te.n_elem == 0) continue;
      arma::mat Xtr = X.rows(tr), Xte = X.rows(te);
      // per-training-set standardization of the columns kept on the full data (constant ones get sd 1)
      arma::mat A = Xtr.cols(sa.keep), B = Xte.cols(sa.keep); arma::rowvec mu = arma::mean(A, 0), sd = arma::stddev(A, 0, 0);
      for (arma::uword j = 0; j < sd.n_elem; ++j) if (!(sd[j] > 0) || !std::isfinite(sd[j])) sd[j] = 1.0;
      A.each_row() -= mu; A.each_row() /= sd; B.each_row() -= mu; B.each_row() /= sd;
      double yb = arma::mean(y.elem(tr)); arma::mat U1, V1; arma::vec d1;
      if (!la::svd_thin(A, U1, d1, V1)) continue;
      arma::uvec kd = arma::find(d1 > 1e-10 * d1.max()); arma::vec d = d1.elem(kd); arma::mat U = U1.cols(kd), V = V1.cols(kd);
      arma::vec Av = la::tmv(U, arma::vec(y.elem(tr) - yb)); arma::mat BV = la::mm(B, V); arma::vec yte = y.elem(te);
      for (int l = 0; l < nlam; ++l) {
        arma::vec f = Av % d / (d % d + lam[l]); arma::vec pred = yb + la::mv(BV, f);
        sse(r, l) += arma::accu(arma::square(yte - pred));
      }
    }
  }
  arma::rowvec cvm = arma::mean(sse, 0) / double(n); arma::uword j = cvm.index_min(); double lj = lam[j];
  arma::uvec kd = arma::find(da > 1e-10 * da.max()); arma::vec d = da.elem(kd); arma::mat U = Ua.cols(kd), V = Va.cols(kd);
  arma::vec bstd = la::mv(V, arma::vec(la::tmv(U, arma::vec(y - arma::mean(y))) % d / (d % d + lj))); double dfj = arma::accu((d % d) / (d % d + lj));
  arma::vec b = bstd / sa.sd.t(); double b0 = arma::mean(y) - arma::dot(sa.mu.t(), b);
  arma::vec res = y - b0 - la::mv(arma::mat(X.cols(sa.keep)), b); double sig = std::sqrt(arma::accu(arma::square(res)) / std::max(double(n) - 1.0 - dfj, 1.0));
  arma::vec beta(p, arma::fill::zeros); beta.elem(sa.keep) = b;
  return Rcpp::List::create(Rcpp::Named("ok") = true, Rcpp::Named("beta0") = b0, Rcpp::Named("beta") = beta, Rcpp::Named("sigma") = sig,
                            Rcpp::Named("lambda") = lj, Rcpp::Named("df") = dfj, Rcpp::Named("j") = int(j) + 1, Rcpp::Named("cv_mse") = cvm[j]);
}
