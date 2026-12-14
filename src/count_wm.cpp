// The count working model (theory chat, December 8), in C++.
//
// Ridge Poisson regression with glmnet's objective,
//   (1/n) sum_i {exp(eta_i) - y_i eta_i} + (lambda / 2) sum_j beta_j^2,
// on covariates standardized by their mean and 1/n standard deviation, intercept unpenalized, constant columns given
// coefficient 0; Newton's method with a backtracking line search, warm-started along decreasing penalties.
// The outcome given x is negative binomial with mean mu_s(x) = exp(a_s + s x'b) and variance mu + phi_s mu^2, where
// a_s keeps the mean of y and phi_s the variance of y over the observed rows; s is chosen so that ridge's 10-fold CV
// Poisson deviance on synthetic data matches the observed one.

#include "no_fma.h"
#include "linalg.h"
#include <Rmath.h>
// [[Rcpp::depends(RcppArmadillo, RcppEigen)]]

namespace {

struct Std { arma::uvec keep; arma::rowvec mu, sd; };
Std standardize_info(const arma::mat& X) {
  Std s; const arma::uword n = X.n_rows, p = X.n_cols; arma::rowvec mu = arma::mean(X, 0), sd(p);
  for (arma::uword j = 0; j < p; ++j) { double ss = 0; for (arma::uword i = 0; i < n; ++i) { double d = X(i, j) - mu[j]; ss += d * d; } sd[j] = std::sqrt(ss / double(n)); }
  std::vector<arma::uword> k; for (arma::uword j = 0; j < p; ++j) if (sd[j] > 0.0 && std::isfinite(sd[j])) k.push_back(j);
  s.keep = arma::uvec(k); s.mu = mu.cols(s.keep); s.sd = sd.cols(s.keep); return s;
}
arma::mat apply_std(const arma::mat& X, const Std& s) { arma::mat Z = X.cols(s.keep); Z.each_row() -= s.mu; Z.each_row() /= s.sd; return Z; }
arma::vec to_original(const arma::vec& th, const Std& s, arma::uword p) {
  arma::vec out(p + 1, arma::fill::zeros); double a = th[0];
  for (arma::uword k = 0; k < s.keep.n_elem; ++k) { double b = th[1 + k] / s.sd[k]; out[1 + s.keep[k]] = b; a -= s.mu[k] * b; }
  out[0] = a; return out;
}
inline double ex(double e) { return std::exp(std::min(e, 700.0)); }
inline double dev1(double y, double mu) { return 2.0 * ((y > 0 ? y * std::log(y / mu) : 0.0) - (y - mu)); }

// Four rows at a time: four independent sums, each in the order of a single row's.
inline void eta_from(const arma::mat& Zt, const arma::vec& th, arma::vec& eta) {
  const arma::uword q = Zt.n_rows, n = Zt.n_cols; const double* zp = Zt.memptr(); arma::uword i = 0;
  for (; i + 3 < n; i += 4) {
    const double *z0 = zp + i * q, *z1 = z0 + q, *z2 = z1 + q, *z3 = z2 + q; double s0 = th[0], s1 = th[0], s2 = th[0], s3 = th[0];
    for (arma::uword a = 0; a < q; ++a) { const double t = th[1 + a]; s0 += z0[a] * t; s1 += z1[a] * t; s2 += z2[a] * t; s3 += z3[a] * t; }
    eta[i] = s0; eta[i + 1] = s1; eta[i + 2] = s2; eta[i + 3] = s3;
  }
  for (; i < n; ++i) { const double* zi = zp + i * q; double s = th[0]; for (arma::uword a = 0; a < q; ++a) s += zi[a] * th[1 + a]; eta[i] = s; }
}
inline double obj(const arma::vec& eta, arma::vec& mu, const arma::vec& y, const arma::vec& th, double lambda) {
  const arma::uword n = y.n_elem; double f = 0;
  for (arma::uword i = 0; i < n; ++i) { mu[i] = ex(eta[i]); f += mu[i] - y[i] * eta[i]; }
  double pen = 0; for (arma::uword k = 1; k < th.n_elem; ++k) pen += th[k] * th[k];
  return f / double(n) + 0.5 * lambda * pen;
}

// Newton's method at one penalty on the transposed standardized design Zt (q x n); theta updated in place.
bool newton_pois(const arma::mat& Zt, const arma::vec& y, double lambda, arma::vec& th, int maxit = 100, double tol = 1e-8) {
  const arma::uword q = Zt.n_rows, n = Zt.n_cols, d = q + 1; const double dn = double(n);
  arma::vec eta(n), mu(n), eta2(n), mu2(n), g(d), step, th2; arma::mat H(d, d);
  eta_from(Zt, th, eta); double f = obj(eta, mu, y, th, lambda); std::vector<double> zw(d), zw2(d), Hpk(d * (d + 1) / 2);
  for (int it = 0; it < maxit; ++it) {
    // the Hessian's lower triangle packed by rows, two observations and two entries at a time (each entry still
    // summed over the observations in order)
    g.zeros(); std::fill(Hpk.begin(), Hpk.end(), 0.0); double* Hp = Hpk.data(); const double* zp = Zt.memptr();
    auto weights = [&](arma::uword i, double* zwi) {
      const double* zi = zp + i * q; double w = std::max(mu[i], 1e-300), r = mu[i] - y[i];
      zwi[0] = w; g[0] += r; for (arma::uword a = 0; a < q; ++a) { zwi[1 + a] = w * zi[a]; g[1 + a] += r * zi[a]; }
    };
    arma::uword i = 0;
    for (; i + 1 < n; i += 2) {
      weights(i, zw.data()); weights(i + 1, zw2.data());
      const double* za = zp + i * q; const double* zb = za + q; const double* wa = zw.data(); const double* wb = zw2.data();
      Hp[0] += wa[0]; Hp[0] += wb[0];
      for (arma::uword rr = 1; rr < d; ++rr) {
        const double ra = za[rr - 1], rb = zb[rr - 1]; double* __restrict Hr = Hp + rr * (rr + 1) / 2; arma::uword c = 0;
        for (; c + 1 <= rr; c += 2) { double h0 = Hr[c], h1 = Hr[c + 1]; h0 += wa[c] * ra; h1 += wa[c + 1] * ra; h0 += wb[c] * rb; h1 += wb[c + 1] * rb; Hr[c] = h0; Hr[c + 1] = h1; }
        if (c <= rr) { double h0 = Hr[c]; h0 += wa[c] * ra; h0 += wb[c] * rb; Hr[c] = h0; }
      }
    }
    for (; i < n; ++i) {
      weights(i, zw.data()); const double* za = zp + i * q; const double* wa = zw.data();
      Hp[0] += wa[0];
      for (arma::uword rr = 1; rr < d; ++rr) { const double ra = za[rr - 1]; double* Hr = Hp + rr * (rr + 1) / 2; for (arma::uword c = 0; c <= rr; ++c) Hr[c] += wa[c] * ra; }
    }
    for (arma::uword rr = 0; rr < d; ++rr) for (arma::uword c = 0; c <= rr; ++c) H(rr, c) = Hp[rr * (rr + 1) / 2 + c] / dn;
    g /= dn;
    for (arma::uword a = 1; a <= q; ++a) { g[a] += lambda * th[a]; H(a, a) += lambda; }
    for (arma::uword c = 0; c < d; ++c) for (arma::uword rr = c + 1; rr < d; ++rr) H(c, rr) = H(rr, c);
    if (!la::sym_solve(H, -g, step)) return false;
    if (arma::abs(step).max() < tol) { th += step; return true; }
    double slope = arma::dot(g, step), t = 1.0, fn = f, slack = 1e-12 * (1.0 + std::abs(f));
    for (int ls = 0; ls < 40; ++ls) {
      th2 = th + t * step; eta_from(Zt, th2, eta2); fn = obj(eta2, mu2, y, th2, lambda);
      if (fn <= f + 1e-4 * t * slope + slack || !std::isfinite(slope)) break;
      t *= 0.5;
    }
    double change = t * arma::abs(step).max(); th = th2; eta.swap(eta2); mu.swap(mu2); double df = f - fn; f = fn;
    if (change < tol || std::abs(df) < 1e-15 * (1.0 + std::abs(f))) return true;
  }
  return false;
}
arma::vec start_theta(arma::uword q, double ybar) { arma::vec th(q + 1, arma::fill::zeros); th[0] = std::log(ybar); return th; }

// a_s, var(mu_s) and mean(mu_s^2) over the observed linear predictors l (R's var: divisor n - 1)
struct AtS { double a, varmu, m2; };
AtS at_s(const arma::vec& l, double ybar, double s) {
  const arma::uword n = l.n_elem; long double se = 0; for (double v : l) se += std::exp(s * v);
  double a = std::log(ybar) - std::log((double) (se / n));
  std::vector<double> mu(n); long double sm = 0, s2 = 0; for (arma::uword i = 0; i < n; ++i) { mu[i] = std::exp(a + s * l[i]); sm += mu[i]; s2 += (long double) mu[i] * mu[i]; }
  double mbar = (double) (sm / n); long double ss = 0; for (double m : mu) ss += (m - mbar) * (m - mbar);
  return AtS{a, (double) (ss / (n - 1)), (double) (s2 / n)};
}

}  // namespace

// glmnet's default ridge path for family = "poisson" with lambda.min.ratio = 1e-4 (the long path of g4_ridge):
// lambda_max = max_j |z_j'(y - ybar)| / n / 0.001 on standardized columns, nlam values; the path ends after at least
// 5 penalties when the deviance ratio gains less than fdev or exceeds devmax. Coefficients on the original scale.
// [[Rcpp::export(.ridge_pois_path)]]
Rcpp::List ridge_pois_path(const arma::mat& X, const arma::vec& y, int nlam = 100, double lmr = 1e-4, double fdev = 1e-5, double devmax = 0.999) {
  Std s = standardize_info(X); arma::mat Z = apply_std(X, s); const arma::uword n = y.n_elem, q = Z.n_cols, p = X.n_cols;
  double ybar = arma::mean(y);
  if (!(ybar > 0)) return Rcpp::List::create(Rcpp::Named("ok") = false);
  double lmax = q > 0 ? arma::abs(la::tmv(Z, arma::vec(y - ybar))).max() / double(n) / 1e-3 : 1.0;
  if (!(lmax > 0)) lmax = 1.0;
  arma::vec lam(nlam); for (int l = 0; l < nlam; ++l) lam[l] = lmax * std::pow(lmr, double(l) / double(nlam - 1));
  double nulldev = 0; for (arma::uword i = 0; i < n; ++i) nulldev += dev1(y[i], ybar);
  arma::vec th = start_theta(q, ybar); arma::mat Zt = Z.t(), coef(p + 1, nlam); std::vector<double> dr; int m = 0; bool ok = true;
  for (int l = 0; l < nlam; ++l) {
    ok = newton_pois(Zt, y, lam[l], th) && ok; coef.col(l) = to_original(th, s, p);
    arma::vec eta = th[0] + la::mv(Z, arma::vec(th.tail(q))); double dv = 0; for (arma::uword i = 0; i < n; ++i) dv += dev1(y[i], ex(eta[i]));
    dr.push_back(nulldev > 0 ? 1.0 - dv / nulldev : 0.0); m = l + 1;
    if (m >= 5 && (dr[l] - dr[l - 1] < fdev || dr[l] > devmax)) break;
  }
  return Rcpp::List::create(Rcpp::Named("ok") = ok, Rcpp::Named("lambda") = lam.head(m), Rcpp::Named("coef") = coef.cols(0, m - 1));
}

// Mean Poisson deviance over all observations of K-fold CV at every penalty of a path (warm starts along the path
// within each fold), for each repetition (rows). A repetition with a training set whose outcomes are all 0 is NA.
// [[Rcpp::export(.ridge_pois_cv)]]
arma::mat ridge_pois_cv(const arma::mat& X, const arma::vec& y, const arma::vec& lambda, const arma::imat& foldid) {
  const arma::uword n = y.n_elem, L = lambda.n_elem, nrep = foldid.n_cols;
  arma::mat out(nrep, L, arma::fill::value(arma::datum::nan));
  for (arma::uword r = 0; r < nrep; ++r) {
    int K = foldid.col(r).max(); arma::rowvec sd(L, arma::fill::zeros); bool ok = true;
    for (int k = 1; k <= K && ok; ++k) {
      arma::uvec te = arma::find(foldid.col(r) == k), tr = arma::find(foldid.col(r) != k);
      if (te.n_elem == 0) continue;
      arma::vec ytr = y.elem(tr), yte = y.elem(te); double yb = arma::mean(ytr);
      if (!(yb > 0)) { ok = false; break; }
      arma::mat Xtr = X.rows(tr); Std s = standardize_info(Xtr); arma::mat Zt = apply_std(Xtr, s).t(), Zte = apply_std(X.rows(te), s);
      const arma::uword q = Zt.n_rows; arma::vec th = start_theta(q, yb);
      for (arma::uword l = 0; l < L; ++l) {
        newton_pois(Zt, ytr, lambda[l], th);
        arma::vec eta = th[0] + la::mv(Zte, arma::vec(th.tail(q)));
        for (arma::uword i = 0; i < te.n_elem; ++i) sd[l] += dev1(yte[i], ex(eta[i]));
      }
    }
    if (ok) out.row(r) = sd / double(n);
  }
  return out;
}

// Steps 3 to 6: e(s) = var(y) - mean(y) - var(mu_s), phi_s = max(0, e(s)) / mean(mu_s^2), s_max (the s > 1 with
// e(s) = 0, by bisection, capped at s_cap) and the grid (values of s_grid below s_max, then s_max) with a_s and phi_s.
// [[Rcpp::export(.count_grid)]]
Rcpp::List count_grid(const arma::vec& l, const arma::vec& y, const arma::vec& s_grid, double s_cap = 4.0) {
  const double ybar = arma::mean(y), vy = arma::var(y);
  auto e = [&](double s) { AtS r = at_s(l, ybar, s); return vy - ybar - r.varmu; };
  auto phi = [&](double s) { AtS r = at_s(l, ybar, s); return std::max(0.0, vy - ybar - r.varmu) / r.m2; };
  double e1 = e(1.0); bool capped = false; double smax = NA_REAL;
  if (e1 > 0) {
    if (e(s_cap) > 0) { smax = s_cap; capped = true; }
    else { double lo = 1.0, hi = s_cap; for (int it = 0; it < 200 && hi - lo > 1e-12 * hi; ++it) { double mid = 0.5 * (lo + hi); if (e(mid) > 0) lo = mid; else hi = mid; } smax = 0.5 * (lo + hi); }
  }
  std::vector<double> g; if (e1 > 0) { for (double v : s_grid) if (v < smax) g.push_back(v); g.push_back(smax); }
  Rcpp::NumericVector gs(g.begin(), g.end()), ga(g.size()), gp(g.size());
  for (std::size_t j = 0; j < g.size(); ++j) { ga[j] = at_s(l, ybar, g[j]).a; gp[j] = phi(g[j]); }
  if (!capped && g.size()) gp[g.size() - 1] = 0.0;                     // e(s_max) = 0 to the bisection's precision
  AtS r1 = at_s(l, ybar, 1.0);
  return Rcpp::List::create(Rcpp::Named("e1") = e1, Rcpp::Named("s_max") = smax, Rcpp::Named("capped") = capped, Rcpp::Named("s") = gs,
                            Rcpp::Named("a") = ga, Rcpp::Named("phi") = gp, Rcpp::Named("a1") = r1.a, Rcpp::Named("phi1") = phi(1.0));
}

// a_s and phi_s at one slope factor.
// [[Rcpp::export(.count_at)]]
Rcpp::NumericVector count_at(const arma::vec& l, const arma::vec& y, double s) {
  const double ybar = arma::mean(y), vy = arma::var(y); AtS r = at_s(l, ybar, s);
  return Rcpp::NumericVector::create(Rcpp::Named("a") = r.a, Rcpp::Named("phi") = std::max(0.0, vy - ybar - r.varmu) / r.m2);
}

// Step 7 for one synthetic dataset: ridge's CV mean Poisson deviance at the fixed penalty, at each slope factor s_j,
// outcomes by inversion from the same uniforms U (qnbinom with size 1 / phi_j and mean exp(a_j + s_j xb), qpois at
// phi_j = 0), the same folds; warm starts across slope factors. NA where an outcome is not finite, the outcomes are
// all equal, or a training set's outcomes are all 0. With D_obs = TRUE (the observed data), y is given in U.
// [[Rcpp::export(.ridge_cal_pois)]]
Rcpp::NumericVector ridge_cal_pois(const arma::mat& X, const arma::vec& U, const arma::vec& xb, const arma::vec& a, const arma::vec& s,
                                   const arma::vec& phi, const arma::ivec& foldid, double lambda, bool observed = false) {
  const arma::uword n = U.n_elem, J = observed ? 1 : s.n_elem; Rcpp::NumericVector out(J, NA_REAL);
  const int K = foldid.max();
  std::vector<arma::uvec> te(K), tr(K); std::vector<arma::mat> Z(K), Zte(K); std::vector<arma::vec> warm(K);
  for (int k = 1; k <= K; ++k) {
    te[k - 1] = arma::find(foldid == k); tr[k - 1] = arma::find(foldid != k);
    Std st = standardize_info(X.rows(tr[k - 1])); Z[k - 1] = apply_std(X.rows(tr[k - 1]), st).t(); Zte[k - 1] = apply_std(X.rows(te[k - 1]), st);
  }
  for (arma::uword j = 0; j < J; ++j) {
    arma::vec yy(n); bool fin = true;
    if (observed) yy = U;
    else for (arma::uword i = 0; i < n; ++i) {
      double mu = std::exp(a[j] + s[j] * xb[i]);
      yy[i] = phi[j] > 0 ? R::qnbinom_mu(U[i], 1.0 / phi[j], mu, 1, 0) : R::qpois(U[i], mu, 1, 0);
      if (!std::isfinite(yy[i])) fin = false;
    }
    if (!fin || yy.min() == yy.max()) continue;
    double sd = 0; bool ok = true;
    for (int k = 0; k < K && ok; ++k) {
      if (te[k].n_elem == 0) continue;
      arma::vec ytr = yy.elem(tr[k]); double yb = arma::mean(ytr); if (!(yb > 0)) { ok = false; break; }
      const arma::uword q = Z[k].n_rows; arma::vec th = warm[k].n_elem == q + 1 ? warm[k] : start_theta(q, yb);
      if (!newton_pois(Z[k], ytr, lambda, th)) { ok = false; break; }
      warm[k] = th; arma::vec eta = th[0] + la::mv(Zte[k], arma::vec(th.tail(q)));
      for (arma::uword i = 0; i < te[k].n_elem; ++i) sd += dev1(yy[te[k][i]], ex(eta[i]));
    }
    if (ok) out[j] = sd / double(n);
  }
  return out;
}

// Step 8: D_M on the grid (mean over the synthetic datasets defined there; NA with fewer than half of Rc) and s_hat.
// code: 0 interpolated, 1 s_max (D_obs <= D_M(s_max)), 2 smallest grid value (D_obs >= D_M there), 3 several sign
// changes (root nearest 1), 4 no sign change (s = 1).
// [[Rcpp::export(.count_root)]]
Rcpp::List count_root(const arma::mat& G, double D_obs, const arma::vec& s) {
  const arma::uword Rc = G.n_rows, J = G.n_cols; arma::vec DM(J);
  for (arma::uword j = 0; j < J; ++j) { double sm = 0; int c = 0; for (arma::uword r = 0; r < Rc; ++r) if (std::isfinite(G(r, j))) { sm += G(r, j); ++c; } DM[j] = c >= Rc / 2.0 ? sm / c : NA_REAL; }
  double sh = NA_REAL; int code = 4, nsc = 0;
  if (std::isfinite(DM[J - 1]) && D_obs <= DM[J - 1]) { sh = s[J - 1]; code = 1; }
  else if (std::isfinite(DM[0]) && D_obs >= DM[0]) { sh = s[0]; code = 2; }
  else {
    std::vector<arma::uword> ok; for (arma::uword j = 0; j < J; ++j) if (std::isfinite(DM[j])) ok.push_back(j);
    std::vector<double> roots;
    for (std::size_t t = 0; t + 1 < ok.size(); ++t) {
      double f1 = DM[ok[t]] - D_obs, f2 = DM[ok[t + 1]] - D_obs, s1 = s[ok[t]], s2 = s[ok[t + 1]];
      if ((f1 > 0) != (f2 > 0) || f1 == 0 || f2 == 0) roots.push_back(f1 == f2 ? 0.5 * (s1 + s2) : s1 - f1 * (s2 - s1) / (f2 - f1));
    }
    nsc = roots.size();
    if (nsc == 1) { sh = roots[0]; code = 0; }
    else if (nsc > 1) { double best = roots[0]; for (double r : roots) if (std::abs(r - 1) < std::abs(best - 1)) best = r; sh = best; code = 3; }
    else { sh = 1.0; code = 4; }
  }
  return Rcpp::List::create(Rcpp::Named("s_hat") = sh, Rcpp::Named("code") = code, Rcpp::Named("D_M") = DM, Rcpp::Named("sign_changes") = nsc);
}
