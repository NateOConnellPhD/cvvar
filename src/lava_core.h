#ifndef CVVAR_LAVA_CORE_H
#define CVVAR_LAVA_CORE_H
// LAVA fits of the working model (wm_haven(lava = TRUE), R/lava.R). On a training-standardized design Z with a free
// intercept the total slope t = b + a minimizes
//     mean loss + (r/2) sum(b^2) + lambda sum(|a|),
// the mean loss half the squared error or the Bernoulli negative log likelihood. Minimized over b at fixed t the
// penalty is r * sum_j h_u(t_j), u = lambda / r, h_u(t) = t^2/2 on [-u, u] and u|t| - u^2/2 outside: a convex function
// with a continuous gradient, r * clip(t, -u, u). The fit is the minimizer of mean loss + r sum h_u(t_j), found here by
// L-BFGS with a backtracking line search. u = Inf is ridge with penalty r.
#include <RcppArmadillo.h>
#include <deque>
#include <vector>
#include "linalg.h"

namespace lava {
inline double lse(double x) { return x > 35.0 ? x : (x < -35.0 ? std::exp(x) : std::log1p(std::exp(x))); }
inline double sig(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// The objective at th = (intercept, slopes) and its gradient. Zt: the training design transposed (q x m).
inline double objective(const arma::mat& Zt, const arma::vec& y, double r, double u, bool binary, const arma::vec& th, arma::vec& g) {
  const arma::uword q = Zt.n_rows, m = Zt.n_cols; const double dm = double(m);
  arma::vec t(q); for (arma::uword j = 0; j < q; ++j) t[j] = th[j + 1];
  arma::vec eta = q ? la::tmv(Zt, t) : arma::vec(m, arma::fill::zeros), e(m); double f = 0.0, se = 0.0;
  if (binary) for (arma::uword i = 0; i < m; ++i) { const double x = eta[i] + th[0]; f += lse(x) - y[i] * x; e[i] = sig(x) - y[i]; se += e[i]; }
  else for (arma::uword i = 0; i < m; ++i) { const double d = eta[i] + th[0] - y[i]; f += 0.5 * d * d; e[i] = d; se += d; }
  g.set_size(q + 1); g[0] = se / dm; double pen = 0.0;
  if (q) {
    arma::vec gt = la::mv(Zt, e);
    for (arma::uword j = 0; j < q; ++j) {
      const double tj = t[j], a = std::fabs(tj); double gp;
      if (a <= u) { pen += 0.5 * tj * tj; gp = r * tj; } else { pen += u * a - 0.5 * u * u; gp = tj > 0 ? r * u : -r * u; }
      g[j + 1] = gt[j] / dm + gp;
    }
  }
  return f / dm + r * pen;
}

// L-BFGS from th (updated in place). Stops when the largest gradient entry is at most tol, or when the objective no
// longer decreases in double precision. Returns whether the largest gradient entry is at most max(tol, 1e-6).
// The initial inverse Hessian of each step is diagonal: the data's curvature sum_i w_i Z_ij^2 / m at the start (w the
// weights there) plus the penalty's, r on the slopes then inside [-u, u] and none outside. The ridge penalty can be
// hundreds of times the data's curvature, and without this scaling the dense and the sparse slopes move at one rate.
inline bool lbfgs(const arma::mat& Zt, const arma::vec& y, double r, double u, bool binary, arma::vec& th,
                  double* gmax_out = nullptr, int* iter_out = nullptr, int maxit = 5000, double tol = 1e-8, std::size_t M = 12) {
  arma::vec g, gn, d, thn; double f = objective(Zt, y, r, u, binary, th, g);
  std::deque<arma::vec> S, Y; std::deque<double> rho; std::vector<double> al(M);
  int it = 0, stall = 0; double gmax = arma::abs(g).max();
  const arma::uword q = Zt.n_rows, m = Zt.n_cols; arma::vec hd(q + 1, arma::fill::ones);
  if (gmax > tol && m > 0) {
    arma::vec w(m, arma::fill::ones);
    if (binary) { arma::vec t(q); for (arma::uword j = 0; j < q; ++j) t[j] = th[j + 1]; const arma::vec eta = q ? la::tmv(Zt, t) : arma::vec(m, arma::fill::zeros);
      for (arma::uword i = 0; i < m; ++i) { const double pr = sig(eta[i] + th[0]); w[i] = pr * (1.0 - pr); } }
    hd[0] = std::max(arma::accu(w) / double(m), 1e-12);
    for (arma::uword i = 0; i < m; ++i) { const double* z = Zt.colptr(i); const double wi = w[i]; for (arma::uword j = 0; j < q; ++j) hd[j + 1] += wi * z[j] * z[j]; }
    for (arma::uword j = 0; j < q; ++j) hd[j + 1] = std::max((hd[j + 1] - 1.0) / double(m), 1e-12);
  }
  for (; it < maxit && gmax > tol; ++it) {
    d = g; const std::size_t k = S.size();
    for (std::size_t i = k; i-- > 0;) { al[i] = rho[i] * arma::dot(S[i], d); d -= al[i] * Y[i]; }
    {                                                        // H0 = gamma * diag(1 / dd), gamma = s'y / (y' diag(1 / dd) y) of the last pair
      double yy = 0.0; const arma::vec* yl = k ? &Y[k - 1] : nullptr;
      for (arma::uword j = 0; j <= q; ++j) { const double dd = hd[j] + (j > 0 && std::fabs(th[j]) <= u ? r : 0.0); d[j] /= dd; if (yl) yy += (*yl)[j] * (*yl)[j] / dd; }
      if (yl && yy > 0.0) d *= arma::dot(S[k - 1], *yl) / yy;
    }
    for (std::size_t i = 0; i < k; ++i) { const double be = rho[i] * arma::dot(Y[i], d); d += (al[i] - be) * S[i]; }
    d = -d; double gd = arma::dot(g, d);
    if (!(gd < 0.0)) { S.clear(); Y.clear(); rho.clear(); d = -g; gd = -arma::dot(g, g); }
    double step = 1.0, fn = 0.0; bool acc = false;
    for (int ls = 0; ls < 60; ++ls) {
      thn = th + step * d; fn = objective(Zt, y, r, u, binary, thn, gn);
      if (std::isfinite(fn) && fn <= f + 1e-4 * step * gd) { acc = true; break; }
      step *= 0.5;
    }
    if (!acc) { if (S.empty()) break; S.clear(); Y.clear(); rho.clear(); continue; }      // once more from the gradient direction
    const arma::vec sv = thn - th, yv = gn - g; const double sy = arma::dot(sv, yv);
    if (sy > 1e-12 * std::sqrt(arma::dot(sv, sv) * arma::dot(yv, yv))) {
      if (S.size() == M) { S.pop_front(); Y.pop_front(); rho.pop_front(); }
      S.push_back(sv); Y.push_back(yv); rho.push_back(1.0 / sy);
    }
    stall = (f - fn <= 1e-16 * std::fabs(f)) ? stall + 1 : 0;
    th = thn; f = fn; g = gn; gmax = arma::abs(g).max();
    if (stall >= 5) break;
  }
  if (gmax_out) *gmax_out = gmax; if (iter_out) *iter_out = it;
  return gmax <= std::max(tol, 1e-6);
}

// Newton's method for the same objective (semismooth: the penalty's curvature is r on the slopes inside [-u, u], the
// dense part D, and none on those outside, the sparse part S), with a backtracking line search. With no more columns
// than rows the step solves the (q + 1) x (q + 1) system. With more columns than rows it is solved in the rows, as the
// ridge fit's is: with K_D = Z_D Z_D' = K - Z_S Z_S' (K the Gram matrix of the rows, *Kp when given), W the weights,
// A = [1, Z_S] and v the change of the linear predictor,
//     (I + W^(1/2) K_D W^(1/2) / (m r)) W^(1/2) v = W^(1/2) (A alpha - Z_D g_D / r),   A' W v = -m g_A,
// one m x m Cholesky factorization and a system of 1 + |S| unknowns; the dense slopes change by -(g_D + Z_D' W v / m) / r.
// Falls back on lbfgs() from the current point if a system cannot be solved or a step is not a descent step.
inline bool ssn(const arma::mat& Zt, const arma::mat* Kp, const arma::vec& y, double r, double u, bool binary, arma::vec& th,
                double* gmax_out = nullptr, int* iter_out = nullptr, int maxit = 60, double tol = 1e-8) {
  const arma::uword q = Zt.n_rows, m = Zt.n_cols; const double dm = double(m);
  if (q == 0 || m == 0) return lbfgs(Zt, y, r, u, binary, th, gmax_out, iter_out);
  la::CMapM Z(Zt.memptr(), q, m); const bool dual = q > m; arma::mat Kown; if (dual && !Kp) { Kown = la::gram_t(Zt); Kp = &Kown; }
  arma::vec g, gn, thn, d(q + 1); double f = objective(Zt, y, r, u, binary, th, g), gmax = arma::abs(g).max(); int it = 0; bool good = true;
  Eigen::VectorXd w(m), t(q), eta(m);
  for (; it < maxit && gmax > tol && good; ++it) {
    for (arma::uword j = 0; j < q; ++j) t[j] = th[j + 1];
    if (binary) { eta.noalias() = Z.transpose() * t; for (arma::uword i = 0; i < m; ++i) { const double pr = sig(eta[i] + th[0]); w[i] = pr * (1.0 - pr); } } else w.setOnes();
    std::vector<arma::uword> S; std::vector<char> inS(q, 0); for (arma::uword j = 0; j < q; ++j) if (std::fabs(t[j]) > u) { S.push_back(j); inS[j] = 1; }
    const arma::uword nS = S.size();
    if (!dual) {
      Eigen::MatrixXd ZW = Z * w.asDiagonal(), H(q + 1, q + 1);
      H(0, 0) = w.sum(); H.block(1, 0, q, 1) = ZW.rowwise().sum(); H.block(0, 1, 1, q) = H.block(1, 0, q, 1).transpose(); H.block(1, 1, q, q).noalias() = ZW * Z.transpose();
      for (arma::uword j = 0; j < q; ++j) if (!inS[j]) H(j + 1, j + 1) += dm * r;
      Eigen::VectorXd rhs(q + 1); for (arma::uword j = 0; j <= q; ++j) rhs[j] = -dm * g[j];
      Eigen::LLT<Eigen::MatrixXd> llt(H); if (llt.info() != Eigen::Success) { good = false; break; }
      const Eigen::VectorXd x = llt.solve(rhs); for (arma::uword j = 0; j <= q; ++j) d[j] = x[j];
    } else {
      if (nS + 1 >= m) { good = false; break; }
      const Eigen::VectorXd sw = w.cwiseSqrt(); Eigen::MatrixXd Q = la::cm(*Kp), ZS(m, nS);
      for (arma::uword i = 0; i < nS; ++i) ZS.col(i) = Z.row(S[i]).transpose();
      if (nS) Q.noalias() -= ZS * ZS.transpose();
      Q = sw.asDiagonal() * Q * sw.asDiagonal(); Q /= dm * r; Q.diagonal().array() += 1.0;
      Eigen::VectorXd gD(q); for (arma::uword j = 0; j < q; ++j) gD[j] = inS[j] ? 0.0 : g[j + 1];
      const Eigen::VectorXd q0 = Z.transpose() * gD / r;
      Eigen::MatrixXd B(m, nS + 2); B.col(0) = sw; for (arma::uword i = 0; i < nS; ++i) B.col(1 + i) = sw.cwiseProduct(ZS.col(i)); B.col(nS + 1) = sw.cwiseProduct(q0);
      Eigen::LLT<Eigen::MatrixXd> llt(Q); if (llt.info() != Eigen::Success) { good = false; break; }
      const Eigen::MatrixXd X = llt.solve(B); const Eigen::MatrixXd Sm = B.leftCols(nS + 1).transpose() * X.leftCols(nS + 1);
      Eigen::VectorXd rhs = B.leftCols(nS + 1).transpose() * X.col(nS + 1); rhs[0] -= dm * g[0]; for (arma::uword i = 0; i < nS; ++i) rhs[1 + i] -= dm * g[S[i] + 1];
      Eigen::LDLT<Eigen::MatrixXd> sm(Sm); if (sm.info() != Eigen::Success || !sm.isPositive()) { good = false; break; }
      const Eigen::VectorXd al = sm.solve(rhs), vt = X.leftCols(nS + 1) * al - X.col(nS + 1), z = Z * sw.cwiseProduct(vt);
      d[0] = al[0]; for (arma::uword j = 0; j < q; ++j) if (!inS[j]) d[j + 1] = -g[j + 1] / r - z[j] / (dm * r);
      for (arma::uword i = 0; i < nS; ++i) d[S[i] + 1] = al[1 + i];
    }
    const double gd = arma::dot(g, d); if (!d.is_finite() || !(gd < 0.0)) { good = false; break; }
    double step = 1.0, fn = 0.0; bool acc = false;
    for (int ls = 0; ls < 40; ++ls) { thn = th + step * d; fn = objective(Zt, y, r, u, binary, thn, gn); if (std::isfinite(fn) && fn <= f + 1e-4 * step * gd) { acc = true; break; } step *= 0.5; }
    if (!acc) { good = false; break; }
    th = thn; f = fn; g = gn; gmax = arma::abs(g).max();
  }
  if (gmax > tol) { int it2 = 0; const bool ok = lbfgs(Zt, y, r, u, binary, th, gmax_out, &it2); if (iter_out) *iter_out = it + it2; return ok; }
  if (gmax_out) *gmax_out = gmax; if (iter_out) *iter_out = it;
  return true;
}

// The fit at the fraction `frac` of the ridge endpoint of the same training set: u = frac * max|ridge slope|
// (lambda = frac * r * max|ridge slope|). ridge: the ridge fit; th: the start (when of the right length) and the fit.
// frac >= 1, or a ridge fit with every slope zero, is the ridge fit itself. Kp: the Gram matrix of the rows, if at hand.
inline bool refine(const arma::mat& Zt, const arma::vec& y, double r, double frac, const arma::vec& ridge, arma::vec& th, bool binary,
                   double* gmax_out = nullptr, const arma::mat* Kp = nullptr) {
  const arma::uword q = Zt.n_rows; double tmax = 0.0; for (arma::uword j = 0; j < q; ++j) tmax = std::max(tmax, std::fabs(ridge[j + 1]));
  if (!(frac < 1.0) || !(tmax > 0.0)) { th = ridge; if (gmax_out) *gmax_out = 0.0; return true; }
  if (th.n_elem != ridge.n_elem) th = ridge;
  (void)Kp;                                                 // lbfgs() needs no Gram matrix; ssn() is kept as the check on it (it is the slower one at the sizes met)
  return lbfgs(Zt, y, r, frac * tmax, binary, th, gmax_out);
}
}
#endif
