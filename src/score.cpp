// The scorer's numerical pieces in C++: the working model's ratio at a layer with its jackknife, the depth-4
// estimate F(A; Gamma) and its Monte Carlo variance, and the per-observation averages of the degrees of freedom.

#include "no_fma.h"
#include <Rcpp.h>
#include <cmath>
#include <vector>
#include <string>
#include <functional>
#include "rrng.h"

namespace {

// Brent's zero finder (R's zeroin, the algorithm behind uniroot), on [ax, bx] with f(ax), f(bx) of opposite signs.
double zeroin(const std::function<double(double)>& f, double ax, double bx, double tol, int maxit = 1000) {
  double a = ax, b = bx, fa = f(a), fb = f(b), c = a, fc = fa;
  const double EPS = 2.220446049250313e-16;
  for (int it = 0; it < maxit; ++it) {
    double prev_step = b - a;
    if (std::fabs(fc) < std::fabs(fb)) { a = b; b = c; c = a; fa = fb; fb = fc; fc = fa; }
    double tol_act = 2 * EPS * std::fabs(b) + tol / 2, new_step = (c - b) / 2;
    if (std::fabs(new_step) <= tol_act || fb == 0) return b;
    if (std::fabs(prev_step) >= tol_act && std::fabs(fa) > std::fabs(fb)) {
      double t1, cb = c - b, t2, p, q;
      if (a == c) { t1 = fb / fa; p = cb * t1; q = 1.0 - t1; }
      else { q = fa / fc; t1 = fb / fc; t2 = fb / fa; p = t2 * (cb * q * (q - t1) - (b - a) * (t1 - 1.0)); q = (q - 1.0) * (t1 - 1.0) * (t2 - 1.0); }
      if (p > 0) q = -q; else p = -p;
      if (p < (0.75 * cb * q - std::fabs(tol_act * q) / 2) && p < std::fabs(prev_step * q / 2)) new_step = p / q;
    }
    if (std::fabs(new_step) < tol_act) new_step = new_step > 0 ? tol_act : -tol_act;
    a = b; fa = fb; b += new_step; fb = f(b);
    if ((fb > 0 && fc > 0) || (fb < 0 && fc < 0)) { c = a; fc = fa; }
  }
  return b;
}

inline double lexpm1(double z) { return z > 30 ? z + std::log1p(-std::exp(-z)) : std::log(std::expm1(z)); }

struct FRes { double F; int kase; double delta; double misfit; };   // kase: 0 flat, 1 exact, 2 slow end, 3 fast end

// The parts of F that depend only on Gamma and x, computed once for the Monte Carlo draws (same arithmetic, hoisted).
struct D4Pre { double t[3], q0, rmax, cs[3], Gc[3], Ge[3], qs, qf; };
D4Pre depth4_pre(const double* G, const double* x) {   // G: 3 x 3 column-major
  D4Pre p;
  for (int i = 0; i < 3; ++i) p.t[i] = std::log(x[i]);
  const double* t = p.t;
  p.q0 = (t[1] - t[0]) / (t[2] - t[1]); p.rmax = t[0] / (t[1] - t[0]);
  p.cs[0] = t[2] - t[1]; p.cs[1] = -(t[2] - t[0]); p.cs[2] = t[1] - t[0]; const double e[3] = {1, -1, 0};
  for (int i = 0; i < 3; ++i) { p.Gc[i] = 0; p.Ge[i] = 0; }
  for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) { p.Gc[i] += G[i + 3 * j] * p.cs[j]; p.Ge[i] += G[i + 3 * j] * e[j]; }
  p.qs = p.cs[0] * p.Gc[0] + p.cs[1] * p.Gc[1] + p.cs[2] * p.Gc[2]; p.qf = e[0] * p.Ge[0] + e[1] * p.Ge[1] + e[2] * p.Ge[2];
  return p;
}

// F(A; Gamma) of the depth demonstration spec, Section 6, step 5.
FRes depth4_F(const double* A, const D4Pre& P) {
  const double* t = P.t; const double q0 = P.q0, rmax = P.rmax;
  double d1 = A[0] - A[1], d2 = A[1] - A[2];
  FRes r{NA_REAL, 0, NA_REAL, NA_REAL};
  if (d1 == 0) { r.F = A[0]; r.kase = 0; return r; }
  if (d2 != 0 && d1 / d2 >= 0 && d1 / d2 <= q0) {
    double q = d1 / d2; r.kase = 1;
    if (q >= q0) { r.F = A[0] + rmax * d1; r.delta = 0; return r; }
    auto lratio = [&](double dl) { return dl * (t[0] - t[1]) + lexpm1(dl * (t[1] - t[0])) - lexpm1(dl * (t[2] - t[1])); };
    auto fr = [&](double ld) { return lratio(std::exp(ld)) - std::log(q); };
    if (fr(-30) <= 0) { r.F = A[0] + rmax * d1; r.delta = 0; return r; }
    double ld = zeroin(fr, -30, 8, 1e-12), dl = std::exp(ld);
    r.F = A[0] + d1 * std::exp(lexpm1(dl * t[0]) - dl * t[0] - lexpm1(dl * (t[1] - t[0]))); r.delta = dl; return r;
  }
  const double* cs = P.cs; const double* Gc = P.Gc; const double* Ge = P.Ge; const double qs = P.qs, qf = P.qf;
  double cA = cs[0] * A[0] + cs[1] * A[1] + cs[2] * A[2];
  double us0 = A[0] - Gc[0] * cA / qs, us1 = A[1] - Gc[1] * cA / qs, Ds = cA * cA / qs;
  double uf0 = A[0] - Ge[0] * d1 / qf, Df = d1 * d1 / qf;
  if (Ds <= Df) { r.F = us0 + rmax * (us0 - us1); r.kase = 2; r.misfit = Ds; }
  else { r.F = uf0; r.kase = 3; r.misfit = Df; }
  return r;
}

const char* KASE[4] = {"flat", "exact", "slow end", "fast end"};

}  // namespace

// The working model's ratio at a layer with Bk blocks (the half: Bk = 2, the paired ratio), its
// jackknife over whole synthetic datasets, and each dataset's contribution e to log kappa-tilde with the common
// denominator of kappa-tilde (Nate's ruling of December 8: the linearization of the estimator computed).
// Rs: full-size estimates; Bl: RQ x Bk block estimates. Leave-one-out moments by exact downdating, O(RQ).
//
// With L runs of K-fold CV on each block of a procedure of R0 runs, an estimate is the mean of its L runs and its
// square overstates the second moment of the mean of R0 runs by (1 / L - 1 / R0) times the split noise. cF[r] is that
// correction for the full-size estimate of dataset r, (1 / L - 1 / R0) times the sample variance of its L runs, and
// cB[r] the same averaged over the dataset's blocks. The numerator is A = var(Rs) - mean(cF) and the denominator
// D = zeta Bk var(block means) + (1 - zeta) mean(within-dataset block variance) - mean(cB): the correction is the same
// for both parts of the denominator, so it is taken off once. Empty cF and cB mean no correction (L = R0), and the
// arithmetic is then that of the uncorrected ratio. The jackknife recomputes the weight, the moments and the
// corrections without each dataset; it is not used (khat_raw is NA, jack_ok false) when some deletion leaves a
// numerator or a denominator that is not positive.
// [[Rcpp::export(.ratio_jack)]]
Rcpp::List ratio_jack(const Rcpp::NumericVector& Rs, const Rcpp::NumericMatrix& Bl, const Rcpp::NumericVector& cF,
                      const Rcpp::NumericVector& cB) {
  const int n = Rs.size(), Bk = Bl.ncol(); const double dn = n;
  const bool corr = cF.size() == n && cB.size() == n;
  std::vector<double> mk(n), swk(n);
  for (int r = 0; r < n; ++r) {
    double s = 0; for (int b = 0; b < Bk; ++b) s += Bl(r, b); double m = s / Bk; mk[r] = m;
    double ss = 0; for (int b = 0; b < Bk; ++b) { double d = Bl(r, b) - m; ss += d * d; } swk[r] = ss / (Bk - 1);
  }
  auto mean = [&](const std::vector<double>& v) { long double s = 0; for (double a : v) s += a; return (double) (s / v.size()); };
  std::vector<double> rs(Rs.begin(), Rs.end());
  double mR = mean(rs), mM = mean(mk), sW = 0; for (double a : swk) sW += a;
  double scF = 0, scB = 0; if (corr) for (int r = 0; r < n; ++r) { scF += cF[r]; scB += cB[r]; }
  double SSR = 0, SSM = 0, SP = 0;
  for (int r = 0; r < n; ++r) { double a = rs[r] - mR, b = mk[r] - mM; SSR += a * a; SSM += b * b; SP += a * b; }
  // numerator num and denominator den over nn datasets with sums of corrections scf, scb
  auto kt_of = [&](double ssr, double ssm, double sp, double sw, double scf, double scb, int nn, double& zeta, double& rho, double& num, double& den) {
    double s_star = ssr / (nn - 1), s_m = ssm / (nn - 1), s_w = sw / nn;
    rho = sp / std::sqrt(ssr * ssm); if (!std::isfinite(rho)) rho = 0;
    zeta = (1 + (Bk - 1) * rho * rho) / Bk;
    num = s_star; den = zeta * Bk * s_m + (1 - zeta) * s_w;
    if (corr) { num -= scf / nn; den -= scb / nn; }
    return num / den;
  };
  double zeta, rho, A, D; double kt = kt_of(SSR, SSM, SP, sW, scF, scB, n, zeta, rho, A, D);
  double s_star = SSR / (n - 1), s_m = SSM / (n - 1), s_w = sW / n;
  Rcpp::NumericVector e(n), kj(n);
  long double skj = 0; bool jack_ok = true;
  for (int r = 0; r < n; ++r) {
    double a = rs[r] - mR, b = mk[r] - mM, f = dn / (dn - 1);
    double z, rh, Ar, Dr;
    double k = kt_of(SSR - a * a * f, SSM - b * b * f, SP - a * b * f, sW - swk[r], corr ? scF - cF[r] : 0.0, corr ? scB - cB[r] : 0.0, n - 1, z, rh, Ar, Dr);
    kj[r] = k; skj += k;
    if (corr && !(Ar > 0 && Dr > 0 && std::isfinite(k))) jack_ok = false;
    e[r] = (a * a - (corr ? cF[r] : 0.0)) / A - (zeta * Bk * b * b + (1 - zeta) * swk[r] - (corr ? cB[r] : 0.0)) / D;
  }
  double khat = jack_ok ? dn * kt - (dn - 1) / dn * (double) skj : NA_REAL;
  return Rcpp::List::create(Rcpp::Named("kt") = kt, Rcpp::Named("khat_raw") = khat, Rcpp::Named("e") = e, Rcpp::Named("zeta") = zeta,
                            Rcpp::Named("rho") = rho, Rcpp::Named("s_star") = s_star, Rcpp::Named("s_m") = s_m, Rcpp::Named("s_w") = s_w,
                            Rcpp::Named("A") = A, Rcpp::Named("D") = D, Rcpp::Named("jack_ok") = jack_ok, Rcpp::Named("deletions") = kj);
}

// [[Rcpp::export(.depth4_F_cpp)]]
Rcpp::List depth4_F_cpp(const Rcpp::NumericVector& A, const Rcpp::NumericMatrix& Gamma, const Rcpp::NumericVector& x) {
  FRes r = depth4_F(A.begin(), depth4_pre(Gamma.begin(), x.begin()));
  Rcpp::List out = Rcpp::List::create(Rcpp::Named("F") = r.F, Rcpp::Named("case") = std::string(KASE[r.kase]));
  if (r.kase == 1) out["delta"] = r.delta;
  if (r.kase >= 2) out["misfit"] = r.misfit;
  return out;
}

// Sample variance of F(A + L z_i; Gamma) over nd draws z_i ~ N(0, I_3) (the Monte Carlo term of the critical value).
// The draws are rnorm(3 nd) after set.seed(seed), z_i its i-th run of three (matrix(..., nd, 3, byrow = TRUE)).
// [[Rcpp::export(.depth4_mc_cpp)]]
double depth4_mc_cpp(const Rcpp::NumericVector& A, const Rcpp::NumericMatrix& Gamma, const Rcpp::NumericVector& x,
                     int seed, const Rcpp::NumericMatrix& L, int nd = 4000) {
  std::vector<double> Fs(nd); double a[3], z[3]; const D4Pre P = depth4_pre(Gamma.begin(), x.begin()); rrng::MT g(seed);
  for (int i = 0; i < nd; ++i) {
    for (int j = 0; j < 3; ++j) z[j] = g.norm_rand();
    for (int k = 0; k < 3; ++k) { double s = A[k]; for (int j = 0; j < 3; ++j) s += L(k, j) * z[j]; a[k] = s; }
    Fs[i] = depth4_F(a, P).F;
  }
  long double s = 0; for (double v : Fs) s += v; double m = (double) (s / nd);
  long double ss = 0; for (double v : Fs) ss += (v - m) * (v - m);
  return (double) (ss / (nd - 1));
}

// Each observation's held-out contribution averaged over the first B half-sample sweeps that held it out.
// C: B x 2 x h contributions (one model, one metric); P: n x (>= B) permutations (1-based rows), half j holding
// rows (j - 1) h + 1, ..., j h of the permutation. NA where an observation was never held out.
// [[Rcpp::export(.lbar_cpp)]]
Rcpp::NumericVector lbar_cpp(const Rcpp::NumericVector& C, const Rcpp::IntegerMatrix& P, int B, int h, int n) {
  std::vector<double> s(n, 0.0), c(n, 0.0);
  for (int b = 0; b < B; ++b) for (int j = 0; j < 2; ++j) for (int i = 0; i < h; ++i) {
    double v = C[b + B * (j + 2 * i)]; if (!R_finite(v)) continue;
    int row = P(j * h + i, b) - 1; s[row] += v; c[row] += 1;
  }
  Rcpp::NumericVector out(n); for (int i = 0; i < n; ++i) out[i] = c[i] > 0 ? s[i] / c[i] : NA_REAL;
  return out;
}

// Within-regime ratio of the two-regime line, var(Rs[full_j]) / var(hs[half_j]), and its jackknife over whole
// synthetic datasets (dataset r holds Rs[r], hs[r] and hs[r + nq]) when each size has at least three runs of the
// regime. Returns (value used, plain ratio, 1 if jackknifed). Leave-one-out variances by exact downdating.
// [[Rcpp::export(.regime_kappa_cpp)]]
Rcpp::NumericVector regime_kappa_cpp(const Rcpp::NumericVector& Rs, const Rcpp::NumericVector& hs,
                                     const Rcpp::LogicalVector& full_j, const Rcpp::LogicalVector& half_j) {
  const int nq = Rs.size();
  auto stats = [](const std::vector<double>& v, double& m, double& ss) {
    long double s = 0; for (double a : v) s += a; m = (double) (s / v.size()); long double q = 0; for (double a : v) q += (a - m) * (a - m); ss = (double) q; };
  std::vector<double> F, Hh; for (int r = 0; r < nq; ++r) if (full_j[r]) F.push_back(Rs[r]);
  for (int r = 0; r < 2 * nq; ++r) if (half_j[r]) Hh.push_back(hs[r]);
  double mF, ssF, mH, ssH; stats(F, mF, ssF); stats(Hh, mH, ssH);
  const int nF = F.size(), nH = Hh.size();
  double kt = (ssF / (nF - 1)) / (ssH / (nH - 1));
  if (nF >= 3 && nH >= 3) {
    long double skj = 0; bool okall = true;
    for (int r = 0; r < nq; ++r) {
      // downdate the full-size set
      double ssf = ssF; int nf = nF;
      if (full_j[r]) { double x = Rs[r]; double m2 = (nF * mF - x) / (nF - 1); ssf = ssF - (x - mF) * (x - mF) - (nF - 1) * (m2 - mF) * (m2 - mF); nf = nF - 1; }
      double ssh = ssH; int nh = nH; double rem[2]; int k = 0;
      if (half_j[r]) rem[k++] = hs[r];
      if (half_j[r + nq]) rem[k++] = hs[r + nq];
      if (k > 0) { double sr = 0, sq = 0; for (int i = 0; i < k; ++i) { sr += rem[i]; sq += (rem[i] - mH) * (rem[i] - mH); }
        double m2 = (nH * mH - sr) / (nH - k); ssh = ssH - sq - (nH - k) * (m2 - mH) * (m2 - mH); nh = nH - k; }
      if (nf < 2 || nh < 2) { okall = false; break; }
      skj += (ssf / (nf - 1)) / (ssh / (nh - 1));
    }
    if (okall) { double kh = nq * kt - (double) (nq - 1) / nq * (double) skj; if (std::isfinite(kh) && kh > 0) return Rcpp::NumericVector::create(kh, kt, 1); }
  }
  return Rcpp::NumericVector::create(kt, kt, 0);
}

// R's var() of each row of E (cov.c: the mean in two long double passes, then the long double sum of squares about
// it over n - 1).
// [[Rcpp::export(.row_var_cpp)]]
Rcpp::NumericVector row_var_cpp(const Rcpp::NumericMatrix& E) {
  const int S = E.nrow(), n = E.ncol(); Rcpp::NumericVector out(S);
  for (int i = 0; i < S; ++i) {
    long double sum = 0; for (int k = 0; k < n; ++k) sum += E(i, k);
    long double tmp = sum / n;
    if (std::isfinite((double) tmp)) { sum = 0; for (int k = 0; k < n; ++k) sum += (E(i, k) - tmp); tmp = tmp + sum / n; }
    const long double xxm = (double) tmp;
    long double ss = 0; for (int k = 0; k < n; ++k) ss += (E(i, k) - xxm) * (E(i, k) - xxm);
    out[i] = (double) (ss / (n - 1));
  }
  return out;
}
