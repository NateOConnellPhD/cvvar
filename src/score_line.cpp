// One line of the scorer at depth 2 in C++: R/score.R's .score_line(), .two_regime(), .argmax_split(), .df_line()
// and .interval_line(), with R's own arithmetic (mean() and var() as R computes them, powers through R_pow(),
// optimize() through a copy of R's Brent_fmin()), returning the details list with its fields in the order the R
// code created them. The R code is kept in R/score.R as .score_line_r() for checking.

#include "no_fma.h"
#include <Rcpp.h>
#include <Rmath.h>
#include <cfloat>
#include <cmath>
#include <functional>
#include <string>
#include <vector>

Rcpp::List ratio_jack(const Rcpp::NumericVector& Rs, const Rcpp::NumericMatrix& Bl);
Rcpp::NumericVector lbar_cpp(const Rcpp::NumericVector& C, const Rcpp::IntegerMatrix& P, int B, int h, int n);
Rcpp::NumericVector gfun_cpp(const Rcpp::NumericMatrix& Cs, const Rcpp::NumericVector& fe, const Rcpp::IntegerVector& rows);
Rcpp::NumericVector regime_kappa_cpp(const Rcpp::NumericVector& Rs, const Rcpp::NumericVector& hs,
                                     const Rcpp::LogicalVector& full_j, const Rcpp::LogicalVector& half_j);
Rcpp::List null_rate_step(double p01, double p11, double s_Q, bool split_two_fitted);
Rcpp::NumericVector null_rate_df_terms_cpp(double Y, double Yn, double r, double sQ, double lambda_n, double w_n,
                                           const Rcpp::NumericVector& A, double V, double p01, double p11, int B);

namespace {

typedef std::vector<double> Vec;

// mean() of doubles (summary.c real_mean)
double rmean(const Vec& x) {
  const R_xlen_t n = x.size(); long double s = 0;
  for (double v : x) s += v;
  const bool finite_s = R_FINITE((double) s);
  if (finite_s) s /= n; else { s = 0; for (double v : x) s += v / n; }
  if (finite_s && R_FINITE((double) s)) { long double t = 0; for (double v : x) t += (v - s); s += t / n; }
  else if (R_FINITE((double) s)) { long double t = 0; for (double v : x) t += (v - s) / n; s += t; }
  return (double) s;
}
// mean() of logicals (logical_mean)
double lmean(const std::vector<int>& x) {
  long double s = 0; for (int v : x) { if (v == NA_LOGICAL) return NA_REAL; s += v; }
  return (double) (s / (R_xlen_t) x.size());
}
// mean(x, na.rm = TRUE): mean.default drops NA and NaN
double rmean_narm(const Vec& x) { Vec y; for (double v : x) if (!ISNAN(v)) y.push_back(v); return rmean(y); }
// var() of a vector, use = "everything" (cov.c cov_na_1)
double rvar(const Vec& x) {
  const R_xlen_t n = x.size(); if (n <= 1) return NA_REAL;
  for (double v : x) if (ISNAN(v)) return NA_REAL;
  long double sum = 0; for (double v : x) sum += v;
  long double tmp = sum / n;
  if (R_FINITE((double) tmp)) { sum = 0; for (double v : x) sum += (v - tmp); tmp = tmp + sum / n; }
  const long double xxm = (double) tmp; sum = 0;
  for (double v : x) sum += (long double) (v - xxm) * (v - xxm);
  return (double) (sum / (n - 1));
}
// max(a, b) and min(a, b) of two doubles (do_summary: NA trumps NaN; else the first of equal values)
double rmax2(double a, double b) {
  if (ISNAN(a) || ISNAN(b)) return (R_IsNA(a) || R_IsNA(b)) ? NA_REAL : (ISNAN(a) ? a : b);
  double z = R_NegInf; if (a > z) z = a; if (b > z) z = b; return z;
}
double rmin2(double a, double b) {
  if (ISNAN(a) || ISNAN(b)) return (R_IsNA(a) || R_IsNA(b)) ? NA_REAL : (ISNAN(a) ? a : b);
  double z = R_PosInf; if (a < z) z = a; if (b < z) z = b; return z;
}
inline double rpow(double x, double y) { return y == 2.0 ? x * x : R_pow(x, y); }
inline double rsign(double x) { return ISNAN(x) ? x : (x > 0 ? 1.0 : (x < 0 ? -1.0 : 0.0)); }
// x[is.finite(x)]
Vec finite_of(const Vec& x) { Vec y; for (double v : x) if (R_FINITE(v)) y.push_back(v); return y; }

// .kurt5(): kurtosis with divisor n, NA with fewer than five finite values
double kurt5(const Vec& x0) {
  Vec x = finite_of(x0); if (x.size() < 5) return NA_REAL;
  const double m = rmean(x); Vec d2(x.size()), d4(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) { double d = x[i] - m; d2[i] = d * d; d4[i] = rpow(d, 4.0); }
  const double s2 = rmean(d2); if (s2 <= 0) return NA_REAL;
  return rmean(d4) / (s2 * s2);
}
// .kurt_moment(): the same with at least two finite values
double kurt_moment(const Vec& x0) {
  Vec x = finite_of(x0); if (x.size() < 2) return NA_REAL;
  const double mu = rmean(x); Vec d2(x.size()), d4(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) { double d = x[i] - mu; d2[i] = d * d; d4[i] = rpow(d, 4.0); }
  const double m2 = rmean(d2); if (m2 <= 0) return NA_REAL;
  return rmean(d4) / (m2 * m2);
}

// R's Brent_fmin() (src/library/stats/src/optimize.c, R 4.3; GPL-2 or later, copyright the R Core Team), with
// optimize()'s wrapper fcn1(): a non-finite value becomes DBL_MAX with R's warning.
double brent_fmin(double ax, double bx, const std::function<double(double)>& f0, double tol) {
  auto f = [&](double x) { double v = f0(x); if (!R_FINITE(v)) { Rf_warning("NA/Inf replaced by maximum positive value"); return DBL_MAX; } return v; };
  const double c = (3. - std::sqrt(5.)) * .5;
  double a, b, d, e, p, q, r, u, v, w, x, t2, fu, fv, fw, fx, xm, eps, tol1, tol3;
  eps = DBL_EPSILON; tol1 = eps + 1.; eps = std::sqrt(eps);
  a = ax; b = bx; v = a + c * (b - a); w = v; x = v;
  d = 0.; e = 0.; fx = f(x); fv = fx; fw = fx; tol3 = tol / 3.;
  for (;;) {
    xm = (a + b) * .5; tol1 = eps * std::fabs(x) + tol3; t2 = tol1 * 2.;
    if (std::fabs(x - xm) <= t2 - (b - a) * .5) break;
    p = 0.; q = 0.; r = 0.;
    if (std::fabs(e) > tol1) {
      r = (x - w) * (fx - fv); q = (x - v) * (fx - fw); p = (x - v) * q - (x - w) * r; q = (q - r) * 2.;
      if (q > 0.) p = -p; else q = -q;
      r = e; e = d;
    }
    if (std::fabs(p) >= std::fabs(q * .5 * r) || p <= q * (a - x) || p >= q * (b - x)) {
      if (x < xm) e = b - x; else e = a - x;
      d = c * e;
    } else {
      d = p / q; u = x + d;
      if (u - a < t2 || b - u < t2) { d = tol1; if (x >= xm) d = -d; }
    }
    if (std::fabs(d) >= tol1) u = x + d; else if (d > 0.) u = x + tol1; else u = x - tol1;
    fu = f(u);
    if (fu <= fx) { if (u < x) b = x; else a = x; v = w; w = x; x = u; fv = fw; fw = fx; fx = fu; }
    else {
      if (u < x) a = u; else b = u;
      if (fu <= fw || w == x) { v = w; fv = fw; w = u; fw = fu; }
      else if (fu <= fv || v == x || v == w) { v = u; fv = fu; }
    }
  }
  return x;
}

// A list whose fields are set in order: a new name is appended, an existing one replaced in place (as `d$x <- v`).
struct OList {
  std::vector<std::string> nm; std::vector<Rcpp::RObject> v;
  void set(const std::string& name, SEXP x) {
    for (std::size_t i = 0; i < nm.size(); ++i) if (nm[i] == name) { v[i] = Rcpp::RObject(x); return; }
    nm.push_back(name); v.push_back(Rcpp::RObject(x));
  }
  Rcpp::List list() const {
    Rcpp::List out(v.size()); for (std::size_t i = 0; i < v.size(); ++i) out[i] = v[i];
    out.attr("names") = Rcpp::CharacterVector(nm.begin(), nm.end()); return out;
  }
};
inline SEXP dbl(double x) { return Rcpp::wrap(x); }
inline SEXP lgl(bool x) { return Rcpp::wrap(x); }
inline SEXP str(const std::string& x) { return Rcpp::wrap(x); }
inline SEXP vec(const Vec& x) { return Rcpp::wrap(x); }
std::vector<int> lgl_of(const Rcpp::LogicalVector& x) { return std::vector<int>(x.begin(), x.end()); }
bool any_true(const std::vector<int>& x) { for (int v : x) if (v == 1) return true; return false; }   // any(x %in% TRUE)

// R/score.R's .MIN_REGIME_RUNS
const int MIN_REGIME_RUNS = 6;

// .two_regime()
Rcpp::List two_regime(const Vec& H1, const Vec& H2, const std::vector<int>& o1, const std::vector<int>& o2, const Vec& w,
                      const Vec& Rs, const Vec& S1, const Vec& S2, const std::vector<int>& fn, const std::vector<int>& hn1,
                      const std::vector<int>& hn2) {
  OList out; out.set("applies", lgl(false)); out.set("why", str(""));
  for (int v : o1) if (v == NA_LOGICAL) { out.set("why", str("null flags missing")); return out.list(); }
  for (int v : o2) if (v == NA_LOGICAL) { out.set("why", str("null flags missing")); return out.list(); }
  const std::size_t B = o1.size();
  std::vector<int> oc(o1); oc.insert(oc.end(), o2.begin(), o2.end());
  const double lam_h = lmean(oc);
  std::vector<int> t00(B), t11(B), t01(B);
  for (std::size_t i = 0; i < B; ++i) { t00[i] = !o1[i] && !o2[i]; t11[i] = o1[i] && o2[i]; t01[i] = (o1[i] || o2[i]) && !(o1[i] && o2[i]); }
  const double p00 = lmean(t00), p11 = lmean(t11), p01 = lmean(t01);
  out.set("p00", dbl(p00)); out.set("p11", dbl(p11)); out.set("p01", dbl(p01)); out.set("lambda_h", dbl(lam_h));
  if (lam_h == 0) { out.set("why", str("no null half run")); return out.list(); }
  if (p01 == 0) { out.set("why", str("no mixed split")); return out.list(); }
  const std::size_t nq = Rs.size();
  std::vector<int> hn(hn1); hn.insert(hn.end(), hn2.begin(), hn2.end()); Vec hs(S1); hs.insert(hs.end(), S2.begin(), S2.end());
  for (int v : fn) if (v == NA_LOGICAL) Rcpp::stop("missing value where TRUE/FALSE needed");
  for (int v : hn) if (v == NA_LOGICAL) Rcpp::stop("missing value where TRUE/FALSE needed");
  int fnull = 0, hnull = 0; for (int v : fn) fnull += v; for (int v : hn) hnull += v;
  Rcpp::IntegerVector cnt = Rcpp::IntegerVector::create(Rcpp::Named("full_null") = fnull, Rcpp::Named("full_fit") = (int) nq - fnull,
                                                        Rcpp::Named("half_null") = hnull, Rcpp::Named("half_fit") = (int) (2 * nq) - hnull);
  out.set("synthetic_counts", cnt);
  for (int v : cnt) if (v < 2) { out.set("why", str("the working model has fewer than two runs of a regime at some size")); return out.list(); }
  Vec fit_h, null_h;
  for (std::size_t i = 0; i < B; ++i) (o1[i] ? null_h : fit_h).push_back(H1[i]);
  for (std::size_t i = 0; i < B; ++i) (o2[i] ? null_h : fit_h).push_back(H2[i]);
  const double Rb0 = rmean(fit_h), Rb1 = rmean(null_h);
  if (!(Rb0 != Rb1)) { out.set("why", str("fitted and null half estimates have the same mean")); return out.list(); }
  Vec w00(B), w11(B), w01(B); for (std::size_t i = 0; i < B; ++i) { w00[i] = w[i] * t00[i]; w11[i] = w[i] * t11[i]; w01[i] = w[i] * t01[i]; }
  const double W00 = rmean(w00), W11 = rmean(w11), W01 = rmean(w01);
  const double V0 = p00 > 0 ? W00 / p00 : NA_REAL, V1 = p11 > 0 ? W11 / p11 : NA_REAL, Sh = 2 * W01 / p01;
  const double sg = rsign(Rb0 - Rb1);
  Rcpp::NumericVector Rsv(Rs.begin(), Rs.end()), hsv(hs.begin(), hs.end());
  Rcpp::LogicalVector ffit(nq), fnul(nq), hfit(2 * nq), hnul(2 * nq);
  for (std::size_t i = 0; i < nq; ++i) { ffit[i] = !fn[i]; fnul[i] = fn[i]; }
  for (std::size_t i = 0; i < 2 * nq; ++i) { hfit[i] = !hn[i]; hnul[i] = hn[i]; }
  Rcpp::NumericVector k0 = regime_kappa_cpp(Rsv, hsv, ffit, hfit), k1 = regime_kappa_cpp(Rsv, hsv, fnul, hnul);
  Vec Rf, Rn, hf, hnv; for (std::size_t i = 0; i < nq; ++i) (fn[i] ? Rn : Rf).push_back(Rs[i]);
  for (std::size_t i = 0; i < 2 * nq; ++i) (hn[i] ? hnv : hf).push_back(hs[i]);
  const double gQn = rmean(Rf) - rmean(Rn), gQh = rmean(hf) - rmean(hnv);
  const double lQn = lmean(fn), lQh = lmean(hn), sQ = R::qnorm(lQn, 0.0, 1.0, 1, 0) - R::qnorm(lQh, 0.0, 1.0, 1, 0);
  Rcpp::List st = null_rate_step(p01, p11, sQ, p00 > 0);
  const double lam_n = Rcpp::as<double>(st["lambda_n"]), w_n = Rcpp::as<double>(st["w_n"]);
  // a regime whose observed variance is identified and zero, and whose runs in the working model have no variance at
  // either size, contributes nothing (its ratio would be 0/0)
  const double vn0 = rvar(Rf), vn1 = rvar(Rn), vh0 = rvar(hf), vh1 = rvar(hnv);
  const bool z0 = p00 > 0 && V0 == 0 && vn0 == 0 && vh0 == 0, z1 = p11 > 0 && V1 == 0 && vn1 == 0 && vh1 == 0;
  // the regimes the variance needs, and whether each has enough half-sample runs in the working model (R/score.R)
  const bool need0 = (1 - lam_n) > 0, need1 = lam_n > 0;
  const int Mh0 = (int) (2 * nq) - hnull, Mh1 = hnull, Mn0 = (int) nq - fnull, Mn1 = fnull;        // the synthetic_counts above
  const bool short0 = need0 && !z0 && Mh0 < MIN_REGIME_RUNS, short1 = need1 && !z1 && Mh1 < MIN_REGIME_RUNS;
  const double nB = (double) B;
  Rcpp::NumericVector rc = Rcpp::NumericVector::create(Rcpp::Named("B_00") = R::fround(p00 * nB, 0), Rcpp::Named("B_11") = R::fround(p11 * nB, 0),
      Rcpp::Named("B_01") = R::fround(p01 * nB, 0), Rcpp::Named("M_h0") = (double) Mh0, Rcpp::Named("M_h1") = (double) Mh1,
      Rcpp::Named("M_n0") = (double) Mn0, Rcpp::Named("M_n1") = (double) Mn1);
  Rcpp::NumericVector sv = Rcpp::NumericVector::create(Rcpp::Named("n0") = vn0, Rcpp::Named("n1") = vn1, Rcpp::Named("h0") = vh0, Rcpp::Named("h1") = vh1);
  Rcpp::LogicalVector szv = Rcpp::LogicalVector::create(Rcpp::Named("fitted") = z0, Rcpp::Named("null") = z1);
  Rcpp::LogicalVector shv = Rcpp::LogicalVector::create(Rcpp::Named("fitted") = short0, Rcpp::Named("null") = short1);
  out.set("regime_counts", rc); out.set("synthetic_regime_variance", sv); out.set("structurally_zero", szv); out.set("short_regimes", shv);
  out.set("insufficient", lgl(short0 || short1));
  struct VF { double V; double A[3]; double gn; };
  auto Vfun = [&](double v0, double v1, double g2) {
    VF r; r.gn = sg * std::sqrt(rmax2(g2, 0)) + gQn - gQh;
    r.A[0] = z0 ? 0 : k0[0] * v0; r.A[1] = z1 ? 0 : k1[0] * v1; r.A[2] = r.gn * r.gn;
    r.V = (1 - lam_n) * r.A[0] + lam_n * r.A[1] + w_n * r.A[2]; return r;
  };
  // .argmax_split(): the largest value over [0, T] of a function with at most one interior stationary point
  typedef std::function<double(double)> Fn; typedef std::function<Vec(double)> Pc;
  // `empty`: pieces(numeric(0)), what the R code returns when every candidate's value is NA (which.max() is empty)
  auto argmax_split = [&](const Fn& f, double T, const Pc& pieces, const Vec& empty) -> Vec {
    if (!(T > 0)) return pieces(0);
    const double opt = brent_fmin(0, T, [&](double g) { return -f(g); }, 1e-12 * rmax2(T, 1e-300));
    const double cand[3] = {0, T, opt}; int best = -1; double bv = 0;
    for (int i = 0; i < 3; ++i) { double v = f(cand[i]); if (!ISNAN(v) && (best < 0 || v > bv)) { best = i; bv = v; } }
    return best < 0 ? empty : pieces(cand[best]);
  };
  auto at = [](const Vec& v, std::size_t i) { return i < v.size() ? v[i] : NA_REAL; };      // v[i + 1] in R
  std::string ident = (p00 > 0 && p11 > 0) ? "all" : (p00 == 0 && p11 > 0) ? "V0+gamma2" : (p11 == 0 && p00 > 0) ? "V1+gamma2" : "S only";
  Vec best;
  if (ident == "all") { double g2 = rmax2(Sh - V0 - V1, 0); best = {V0, V1, g2}; }
  else if (ident == "V0+gamma2") {
    const double T = Sh - V1;
    best = argmax_split([&](double g) { return Vfun(rmax2(T - g, 0), V1, g).V; }, rmax2(T, 0), [&](double g) { return Vec{rmax2(T - g, 0), V1, g}; }, Vec{0, V1});
  } else if (ident == "V1+gamma2") {
    const double T = Sh - V0;
    best = argmax_split([&](double g) { return Vfun(V0, rmax2(T - g, 0), g).V; }, rmax2(T, 0), [&](double g) { return Vec{V0, rmax2(T - g, 0), g}; }, Vec{V0, 0});
  } else {
    const double T = rmax2(Sh, 0);
    Vec a = argmax_split([&](double g) { return Vfun(T - g, 0, g).V; }, T, [&](double g) { return Vec{T - g, 0, g}; }, Vec{0});
    Vec b = argmax_split([&](double g) { return Vfun(0, T - g, g).V; }, T, [&](double g) { return Vec{0, T - g, g}; }, Vec{0});
    const double va = Vfun(at(a, 0), at(a, 1), at(a, 2)).V, vb = Vfun(at(b, 0), at(b, 1), at(b, 2)).V;
    if (ISNAN(va) || ISNAN(vb)) Rcpp::stop("missing value where TRUE/FALSE needed");
    best = va >= vb ? a : b;
  }
  VF fin = Vfun(at(best, 0), at(best, 1), at(best, 2));
  out.set("applies", lgl(true)); out.set("identified", str(ident)); out.set("V0", dbl(V0)); out.set("V1", dbl(V1)); out.set("S", dbl(Sh));
  out.set("gamma_h", dbl(sg * std::sqrt(rmax2(at(best, 2), 0)))); out.set("pieces_used", vec(best));
  out.set("Rbar_fit", dbl(Rb0)); out.set("Rbar_null", dbl(Rb1));
  out.set("kappa0", dbl(k0[0])); out.set("kappa0_plain", dbl(k0[1])); out.set("kappa0_jackknifed", lgl(k0[2] == 1));
  out.set("kappa1", dbl(k1[0])); out.set("kappa1_plain", dbl(k1[1])); out.set("kappa1_jackknifed", lgl(k1[2] == 1));
  out.set("gamma_Q_n", dbl(gQn)); out.set("gamma_Q_h", dbl(gQh)); out.set("lambda_Q_n", dbl(lQn)); out.set("lambda_Q_h", dbl(lQh));
  out.set("step", st); out.set("A", vec(Vec{fin.A[0], fin.A[1], fin.A[2]})); out.set("gamma_n", dbl(fin.gn)); out.set("V", dbl(fin.V));
  return out.list();
}

// sort() of up to two doubles: NA and NaN dropped, then ascending; NA past the end
void sort2(double x0, double x1, double& lo, double& hi) {
  Vec v; if (!ISNAN(x0)) v.push_back(x0); if (!ISNAN(x1)) v.push_back(x1);
  if (v.size() == 2 && v[1] < v[0]) std::swap(v[0], v[1]);
  lo = v.size() > 0 ? v[0] : NA_REAL; hi = v.size() > 1 ? v[1] : NA_REAL;
}

}  // namespace

// .interval_line(): the interval of Section 6.5 (raw Wald when the line has a null run or the scale is undefined;
// else the power scale at theta-hat), clipped to the metric's range. Returns its fields in the order the R code set
// them on the line: t, C_hat, theta_hat, scale, theta, lower, upper.
// [[Rcpp::export(.interval_cpp)]]
Rcpp::List interval_cpp(double Rh, double V, double nu, const Rcpp::NumericVector& H1, const Rcpp::NumericVector& H2,
                        const Rcpp::NumericVector& s1, const Rcpp::NumericVector& s2, int h, double W, double at, double sg,
                        const Rcpp::NumericVector& rng, bool any_null, double alpha) {
  const double tq = R::qt(1 - alpha / 2, nu, 1, 0); const std::size_t B = H1.size();
  Vec ch(B), sb(2 * B);
  for (std::size_t i = 0; i < B; ++i) { ch[i] = (H1[i] - H2[i]) / 2 * (s1[i] - s2[i]) / h; sb[i] = s1[i]; sb[B + i] = s2[i]; }
  const double Chat = rmean(ch), sbar = rmean(sb);
  const double u = sg * (Rh - at), Cu = sg * Chat, th = u * Cu / (2 * W * sbar / h);
  double ur0, ur1; sort2(sg * (rng[0] - at), sg * (rng[1] - at), ur0, ur1);
  std::string scale; double theta, lower, upper;
  if (any_null || !R_FINITE(th) || !(u > 0) || !R_FINITE(V)) {
    scale = any_null ? "raw (null run)" : "raw (scale undefined)"; theta = 0;
    lower = Rh - tq * std::sqrt(V); upper = Rh + tq * std::sqrt(V);
  } else {
    auto g = [&](double x) { return std::fabs(1 - th) < 1e-12 ? std::log(x) : (rpow(x, 1 - th) - 1) / (1 - th); };
    auto ginv = [&](double v) {
      if (std::fabs(1 - th) < 1e-12) return std::exp(v);
      const double z = 1 + (1 - th) * v;
      if (z <= 0) return th < 1 ? ur0 : ur1;
      return rpow(z, 1 / (1 - th));
    };
    const double half = tq * rpow(u, -th) * std::sqrt(V);
    const double lo = ginv(g(u) - half), hi = ginv(g(u) + half);
    scale = "theta"; theta = th;
    sort2(at + sg * lo, at + sg * hi, lower, upper);
  }
  lower = rmax2(lower, rng[0]); upper = rmin2(upper, rng[1]);
  return Rcpp::List::create(Rcpp::Named("t") = tq, Rcpp::Named("C_hat") = Chat, Rcpp::Named("theta_hat") = th, Rcpp::Named("scale") = scale,
                            Rcpp::Named("theta") = theta, Rcpp::Named("lower") = lower, Rcpp::Named("upper") = upper);
}

// .score_line(): `base` holds the line's first fields as R made them (model, metric, n, h, R0, B, RQ); the rest are
// the stored runs of the line (one model, one metric), cut to the first B sweeps and RQ synthetic datasets.
// [[Rcpp::export(.score_line_cpp)]]
Rcpp::List score_line_cpp(const Rcpp::List& base, const Rcpp::NumericVector& fe_, const Rcpp::LogicalVector& fnull_, double nc,
                          bool loo, int K, const Rcpp::NumericVector& H1_, const Rcpp::NumericVector& H2_,
                          const Rcpp::LogicalVector& o1_, const Rcpp::LogicalVector& o2_, const Rcpp::NumericVector& s1,
                          const Rcpp::NumericVector& s2, const Rcpp::NumericVector& Rs_, const Rcpp::NumericVector& S1_,
                          const Rcpp::NumericVector& S2_, const Rcpp::LogicalVector& fn_, const Rcpp::LogicalVector& hn1_,
                          const Rcpp::LogicalVector& hn2_, SEXP contrib, SEXP perms, const Rcpp::IntegerVector& obs_count,
                          const Rcpp::NumericVector& obs_sum, const Rcpp::NumericVector& full_contrib, double at, double sg,
                          const Rcpp::NumericVector& rng, double alpha) {
  const int n = Rcpp::as<int>(base["n"]), h = Rcpp::as<int>(base["h"]), R0 = Rcpp::as<int>(base["R0"]), B = Rcpp::as<int>(base["B"]);
  OList d;
  const char* first[] = {"model", "metric", "n", "h", "R0", "B", "RQ"};
  for (const char* f : first) d.set(f, base[f]);
  d.set("exists", lgl(false)); d.set("withheld", lgl(false)); d.set("reason", str("")); d.set("regimes", Rcpp::CharacterVector::create(NA_STRING));
  for (const char* f : {"estimate", "V_haven", "V_one", "lower", "upper", "df"}) d.set(f, dbl(NA_REAL));
  d.set("scale", Rcpp::CharacterVector::create(NA_STRING));
  for (const char* f : {"theta", "W", "kappa_hat", "N_hat", "coef_ratio"}) d.set(f, dbl(NA_REAL));
  auto fail = [&](const char* why) { d.set("reason", str(why)); return d.list(); };

  // full runs
  Vec fe(fe_.begin(), fe_.end());
  for (double v : fe) if (!R_FINITE(v)) return fail("the estimate is undefined on the full data");
  const double Rh = rmean(fe); d.set("estimate", dbl(Rh)); d.set("full_estimates", fe_);
  const double Nh = R0 >= 2 ? rvar(fe) : 0; d.set("N_hat", dbl(Nh));
  // coefficients against a half's training size
  const double mh = loo ? (double) (h - 1) : (double) ((K - 1) * h) / K;
  if (R_FINITE(nc)) d.set("coef_ratio", dbl(nc / mh));
  // half-sample statistic
  Vec H1(H1_.begin(), H1_.end()), H2(H2_.begin(), H2_.end());
  if (R_FINITE(nc) && nc > mh) return fail("the number of coefficients exceeds the training size of a half");
  for (double v : H1) if (!R_FINITE(v)) return fail("the estimate is undefined on some half");
  for (double v : H2) if (!R_FINITE(v)) return fail("the estimate is undefined on some half");
  Vec w(B); for (int i = 0; i < B; ++i) { double dd = H1[i] - H2[i]; w[i] = dd * dd / 2; }
  const double W = rmean(w); d.set("W", dbl(W)); d.set("w", vec(w));
  if (!(W > 0)) return fail("W = 0: every half gives the same estimate");
  // paired ratio and its jackknife
  const int RQ = Rs_.size(); std::vector<int> ok(RQ); int nok = 0;
  for (int i = 0; i < RQ; ++i) { ok[i] = R_FINITE(Rs_[i]) && R_FINITE(S1_[i]) && R_FINITE(S2_[i]); nok += ok[i]; }
  d.set("RQ_used", Rcpp::wrap(nok));
  if (nok < 3) return fail("fewer than three synthetic datasets have all three runs defined");
  Vec Rs, S1, S2; std::vector<int> fn, hn1, hn2;
  for (int i = 0; i < RQ; ++i) if (ok[i]) { Rs.push_back(Rs_[i]); S1.push_back(S1_[i]); S2.push_back(S2_[i]); fn.push_back(fn_[i]); hn1.push_back(hn1_[i]); hn2.push_back(hn2_[i]); }
  Rcpp::NumericMatrix Bl(nok, 2); for (int i = 0; i < nok; ++i) { Bl(i, 0) = S1[i]; Bl(i, 1) = S2[i]; }
  Rcpp::List pr = ratio_jack(Rcpp::NumericVector(Rs.begin(), Rs.end()), Bl);
  const double kt = pr["kt"], khat = pr["khat_raw"];
  if (!R_FINITE(kt) || kt <= 0) return fail("the working model's variance is zero at some size");
  d.set("kappa_tilde", dbl(kt)); d.set("kappa_jack", dbl(khat)); d.set("rho", pr["rho"]); d.set("zeta", pr["zeta"]);
  const double kappa_hat = (R_FINITE(khat) && khat > 0) ? khat : kt; d.set("kappa_hat", dbl(kappa_hat));
  Rcpp::NumericVector e = pr["e"]; const double sigma2_kappa = rvar(Vec(e.begin(), e.end())); d.set("sigma2_kappa", dbl(sigma2_kappa));
  // two regimes, or one
  std::vector<int> o1 = lgl_of(o1_), o2 = lgl_of(o2_);
  Rcpp::List two = two_regime(H1, H2, o1, o2, w, Rs, S1, S2, fn, hn1, hn2);
  d.set("two_regime", two);
  const bool applies = Rcpp::as<bool>(two["applies"]);
  double V_one;
  if (applies) { d.set("regimes", str("two")); V_one = Rcpp::as<double>(two["V"]); } else { d.set("regimes", str("one")); V_one = W * kappa_hat; }
  d.set("V_one", dbl(V_one));
  // the variance of the reported estimate
  const double Vh = rmax2(V_one - Nh, 0) + Nh / R0; d.set("V_haven", dbl(Vh));
  d.set("hs", dbl(rmax2(W * h / n - Nh, 0) + Nh / R0));
  d.set("exists", lgl(true));

  // degrees of freedom (.df_line())
  Rcpp::NumericVector lbar;
  if (!Rf_isNull(contrib)) {
    d.set("lbar_from", str("first B sweeps"));
    lbar = lbar_cpp(Rcpp::NumericVector(contrib), Rcpp::IntegerMatrix(perms), B, h, n);
  } else {
    d.set("lbar_from", str("all stored sweeps")); lbar = Rcpp::NumericVector(n);
    for (int i = 0; i < n; ++i) lbar[i] = obs_count[i] > 0 ? obs_sum[i] / obs_count[i] : NA_REAL;
  }
  Vec lb(lbar.begin(), lbar.end());
  const double kurtH = kurt5(lb);
  const double t_w = rvar(w) / (B * (W * W));
  const double t_k = sigma2_kappa / nok;
  double t_s; {
    const double a1 = (kurtH - (double) (n - 3) / (n - 1)) / n, a2 = 2.0 / n;
    if (ISNAN(a1) && ISNAN(a2)) t_s = R_NegInf; else if (ISNAN(a1)) t_s = a2; else if (ISNAN(a2)) t_s = a1; else t_s = rmax2(a1, a2);
  }
  double s2v = t_w + t_k + t_s;
  double nr_s = 0, nr_m = 0;
  if (applies) {
    Rcpp::List stp = two["step"];
    Rcpp::NumericVector nr = null_rate_df_terms_cpp(stp["Y"], stp["Y_n"], stp["r"], stp["s_Q"], stp["lambda_n"], stp["w_n"],
                                                    two["A"], two["V"], two["p01"], two["p11"], B);
    nr_s = nr[0]; nr_m = nr[1];
    long double snr = 0; snr += nr_s; snr += nr_m; s2v = s2v + (double) snr;
  }
  const double a = V_one / Vh, bb = (1 - 1.0 / R0) * Nh / Vh;
  double vN = 0, c_hat = 0, v_g = 0;
  if (R0 >= 2 && Nh > 0) {
    Rcpp::NumericMatrix Cs(R0, n);
    for (int r = 0; r < R0; ++r) {
      long double s = 0; for (int i = 0; i < n; ++i) s += full_contrib[r + (R_xlen_t) R0 * i]; s /= n; const double rm = (double) s;
      for (int i = 0; i < n; ++i) Cs(r, i) = full_contrib[r + (R_xlen_t) R0 * i] - rm + fe[r];
    }
    Rcpp::IntegerVector all = Rcpp::seq_len(R0);
    Rcpp::NumericVector g = gfun_cpp(Cs, fe_, all);
    vN = Nh * Nh / R0 * (kurt_moment(fe) - (double) (R0 - 3) / (R0 - 1));
    const double ml = rmean_narm(lb); Vec u(n);
    for (int i = 0; i < n; ++i) { double dd = lb[i] - ml; u[i] = dd * dd; }
    const double mu_u = rmean_narm(u); for (int i = 0; i < n; ++i) u[i] = u[i] / mu_u - 1;
    Vec ug(n); for (int i = 0; i < n; ++i) ug[i] = u[i] * g[i] / Nh;
    c_hat = rmean_narm(ug);
    const int nA = R0 / 2, nB = R0 - nA;
    if (nA >= 2 && nB >= 2) {
      Rcpp::IntegerVector hA = Rcpp::seq_len(nA), hB(nB); for (int i = 0; i < nB; ++i) hB[i] = nA + 1 + i;
      Rcpp::NumericVector gA = gfun_cpp(Cs, fe_, hA), gB = gfun_cpp(Cs, fe_, hB);
      const double NA_ = rvar(Vec(fe.begin(), fe.begin() + nA)), NB_ = rvar(Vec(fe.begin() + nA, fe.end()));
      Vec pg(n); for (int i = 0; i < n; ++i) pg[i] = (gA[i] - NA_) * (gB[i] - NB_);
      v_g = rmean(pg) / (Nh * Nh);
    } else v_g = NA_REAL;
    d.set("g", g);
  }
  const double s2W = t_s;
  double s2H;
  if (R0 >= 2 && Nh > 0) {
    const double vg = R_FINITE(v_g) ? v_g : 0;
    s2H = a * a * (s2v - s2W) + bb * bb * vN / (Nh * Nh) + rmax2(a * a * s2W + (bb * bb * vg - 2 * a * bb * c_hat) / n, 0);
  } else s2H = s2v;
  Rcpp::NumericVector dt = Rcpp::NumericVector::create(t_w, t_k, t_s, nr_s, nr_m, s2v, a, bb, vN, c_hat, v_g, s2H, kurtH);
  dt.attr("names") = Rcpp::CharacterVector::create("monte_carlo_W", "monte_carlo_kappa", "sampling_W", "null_rate_sampling", "null_rate_monte_carlo",
                                                   "s2", "a", "b", "v_N", "c_hat", "v_g", "s2_haven", "kurt_H");
  d.set("df_terms", dt); d.set("lbar", lbar);
  const double df = rmax2(1, 2 / s2H); d.set("df", dbl(df));

  // interval
  const bool any_null = any_true(lgl_of(fnull_)) || any_true(o1) || any_true(o2);
  Rcpp::List iv = interval_cpp(Rh, Vh, df, H1_, H2_, s1, s2, h, W, at, sg, rng, any_null, alpha);
  const char* ivf[] = {"t", "C_hat", "theta_hat", "scale", "theta", "lower", "upper"};
  for (const char* f : ivf) d.set(f, iv[f]);
  return d.list();
}
