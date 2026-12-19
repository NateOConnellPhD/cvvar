// One line of the scorer at depth 2 in C++: R/score.R's .score_line(), .df_line() and .interval_line(), with R's own
// arithmetic (mean() and var() as R computes them, powers through R_pow()), returning the details list with its
// fields in the order the R code created them. The R code is kept in R/score.R as .score_line_r() for checking.

#include "no_fma.h"
#include <Rcpp.h>
#include <Rmath.h>
#include <cfloat>
#include <cmath>
#include <functional>
#include <string>
#include <vector>

Rcpp::List ratio_jack(const Rcpp::NumericVector& Rs, const Rcpp::NumericMatrix& Bl, const Rcpp::NumericVector& cF,
                      const Rcpp::NumericVector& cB);
Rcpp::NumericVector lbar_cpp(const Rcpp::NumericVector& C, const Rcpp::IntegerMatrix& P, int B, int h, int n);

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

// sort() of up to two doubles: NA and NaN dropped, then ascending; NA past the end
void sort2(double x0, double x1, double& lo, double& hi) {
  Vec v; if (!ISNAN(x0)) v.push_back(x0); if (!ISNAN(x1)) v.push_back(x1);
  if (v.size() == 2 && v[1] < v[0]) std::swap(v[0], v[1]);
  lo = v.size() > 0 ? v[0] : NA_REAL; hi = v.size() > 1 ? v[1] : NA_REAL;
}

}  // namespace

// .interval_line(): the interval on the power scale at theta-hat (raw Wald when `any_null` is set or the scale is
// undefined), clipped to the metric's range. haven_score() does not set `any_null`: a null fit enters like any other. Returns its fields in the order the R code set
// them on the line: t, C_hat, theta_hat, scale, theta, lower, upper. The critical value `t` is the t quantile at `nu`,
// or `crit` when it is given (the Cross-run critical value, R/score.R .cross_run_critical()).
// [[Rcpp::export(.interval_cpp)]]
Rcpp::List interval_cpp(double Rh, double V, double nu, const Rcpp::NumericVector& H1, const Rcpp::NumericVector& H2,
                        const Rcpp::NumericVector& s1, const Rcpp::NumericVector& s2, int h, double W, double at, double sg,
                        const Rcpp::NumericVector& rng, bool any_null, double alpha, double crit = NA_REAL) {
  const double tq = ISNAN(crit) ? R::qt(1 - alpha / 2, nu, 1, 0) : crit; const std::size_t B = H1.size();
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

// .score_line(): `base` holds the line's first fields as R made them (model, metric, n, h, R0, aux_runs, B, RQ); the
// rest are the stored runs of the line (one model, one metric), cut to the first B sweeps and RQ synthetic datasets.
// H1, H2: each half's estimate, the mean of its aux_runs runs; s1, s2: the sample variance over a half's observations
// of their contributions averaged over those runs. cw, cF, cB: the corrections of the squares (R/score.R
// .line_inputs()): per sweep (1 / L - 1 / R0) times the mean over the two halves of the sample variance of a half's L
// runs; per synthetic dataset the same for its full-size runs (cF) and for its halves (cB). Empty: no correction.
// [[Rcpp::export(.score_line_cpp)]]
Rcpp::List score_line_cpp(const Rcpp::List& base, const Rcpp::NumericVector& fe_, const Rcpp::LogicalVector& fnull_, double nc,
                          bool loo, int K, const Rcpp::NumericVector& H1_, const Rcpp::NumericVector& H2_,
                          const Rcpp::LogicalVector& o1_, const Rcpp::LogicalVector& o2_, const Rcpp::NumericVector& s1,
                          const Rcpp::NumericVector& s2, const Rcpp::NumericVector& Rs_, const Rcpp::NumericVector& S1_,
                          const Rcpp::NumericVector& S2_, SEXP contrib, SEXP perms, const Rcpp::IntegerVector& obs_count,
                          const Rcpp::NumericVector& obs_sum, double at, double sg,
                          const Rcpp::NumericVector& rng, double alpha, const Rcpp::NumericVector& cw,
                          const Rcpp::NumericVector& cF_, const Rcpp::NumericVector& cB_) {
  const int n = Rcpp::as<int>(base["n"]), h = Rcpp::as<int>(base["h"]), R0 = Rcpp::as<int>(base["R0"]), B = Rcpp::as<int>(base["B"]);
  OList d;
  const char* first[] = {"model", "metric", "n", "h", "R0", "aux_runs", "B", "RQ"};
  for (const char* f : first) d.set(f, base[f]);
  d.set("exists", lgl(false)); d.set("reason", str("")); d.set("null_runs", Rcpp::LogicalVector::create(NA_LOGICAL));
  for (const char* f : {"estimate", "V_haven", "lower", "upper", "df"}) d.set(f, dbl(NA_REAL));
  d.set("scale", Rcpp::CharacterVector::create(NA_STRING));
  for (const char* f : {"theta", "W", "kappa_hat", "N_hat", "coef_ratio"}) d.set(f, dbl(NA_REAL));
  auto fail = [&](const char* why) { d.set("reason", str(why)); return d.list(); };

  // the procedure on the full data: the mean of its R0 runs. N_hat, the sample variance of the R0 runs, estimates the
  // split noise of one run; it is reported and enters nothing below.
  Vec fe(fe_.begin(), fe_.end());
  for (double v : fe) if (!R_FINITE(v)) return fail("the estimate is undefined on the full data");
  const double Rh = rmean(fe); d.set("estimate", dbl(Rh)); d.set("full_estimates", fe_);
  const double Nh = R0 >= 2 ? rvar(fe) : 0; d.set("N_hat", dbl(Nh));
  // a null run: some fold with constant held-out predictions, among the runs on the full data or on a half. It is
  // reported; a null fit enters the squares like any other.
  std::vector<int> o1 = lgl_of(o1_), o2 = lgl_of(o2_);
  d.set("null_runs", lgl(any_true(lgl_of(fnull_)) || any_true(o1) || any_true(o2)));
  // coefficients against a half's training size
  const double mh = loo ? (double) (h - 1) : (double) ((K - 1) * h) / K;
  if (R_FINITE(nc)) d.set("coef_ratio", dbl(nc / mh));
  // half-sample statistic: per sweep half the squared difference of the halves' estimates less the correction; the
  // signed values are averaged as they are
  Vec H1(H1_.begin(), H1_.end()), H2(H2_.begin(), H2_.end());
  if (R_FINITE(nc) && nc > mh) return fail("the number of coefficients exceeds the training size of a half");
  for (double v : H1) if (!R_FINITE(v)) return fail("the estimate is undefined on some half");
  for (double v : H2) if (!R_FINITE(v)) return fail("the estimate is undefined on some half");
  const bool cs = cw.size() == B;
  Vec w(B); for (int i = 0; i < B; ++i) { double dd = H1[i] - H2[i]; w[i] = dd * dd / 2; if (cs) w[i] -= cw[i]; }
  const double W = rmean(w); d.set("W", dbl(W)); d.set("w", vec(w));
  if (!(W > 0)) return fail(cs ? "the half-sample statistic W is not positive" : "W = 0: every half gives the same estimate");
  // the working model's ratio and its jackknife
  const int RQ = Rs_.size(); std::vector<int> ok(RQ); int nok = 0;
  const bool cq = cF_.size() == RQ && cB_.size() == RQ;
  for (int i = 0; i < RQ; ++i) { ok[i] = R_FINITE(Rs_[i]) && R_FINITE(S1_[i]) && R_FINITE(S2_[i]) && (!cq || (R_FINITE(cF_[i]) && R_FINITE(cB_[i]))); nok += ok[i]; }
  d.set("RQ_used", Rcpp::wrap(nok));
  if (nok < 3) return fail("fewer than three synthetic datasets have all three runs defined");
  Vec Rs, S1, S2, cF, cB;
  for (int i = 0; i < RQ; ++i) if (ok[i]) { Rs.push_back(Rs_[i]); S1.push_back(S1_[i]); S2.push_back(S2_[i]); if (cq) { cF.push_back(cF_[i]); cB.push_back(cB_[i]); } }
  Rcpp::NumericMatrix Bl(nok, 2); for (int i = 0; i < nok; ++i) { Bl(i, 0) = S1[i]; Bl(i, 1) = S2[i]; }
  Rcpp::List pr = ratio_jack(Rcpp::NumericVector(Rs.begin(), Rs.end()), Bl, Rcpp::NumericVector(cF.begin(), cF.end()), Rcpp::NumericVector(cB.begin(), cB.end()));
  const double kt = pr["kt"], khat = pr["khat_raw"], An = pr["A"], Dn = pr["D"];
  d.set("kappa_tilde", dbl(kt)); d.set("kappa_jack", dbl(khat)); d.set("rho", pr["rho"]); d.set("zeta", pr["zeta"]);
  d.set("A", dbl(An)); d.set("D", dbl(Dn));
  if (!(An > 0) || !(Dn > 0) || !R_FINITE(kt) || kt <= 0)
    return fail(cq ? "the working model's variance is not positive at some size" : "the working model's variance is zero at some size");
  const bool jack = R_FINITE(khat) && khat > 0;
  const double kappa_hat = jack ? khat : kt; d.set("kappa_hat", dbl(kappa_hat)); d.set("kappa_jackknifed", lgl(jack));
  Rcpp::NumericVector e = pr["e"]; const double sigma2_kappa = rvar(Vec(e.begin(), e.end())); d.set("sigma2_kappa", dbl(sigma2_kappa));
  // the variance of the reported estimate: the half-sample statistic and the ratio are those of the procedure as run
  const double Vh = W * kappa_hat;
  d.set("V_haven", dbl(Vh));
  d.set("hs", dbl(W * h / n));
  d.set("exists", lgl(true));

  // degrees of freedom (.df_line()): the Monte Carlo error of W and of the ratio, and the sampling term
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
  const double s2v = t_w + t_k + t_s;
  Rcpp::NumericVector dt = Rcpp::NumericVector::create(t_w, t_k, t_s, s2v, kurtH);
  dt.attr("names") = Rcpp::CharacterVector::create("monte_carlo_W", "monte_carlo_kappa", "sampling_W", "s2", "kurt_H");
  d.set("df_terms", dt); d.set("lbar", lbar);
  const double df = rmax2(1, 2 / s2v); d.set("df", dbl(df));

  // interval
  Rcpp::List iv = interval_cpp(Rh, Vh, df, H1_, H2_, s1, s2, h, W, at, sg, rng, false, alpha, NA_REAL);
  const char* ivf[] = {"t", "C_hat", "theta_hat", "scale", "theta", "lower", "upper"};
  for (const char* f : ivf) d.set(f, iv[f]);
  return d.list();
}
