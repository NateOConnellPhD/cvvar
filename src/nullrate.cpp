// The two-regime null-rate step in C++.
// H(y, r) = Phi(y) - Phi2(y, y; -r / (1 - r)), Phi2 at equal arguments by Plackett's identity,
// Phi2(y, y; rho) = Phi(y)^2 - integral over u in (asin rho, 0) of exp(-y^2 / (1 + sin u)) / (2 pi),
// integrated by adaptive Gauss-Kronrod (7-15) to relative tolerance 1e-13.

#include "no_fma.h"
#include <Rcpp.h>
#include <Rmath.h>
#include <cmath>

namespace {

const double XGK[8] = {0.991455371120812639206854697526329, 0.949107912342758524526189684047851, 0.864864423359769072789712788640926,
                       0.741531185599394439863864773280788, 0.586087235467691130294144845693013, 0.405845151377397166906606412076961,
                       0.207784955007898467600689403773245, 0.000000000000000000000000000000000};
const double WGK[8] = {0.022935322010529224963732008058970, 0.063092092629978553290700663189204, 0.104790010322250183839876322541518,
                       0.140653259715525918745189590510238, 0.169004726639267902826583426598550, 0.190350578064785409913256402421014,
                       0.204432940075298892414161999234649, 0.209482141084727828012999174891714};
const double WG[4] = {0.129484966168869693270611432679082, 0.279705391489276667901467771423780, 0.381830050505118944950369775488975,
                      0.417959183673469387755102040816327};

template <class F> void gk15(F f, double a, double b, double& res, double& err) {
  double c = 0.5 * (a + b), hl = 0.5 * (b - a), fc = f(c), rk = fc * WGK[7], rg = fc * WG[3];
  for (int j = 0; j < 7; ++j) {
    double dx = hl * XGK[j], f1 = f(c - dx), f2 = f(c + dx);
    rk += WGK[j] * (f1 + f2);
    if (j % 2 == 1) rg += WG[j / 2] * (f1 + f2);
  }
  res = rk * hl; err = std::fabs((rk - rg) * hl);
}
// Adaptive bisection with a global absolute target: a subinterval is accepted when its error estimate is within its
// share (by width) of the target. Terminates: the target is fixed from the whole-interval estimate.
template <class F> double adapt_rec(F f, double a, double b, double target_per_width, int depth) {
  double r, e; gk15(f, a, b, r, e);
  if (e <= target_per_width * (b - a) || depth >= 30) return r;
  double c = 0.5 * (a + b);
  return adapt_rec(f, a, c, target_per_width, depth + 1) + adapt_rec(f, c, b, target_per_width, depth + 1);
}
template <class F> double adapt(F f, double a, double b, double rel_tol) {
  double r, e; gk15(f, a, b, r, e);
  double target = std::max(rel_tol * std::fabs(r), 1e-300);
  if (e <= target) return r;
  return adapt_rec(f, a, b, target / (b - a), 0);
}

double pbvn_eq(double y, double rho) {
  double P = R::pnorm(y, 0, 1, 1, 0);
  if (rho == 0) return P * P;
  if (rho <= -1) return std::max(0.0, 2 * P - 1);
  auto f = [y](double u) { return std::exp(-y * y / (1 + std::sin(u))) / (2 * M_PI); };
  return P * P - adapt(f, std::asin(rho), 0.0, 1e-13);
}
inline double dbvn_eq(double y, double rho) { return std::exp(-y * y / (1 + rho)) / (2 * M_PI * std::sqrt(1 - rho * rho)); }
double H(double y, double r) {
  if (r == 0) return R::pnorm(y, 0, 1, 1, 0) * R::pnorm(-y, 0, 1, 1, 0);
  if (r >= 0.5) return std::min(R::pnorm(y, 0, 1, 1, 0), R::pnorm(-y, 0, 1, 1, 0));
  return R::pnorm(y, 0, 1, 1, 0) - pbvn_eq(y, -r / (1 - r));
}
inline double sgn(double v) { return (v > 0) - (v < 0); }
double H_y(double y, double r) { double f = r >= 0.5 ? -sgn(y) : 1 - 2 * R::pnorm(y / std::sqrt(1 - 2 * r), 0, 1, 1, 0); return R::dnorm(y, 0, 1, 0) * f; }
double H_r(double y, double r) { return r >= 0.5 ? 0.0 : dbvn_eq(y, -r / (1 - r)) / ((1 - r) * (1 - r)); }

}  // namespace

// [[Rcpp::export(.pbvn_eq)]]
double pbvn_eq_r(double y, double rho) { return pbvn_eq(y, rho); }
// [[Rcpp::export(.dbvn_eq)]]
double dbvn_eq_r(double y, double rho) { return dbvn_eq(y, rho); }
// [[Rcpp::export(.H)]]
double H_r_export(double y, double r) { return H(y, r); }
// [[Rcpp::export(.H_y)]]
double H_y_r(double y, double r) { return H_y(y, r); }
// [[Rcpp::export(.H_r)]]
double H_r_r(double y, double r) { return H_r(y, r); }

// Steps 1 to 4 of Section 5a.
// [[Rcpp::export(.null_rate_step)]]
Rcpp::List null_rate_step(double p01, double p11, double s_Q, bool split_two_fitted) {
  double lam_h = p11 + p01 / 2, Y = R::qnorm(lam_h, 0, 1, 1, 0), r; std::string kase;
  if (p01 / 2 <= lam_h * (1 - lam_h)) { r = 0; kase = "zero"; }
  else if (p11 == 0 || !split_two_fitted) { r = 0.5; kase = "half"; }
  else {
    double lo = 0, hi = 0.5;
    while (hi - lo > 1e-10) { double mid = (lo + hi) / 2; if (H(Y, mid) - p01 / 2 < 0) lo = mid; else hi = mid; }
    r = (lo + hi) / 2; kase = "root";
  }
  double Yn = Y + s_Q / std::sqrt(1 - r), lam_n = R::pnorm(Yn, 0, 1, 1, 0), w_n = H(Yn, r), lm = R::pnorm(Y + s_Q, 0, 1, 1, 0);
  return Rcpp::List::create(Rcpp::Named("lambda_h") = lam_h, Rcpp::Named("Y") = Y, Rcpp::Named("r") = r, Rcpp::Named("r_case") = kase,
                            Rcpp::Named("s_Q") = s_Q, Rcpp::Named("Y_n") = Yn, Rcpp::Named("lambda_n") = lam_n, Rcpp::Named("w_n") = w_n,
                            Rcpp::Named("lambda_n_unadjusted") = lm, Rcpp::Named("w_n_unadjusted") = lm * (1 - lm));
}

// The two null-rate terms of the degrees of freedom, relative to V^2.
// [[Rcpp::export(.null_rate_df_terms_cpp)]]
Rcpp::NumericVector null_rate_df_terms_cpp(double Y, double Yn, double r, double sQ, double lambda_n, double w_n,
                                           const Rcpp::NumericVector& A, double V, double p01, double p11, int B) {
  double fac = r >= 0.5 ? -sgn(Yn) : 1 - 2 * R::pnorm(Yn / std::sqrt(1 - 2 * r), 0, 1, 1, 0);
  double Psi_w = A[1] - A[0] + fac * A[2];
  double sampling = (Psi_w / V) * (Psi_w / V) * (w_n - lambda_n * (1 - lambda_n));
  auto dV = [&](double i01, double i11) {
    double dY = (i11 + i01 / 2) / R::dnorm(Y, 0, 1, 0);
    double dr = (r == 0 || r >= 0.5) ? 0 : (i01 / 2 - H_y(Y, r) * dY) / H_r(Y, r);
    double dYn = dY + sQ * dr / (2 * std::pow(1 - r, 1.5));
    return (A[1] - A[0]) * R::dnorm(Yn, 0, 1, 0) * dYn + A[2] * (H_y(Yn, r) * dYn + H_r(Yn, r) * dr);
  };
  double g1 = dV(1, 0), g2 = dV(0, 1);
  double q = g1 * g1 * p01 * (1 - p01) - 2 * g1 * g2 * p01 * p11 + g2 * g2 * p11 * (1 - p11);
  return Rcpp::NumericVector::create(Rcpp::Named("sampling") = sampling, Rcpp::Named("monte_carlo") = q / (B * V * V));
}
