// R's exp_rand(), rgamma(), rpois() and rnbinom_mu() (R 4.3 nmath: sexp.c, rgamma.c, rpois.c, rnbinom.c;
// GPL-2 or later, copyright the R Core Team and the R Foundation), on a generator object G with unif_rand() and
// norm_rand() (rrng::MT, or R's own). The arithmetic and the order of the draws are R's.
// R keeps the set-up of rgamma() and rpois() in static variables between calls with the same parameter; here the
// set-up is recomputed at every call. The values it caches are the same either way, and in rpois() with mu < 10 the
// cached table only shortens the search (its starting index min(l, m) never passes the answer, since the cumulative
// probability at floor(mu) - 1 is below 0.458 for mu < 10), so every draw equals R's.
#ifndef CVVAR_RRNG_DIST_H
#define CVVAR_RRNG_DIST_H
#include <cmath>
#include <cfloat>
#include <algorithm>

namespace rrng {

template <class G> double exp_rand(G& g) {
  static const double q[] = { 0.6931471805599453, 0.9333736875190459, 0.9888777961838675, 0.9984959252914960, 0.9998292811061389,
                              0.9999833164100727, 0.9999985691438767, 0.9999998906925558, 0.9999999924734159, 0.9999999995283275,
                              0.9999999999728814, 0.9999999999985598, 0.9999999999999289, 0.9999999999999968, 0.9999999999999999,
                              1.0000000000000000 };
  double a = 0.;
  double u = g.unif_rand();
  while (u <= 0. || u >= 1.) u = g.unif_rand();
  for (;;) { u += u; if (u > 1.) break; a += q[0]; }
  u -= 1.;
  if (u <= q[0]) return a + u;
  int i = 0; double ustar = g.unif_rand(), umin = ustar;
  do { ustar = g.unif_rand(); if (umin > ustar) umin = ustar; i++; } while (u > q[i]);
  return a + umin * q[0];
}

template <class G> double rgamma(G& g, double a, double scale) {
  const double sqrt32 = 5.656854, exp_m1 = 0.36787944117144232159;
  const double q1 = 0.04166669, q2 = 0.02083148, q3 = 0.00801191, q4 = 0.00144121, q5 = -7.388e-5, q6 = 2.4511e-4, q7 = 2.424e-4;
  const double a1 = 0.3333333, a2 = -0.250003, a3 = 0.2000062, a4 = -0.1662921, a5 = 0.1423657, a6 = -0.1367177, a7 = 0.1233795;
  double e, p, q, r, t, u, v, w, x, ret_val;
  if (std::isnan(a) || std::isnan(scale)) return NAN;
  if (a <= 0.0 || scale <= 0.0) { if (scale == 0. || a == 0.) return 0.; return NAN; }
  if (!std::isfinite(a) || !std::isfinite(scale)) return INFINITY;
  if (a < 1.) {
    e = 1.0 + exp_m1 * a;
    for (;;) {
      p = e * g.unif_rand();
      if (p >= 1.0) { x = -std::log((e - p) / a); if (exp_rand(g) >= (1.0 - a) * std::log(x)) break; }
      else { x = std::exp(std::log(p) / a); if (exp_rand(g) >= x) break; }
    }
    return scale * x;
  }
  const double s2 = a - 0.5, s = std::sqrt(s2), d = sqrt32 - s * 12.0;
  t = g.norm_rand(); x = s + 0.5 * t; ret_val = x * x;
  if (t >= 0.0) return scale * ret_val;
  u = g.unif_rand();
  if (d * u <= t * t * t) return scale * ret_val;
  double q0, b, si, c;
  r = 1.0 / a;
  q0 = ((((((q7 * r + q6) * r + q5) * r + q4) * r + q3) * r + q2) * r + q1) * r;
  if (a <= 3.686) { b = 0.463 + s + 0.178 * s2; si = 1.235; c = 0.195 / s - 0.079 + 0.16 * s; }
  else if (a <= 13.022) { b = 1.654 + 0.0076 * s2; si = 1.68 / s + 0.275; c = 0.062 / s + 0.024; }
  else { b = 1.77; si = 0.75; c = 0.1515 / s; }
  if (x > 0.0) {
    v = t / (s + s);
    if (std::fabs(v) <= 0.25) q = q0 + 0.5 * t * t * ((((((a7 * v + a6) * v + a5) * v + a4) * v + a3) * v + a2) * v + a1) * v;
    else q = q0 - s * t + 0.25 * t * t + (s2 + s2) * std::log(1.0 + v);
    if (std::log(1.0 - u) <= q) return scale * ret_val;
  }
  for (;;) {
    e = exp_rand(g); u = g.unif_rand(); u = u + u - 1.0;
    t = u < 0.0 ? b - si * e : b + si * e;
    if (t >= -0.71874483771719) {
      v = t / (s + s);
      if (std::fabs(v) <= 0.25) q = q0 + 0.5 * t * t * ((((((a7 * v + a6) * v + a5) * v + a4) * v + a3) * v + a2) * v + a1) * v;
      else q = q0 - s * t + 0.25 * t * t + (s2 + s2) * std::log(1.0 + v);
      if (q > 0.0) { w = std::expm1(q); if (c * std::fabs(u) <= w * std::exp(e - 0.5 * t * t)) break; }
    }
  }
  x = s + 0.5 * t;
  return scale * x * x;
}

template <class G> double rpois(G& g, double mu) {
  const double a0 = -0.5, a1 = 0.3333333, a2 = -0.2500068, a3 = 0.2000118, a4 = -0.1661269, a5 = 0.1421878, a6 = -0.1384794, a7 = 0.1250060;
  const double one_7 = 0.1428571428571428571, one_12 = 0.0833333333333333333, one_24 = 0.0416666666666666667;
  const double M_1_SQRT_2PI_ = 0.398942280401432677939946059934;
  static const double fact[10] = { 1., 1., 2., 6., 24., 120., 720., 5040., 40320., 362880. };
  double del, difmuk = 0., E = 0., fk = 0., fx, fy, gg, px, py, t, u = 0., v, x, pois = -1.;
  int k, kflag;
  if (!std::isfinite(mu) || mu < 0) return NAN;
  if (mu <= 0.) return 0.;
  if (mu < 10.) {                                     // Case B: inversion with the table of cumulative probabilities
    const int m = std::max(1, (int) mu); int l = 0; double pp[36], p, q, p0; q = p0 = p = std::exp(-mu);
    for (;;) {
      u = g.unif_rand();
      if (u <= p0) return 0.;
      if (l != 0) {
        for (k = (u <= 0.458) ? 1 : std::min(l, m); k <= l; k++) if (u <= pp[k]) return (double) k;
        if (l == 35) continue;
      }
      l++;
      for (k = l; k <= 35; k++) { p *= mu / k; q += p; pp[k] = q; if (u <= q) return (double) k; }
      l = 35;
    }
  }
  const double s = std::sqrt(mu), d = 6. * mu * mu, big_l = std::floor(mu - 1.1484);
  gg = mu + s * g.norm_rand();
  if (gg >= 0.) {
    pois = std::floor(gg);
    if (pois >= big_l) return pois;
    fk = pois; difmuk = mu - fk; u = g.unif_rand();
    if (d * u >= difmuk * difmuk * difmuk) return pois;
  }
  const double omega = M_1_SQRT_2PI_ / s, b1 = one_24 / mu, b2 = 0.3 * b1 * b1, c3 = one_7 * b1 * b2, c2 = b2 - 15. * c3,
               c1 = b1 - 6. * b2 + 45. * c3, c0 = 1. - b1 + 3. * b2 - 15. * c3, c = 0.1069 / mu;
  bool first = gg >= 0.;
  for (;;) {
    if (first) { kflag = 0; first = false; }
    else {
      E = exp_rand(g); u = 2 * g.unif_rand() - 1.;
      t = 1.8 + (std::isnan(E) || std::isnan(u) ? E + u : (u >= 0 ? std::fabs(E) : -std::fabs(E)));
      if (!(t > -0.6744)) continue;
      pois = std::floor(mu + s * t); fk = pois; difmuk = mu - fk; kflag = 1;
    }
    if (pois < 10) { px = -mu; py = std::pow(mu, pois) / fact[(int) pois]; }
    else {
      del = one_12 / fk; del = del * (1. - 4.8 * del * del); v = difmuk / fk;
      if (std::fabs(v) <= 0.25) px = fk * v * v * (((((((a7 * v + a6) * v + a5) * v + a4) * v + a3) * v + a2) * v + a1) * v + a0) - del;
      else px = fk * std::log(1. + v) - difmuk - del;
      py = M_1_SQRT_2PI_ / std::sqrt(fk);
    }
    x = (0.5 - difmuk) / s; x *= x; fx = -0.5 * x; fy = omega * (((c3 * x + c2) * x + c1) * x + c0);
    if (kflag > 0) { if (c * std::fabs(u) <= py * std::exp(px + E) - fy * std::exp(fx + E)) break; }
    else if (fy - u * fy <= py * std::exp(px - fx)) break;
  }
  return pois;
}

template <class G> double rnbinom_mu(G& g, double size, double mu) {
  if (!std::isfinite(mu) || std::isnan(size) || size <= 0 || mu < 0) return NAN;
  if (!std::isfinite(size)) size = DBL_MAX / 2.;
  return (mu == 0) ? 0 : rpois(g, rgamma(g, size, mu / size));
}

}  // namespace rrng
#endif
