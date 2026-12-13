// Scoring held-out predictions with the built-in metrics, shared by src/metrics.cpp and the block engine.
#ifndef CVVAR_SCORE_CORE_H
#define CVVAR_SCORE_CORE_H
#include <Rcpp.h>
#include <vector>
#include <algorithm>
#include <cmath>
// The core, on plain arrays: returns the AUC (NaN if no fold has both classes) and fills contrib.
inline double auc_core(const double* p, const int* y, const int* fold, int N, int K, std::vector<double>& contrib, double& numer_out, double& denom_out) {
  std::vector<std::vector<int>> idx(K);
  for (int i = 0; i < N; ++i) idx[fold[i] - 1].push_back(i);
  std::vector<double> count(N, 0.0), npart(N, 0.0);
  double numer = 0.0, denom = 0.0;
  for (int k = 0; k < K; ++k) {
    std::vector<int>& ii = idx[k];
    if (ii.empty()) continue;
    double n1 = 0, n0 = 0;
    for (int i : ii) { if (y[i] == 1) n1 += 1; else n0 += 1; }
    if (n1 == 0 || n0 == 0) continue;
    std::sort(ii.begin(), ii.end(), [p](int a, int b) { return p[a] < p[b]; });
    double cum0 = 0, cum1 = 0;
    std::size_t s = 0;
    while (s < ii.size()) {
      std::size_t e = s;
      double g0 = 0, g1 = 0;
      while (e < ii.size() && p[ii[e]] == p[ii[s]]) { if (y[ii[e]] == 1) g1 += 1; else g0 += 1; ++e; }
      for (std::size_t t = s; t < e; ++t) {
        const int i = ii[t];
        if (y[i] == 1) { count[i] = cum0 + 0.5 * g0; npart[i] = n0; numer += count[i]; }
        else           { count[i] = (n1 - cum1 - g1) + 0.5 * g1; npart[i] = n1; }
      }
      cum0 += g0; cum1 += g1;
      s = e;
    }
    denom += n1 * n0;
  }
  contrib.assign(N, NA_REAL); numer_out = numer; denom_out = denom;
  if (!(denom > 0)) return NA_REAL;
  double auc = numer / denom;
  for (int i = 0; i < N; ++i) contrib[i] = (count[i] - npart[i] * auc) / denom * N;
  return auc;
}

// ---- scoring one run with the built-in metrics --------------------------------------------------------------
// R's mean(): long double sum, divided, then corrected by the mean residual.
inline double r_mean(const std::vector<double>& x) {
  const std::size_t n = x.size(); long double s = 0.0L; for (double v : x) s += v; s /= (long double) n;
  if (R_finite((double) s)) { long double t = 0.0L; for (double v : x) t += (v - s); s += t / (long double) n; }
  return (double) s;
}
// sample variance of the finite values, NA with fewer than three
inline double vfin(const std::vector<double>& x) {
  std::vector<double> f; f.reserve(x.size()); for (double v : x) if (R_finite(v)) f.push_back(v);
  const std::size_t n = f.size(); if (n < 3) return NA_REAL;
  double m = r_mean(f); long double ss = 0.0L; for (double v : f) ss += (v - m) * (v - m);
  return (double) (ss / (long double) (n - 1));
}


// PR-AUC (average precision) within folds, pooled over cases: each case's precision counts the observations of its
// fold whose predictions are at least its own (ties included); AP is the mean over all cases. Contributions: the
// empirical influence of each observation, N times the derivative of AP in its weight, plus AP (mean = AP).
inline double prauc_core(const double* p, const double* y, const int* fold, int N, int K, std::vector<double>& contrib) {
  std::vector<std::vector<int>> idx(K); for (int i = 0; i < N; ++i) idx[fold[i] - 1].push_back(i);
  int n1 = 0; for (int i = 0; i < N; ++i) if (y[i] == 1) ++n1;
  contrib.assign(N, NA_REAL);
  if (n1 == 0) return NA_REAL;
  std::vector<double> A(N, 0.0), S(N, 0.0), P1(N, 0.0), P2(N, 0.0);   // P1, P2: sums over cases of the fold with p_i <= p_m
  long double num = 0;
  for (int k = 0; k < K; ++k) {
    std::vector<int>& ii = idx[k]; if (ii.empty()) continue;
    std::sort(ii.begin(), ii.end(), [p](int a, int b) { return p[a] < p[b]; });
    const int nk = ii.size(); int ck = 0; for (int i : ii) if (y[i] == 1) ++ck;
    // ascending tie groups: below = observations with smaller p, cbelow = cases with smaller p
    int below = 0, cbelow = 0; std::size_t s = 0; double c1 = 0, c2 = 0;
    std::vector<std::pair<std::size_t, std::size_t>> groups;
    while (s < ii.size()) { std::size_t e = s; int gc = 0; while (e < ii.size() && p[ii[e]] == p[ii[s]]) { if (y[ii[e]] == 1) ++gc; ++e; }
      double Sg = nk - below, Tg = ck - cbelow;
      for (std::size_t t = s; t < e; ++t) { int i = ii[t]; S[i] = Sg; if (y[i] == 1) { A[i] = Tg / Sg; num += A[i]; c1 += 1.0 / Sg; c2 += A[i] / Sg; } }
      for (std::size_t t = s; t < e; ++t) { P1[ii[t]] = c1; P2[ii[t]] = c2; }
      below += (int) (e - s); cbelow += gc; s = e; }
  }
  double ap = (double) (num / n1);
  for (int m = 0; m < N; ++m) {
    double ym = y[m] == 1 ? 1.0 : 0.0;
    double dnum = ym * A[m] + ym * P1[m] - P2[m];
    contrib[m] = ap + N * (dnum - ap * ym) / n1;
  }
  return ap;
}

inline bool is_pairwise(int code) { return code == 3 || code == 15 || code == 16 || code == 27; }

// Score one model's complete predictions p (length N) of one run: for each metric code (and its parameter), the
// estimate (NA if undefined), whether defined, the variance of the contributions, and the contributions; and the number
// of null folds. Codes: 1 brier, 2 logloss, 3 auc, 4 mse, 5 mae, 6 r2, 7 misclass, 8 accuracy, 9 sensitivity,
// 10 specificity, 11 balanced accuracy, 12 precision, 13 F1, 14 MCC, 15 Gini (2 AUC - 1), 16 ranking loss (1 - AUC),
// 17 absolute error, 18 spherical score, 19 RMSE, 20 Huber (delta), 21 pinball (tau), 22 log-cosh, 23 MSLE, 24 MAPE,
// 25 Poisson deviance, 26 Gamma deviance, 27 PR-AUC. Thresholds: the class is 1 when p > threshold.
// Metrics that are functions of averages carry their linearized contributions (mean = estimate).
struct RunScore { std::vector<double> est, s2; std::vector<char> def; std::vector<std::vector<double>> contrib; int n_null; };
inline RunScore score_one(const double* p, const double* y, const int* folds, int N, int K, const int* codes, const double* par, int M,
                          bool binary, double eps, double lo, double hi, bool keep_contrib) {
  RunScore R; R.est.assign(M, NA_REAL); R.s2.assign(M, NA_REAL); R.def.assign(M, 0); if (keep_contrib) R.contrib.assign(M, std::vector<double>());
  std::vector<double> pc(N), l(N); std::vector<int> yi(N);
  for (int i = 0; i < N; ++i) { pc[i] = binary ? std::min(std::max(p[i], eps), 1.0 - eps) : p[i]; yi[i] = (int) y[i]; }
  std::vector<int> cnt(K, 0); std::vector<double> first(K, 0.0); std::vector<char> same(K, 1);
  for (int i = 0; i < N; ++i) { int k = folds[i] - 1; double v = pc[i]; if (cnt[k] == 0) first[k] = v; else if (v != first[k]) same[k] = 0; cnt[k]++; }
  int nf = 0; for (int k = 0; k < K; ++k) if (cnt[k] > 1 && same[k] && first[k] > lo && first[k] < hi) ++nf;
  R.n_null = nf;
  double ybar = 0.0; { std::vector<double> yy(y, y + N); ybar = r_mean(yy); }
  auto mean_of = [&](auto f) { long double s = 0; for (int i = 0; i < N; ++i) s += f(i); return (double) (s / N); };
  for (int j = 0; j < M; ++j) {
    double e = NA_REAL; bool ok = true; const double th = par[j];
    switch (codes[j]) {
    case 1: for (int i = 0; i < N; ++i) { double d = y[i] - pc[i]; l[i] = d * d; } e = r_mean(l); break;
    case 2: for (int i = 0; i < N; ++i) l[i] = -(y[i] * std::log(pc[i]) + (1 - y[i]) * std::log(1 - pc[i])); e = r_mean(l); break;
    case 3: case 15: case 16: { double nu, de; e = auc_core(pc.data(), yi.data(), folds, N, K, l, nu, de); ok = R_finite(e);
      if (ok && codes[j] == 15) { e = 2 * e - 1; for (double& v : l) v *= 2; }
      if (ok && codes[j] == 16) { e = 1 - e; for (double& v : l) v = -v; }
      break; }
    case 4: for (int i = 0; i < N; ++i) { double d = y[i] - p[i]; l[i] = d * d; } e = r_mean(l); break;
    case 5: for (int i = 0; i < N; ++i) l[i] = std::abs(y[i] - p[i]); e = r_mean(l); break;
    case 6: {
      std::vector<double> d2(N), e2(N);
      for (int i = 0; i < N; ++i) { d2[i] = (y[i] - ybar) * (y[i] - ybar); e2[i] = (y[i] - p[i]) * (y[i] - p[i]); }
      double sd2 = r_mean(d2), mse = r_mean(e2);
      if (!(sd2 > 0)) { ok = false; break; }
      long double se2 = 0.0L, sdd = 0.0L; for (int i = 0; i < N; ++i) { se2 += e2[i]; sdd += d2[i]; }
      e = 1.0 - (double) (se2 / sdd);
      for (int i = 0; i < N; ++i) l[i] = -(e2[i] - mse) / sd2 + mse / (sd2 * sd2) * (d2[i] - sd2);
      break; }
    case 7: for (int i = 0; i < N; ++i) l[i] = ((p[i] > th ? 1 : 0) != yi[i]) ? 1.0 : 0.0; e = r_mean(l); break;
    case 8: for (int i = 0; i < N; ++i) l[i] = ((p[i] > th ? 1 : 0) == yi[i]) ? 1.0 : 0.0; e = r_mean(l); break;
    case 9: case 10: case 11: case 12: case 13: case 14: {
      // averages: a = mean(y h), b = mean(h), c = mean(y), with h the predicted class
      std::vector<double> h(N); for (int i = 0; i < N; ++i) h[i] = p[i] > th ? 1.0 : 0.0;
      double a = mean_of([&](int i) { return y[i] * h[i]; }), b = mean_of([&](int i) { return h[i]; }), c = mean_of([&](int i) { return y[i]; });
      const int code = codes[j];
      if (code == 9 || code == 11) { if (!(c > 0)) { ok = false; break; } }
      if (code == 10 || code == 11) { if (!(c < 1)) { ok = false; break; } }
      double sens = c > 0 ? a / c : NA_REAL, spec = c < 1 ? (1 - b - c + a) / (1 - c) : NA_REAL;
      if (code == 9) { e = sens; for (int i = 0; i < N; ++i) l[i] = sens + (y[i] * h[i] - sens * y[i]) / c; }
      else if (code == 10) { e = spec; for (int i = 0; i < N; ++i) { double u = (1 - y[i]) * (1 - h[i]), v = 1 - y[i]; l[i] = spec + (u - spec * v) / (1 - c); } }
      else if (code == 11) { e = (sens + spec) / 2;
        for (int i = 0; i < N; ++i) { double cs = sens + (y[i] * h[i] - sens * y[i]) / c, cp = spec + ((1 - y[i]) * (1 - h[i]) - spec * (1 - y[i])) / (1 - c); l[i] = (cs + cp) / 2; } }
      else if (code == 12) { if (!(b > 0)) { ok = false; break; } e = a / b; for (int i = 0; i < N; ++i) l[i] = e + (y[i] * h[i] - e * h[i]) / b; }
      else if (code == 13) { if (!(b + c > 0)) { ok = false; break; } e = 2 * a / (b + c);
        for (int i = 0; i < N; ++i) l[i] = e + (2 * (y[i] * h[i] - a) - e * ((h[i] - b) + (y[i] - c))) / (b + c); }
      else { double D2 = b * (1 - b) * c * (1 - c); if (!(D2 > 0)) { ok = false; break; } double D = std::sqrt(D2), Nn = a - b * c; e = Nn / D;
        double da = 1 / D, db = -c / D - Nn / (2 * D) * (1 - 2 * b) / (b * (1 - b)), dc = -b / D - Nn / (2 * D) * (1 - 2 * c) / (c * (1 - c));
        for (int i = 0; i < N; ++i) l[i] = e + da * (y[i] * h[i] - a) + db * (h[i] - b) + dc * (y[i] - c); }
      break; }
    case 17: for (int i = 0; i < N; ++i) l[i] = std::abs(y[i] - pc[i]); e = r_mean(l); break;
    case 18: for (int i = 0; i < N; ++i) { double q = pc[i], py = yi[i] == 1 ? q : 1 - q; l[i] = py / std::sqrt(q * q + (1 - q) * (1 - q)); } e = r_mean(l); break;
    case 19: { for (int i = 0; i < N; ++i) { double d = y[i] - p[i]; l[i] = d * d; } double m = r_mean(l); if (!(m > 0)) { ok = false; break; }
      e = std::sqrt(m); for (int i = 0; i < N; ++i) l[i] = e + (l[i] - m) / (2 * e); break; }
    case 20: for (int i = 0; i < N; ++i) { double a = std::abs(y[i] - p[i]); l[i] = a <= th ? 0.5 * a * a : th * (a - 0.5 * th); } e = r_mean(l); break;
    case 21: for (int i = 0; i < N; ++i) { double d = y[i] - p[i]; l[i] = d >= 0 ? th * d : (th - 1) * d; } e = r_mean(l); break;
    case 22: for (int i = 0; i < N; ++i) { double x = std::abs(p[i] - y[i]); l[i] = x + std::log1p(std::exp(-2 * x)) - M_LN2; } e = r_mean(l); break;
    case 23: for (int i = 0; i < N; ++i) { if (!(y[i] > -1 && p[i] > -1)) { ok = false; break; } double d = std::log1p(y[i]) - std::log1p(p[i]); l[i] = d * d; } if (ok) e = r_mean(l); break;
    case 24: for (int i = 0; i < N; ++i) { if (y[i] == 0) { ok = false; break; } l[i] = std::abs(y[i] - p[i]) / std::abs(y[i]); } if (ok) e = r_mean(l); break;
    case 25: for (int i = 0; i < N; ++i) { if (!(p[i] > 0 && y[i] >= 0)) { ok = false; break; } l[i] = 2 * ((y[i] > 0 ? y[i] * std::log(y[i] / p[i]) : 0.0) - (y[i] - p[i])); } if (ok) e = r_mean(l); break;
    case 26: for (int i = 0; i < N; ++i) { if (!(p[i] > 0 && y[i] > 0)) { ok = false; break; } l[i] = 2 * (-std::log(y[i] / p[i]) + (y[i] - p[i]) / p[i]); } if (ok) e = r_mean(l); break;
    case 27: e = prauc_core(pc.data(), y, folds, N, K, l); ok = R_finite(e); break;
    default: ok = false;
    }
    if (!ok) continue;
    R.est[j] = e; R.def[j] = 1; R.s2[j] = vfin(l);
    if (keep_contrib) R.contrib[j] = l;
  }
  return R;
}
#endif
