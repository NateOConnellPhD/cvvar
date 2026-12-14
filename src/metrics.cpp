// Metrics computed from the held-out predictions of one CV run.

#include "no_fma.h"
#include <Rcpp.h>
#include "score_core.h"
#include <algorithm>
#include <numeric>
#include <vector>

// Within-fold AUC pooled over folds, and each observation's held-out
// contribution.
//
// In each fold every case is compared with every control of the same fold:
// 1 if the case's prediction is larger, 1/2 if tied, 0 otherwise. The AUC is
// the sum of the comparisons over all folds divided by the number of
// within-fold case-control pairs D, the pooled within-fold AUC. An observation's contribution is the sum, over its partners in its
// fold, of the comparison minus the AUC, divided by D and multiplied by the
// number of observations N, so the contributions average to zero and are on
// the scale of the estimate (O'Connell and Speiser, 2026).
// Observations in a fold without both classes have contribution 0.
//
// p: predictions; y: 0/1 outcomes; fold: fold labels 1..K.
// [[Rcpp::export(.auc_folds)]]
Rcpp::List auc_folds(const Rcpp::NumericVector& p, const Rcpp::IntegerVector& y,
                     const Rcpp::IntegerVector& fold, int K) {
  std::vector<double> c; double numer, denom;
  double auc = auc_core(p.begin(), y.begin(), fold.begin(), p.size(), K, c, numer, denom);
  return Rcpp::List::create(Rcpp::Named("auc") = auc, Rcpp::Named("numer") = numer,
                            Rcpp::Named("denom") = denom, Rcpp::Named("contrib") = Rcpp::wrap(c));
}

// For each fold, whether its held-out predictions are constant at a value
// strictly between lo and hi. A fold with fewer than two held-out observations
// is never flagged. For a binary outcome cvvar takes
// lo = 2e-6, hi = 1 - 2e-6 on the clamped predictions, so that a separated fit
// whose predictions all saturate at the clamp is not a constant fit.
// [[Rcpp::export(.constant_folds)]]
Rcpp::LogicalVector constant_folds(const Rcpp::NumericVector& p, const Rcpp::IntegerVector& fold, int K,
                                   double lo, double hi) {
  const int N = p.size();
  std::vector<int> cnt(K, 0);
  std::vector<double> first(K, 0.0);
  std::vector<bool> same(K, true);
  for (int i = 0; i < N; ++i) {
    const int k = fold[i] - 1;
    if (!R_finite(p[i])) continue;
    if (cnt[k] == 0) first[k] = p[i];
    else if (p[i] != first[k]) same[k] = false;
    cnt[k] += 1;
  }
  Rcpp::LogicalVector out(K);
  for (int k = 0; k < K; ++k) out[k] = (cnt[k] > 1) && same[k] && first[k] > lo && first[k] < hi;
  return out;
}

// P: N x L held-out predictions (NA rows where a fold returned none). For each model with complete predictions: the
// estimate of each metric (codes and parameters as in score_core.h), whether it is defined, the sample variance of
// the contributions, the null flag (some fold constant inside (lo, hi) after the clamp for a binary outcome) and the
// number of null folds; the contributions if asked.
// [[Rcpp::export(.score_run_cpp)]]
Rcpp::List score_run_cpp(const Rcpp::NumericMatrix& P, const Rcpp::NumericVector& y, const Rcpp::IntegerVector& folds, int K,
                         const Rcpp::IntegerVector& codes, const Rcpp::NumericVector& params, bool binary, bool contrib, double eps, double lo, double hi) {
  const int N = P.nrow(), L = P.ncol(), M = codes.size();
  Rcpp::NumericMatrix est(L, M), s2(L, M); Rcpp::LogicalMatrix def(L, M), nul(L, M); Rcpp::IntegerMatrix nnull(L, M);
  std::fill(est.begin(), est.end(), NA_REAL); std::fill(s2.begin(), s2.end(), NA_REAL);
  std::fill(nul.begin(), nul.end(), NA_LOGICAL); std::fill(nnull.begin(), nnull.end(), NA_INTEGER);
  Rcpp::NumericVector C; if (contrib) { C = Rcpp::NumericVector(Rcpp::Dimension(N, L, M)); std::fill(C.begin(), C.end(), NA_REAL); }
  std::vector<double> p(N);
  for (int m = 0; m < L; ++m) {
    bool complete = true;
    for (int i = 0; i < N; ++i) { p[i] = P(i, m); if (!R_finite(p[i])) { complete = false; break; } }
    if (!complete) continue;
    RunScore R = score_one(p.data(), y.begin(), folds.begin(), N, K, codes.begin(), params.begin(), M, binary, eps, lo, hi, contrib);
    for (int j = 0; j < M; ++j) {
      nnull(m, j) = R.n_null; nul(m, j) = R.n_null > 0;
      if (!R.def[j]) continue;
      est(m, j) = R.est[j]; def(m, j) = true; s2(m, j) = R.s2[j];
      if (contrib) for (int i = 0; i < N; ++i) C[i + N * (m + L * j)] = R.contrib[j][i];
    }
  }
  return Rcpp::List::create(Rcpp::Named("est") = est, Rcpp::Named("defined") = def, Rcpp::Named("s2") = s2,
                            Rcpp::Named("null") = nul, Rcpp::Named("n_null") = nnull, Rcpp::Named("contrib") = C);
}

// PR-AUC and its contributions from a leave-pair-out comparison matrix: cmp(i, j) = 1 if the prediction for j is at
// least the one for case i, from the fit without i and j (rows: cases, in `cases`; columns: all observations; the
// diagonal entry of a case with itself is ignored and counted as 1).
// [[Rcpp::export(.prauc_lpo_cpp)]]
Rcpp::List prauc_lpo_cpp(const Rcpp::NumericMatrix& cmp, const Rcpp::IntegerVector& cases, const Rcpp::NumericVector& y) {
  const int n1 = cases.size(), N = y.size(); std::vector<double> A(n1), S(n1); long double num = 0;
  for (int a = 0; a < n1; ++a) { int i = cases[a] - 1; double T = 1, Sv = 1; for (int j = 0; j < N; ++j) if (j != i) { T += y[j] * cmp(a, j); Sv += cmp(a, j); } A[a] = T / Sv; S[a] = Sv; num += A[a]; }
  double ap = (double) (num / n1); Rcpp::NumericVector c(N);
  std::vector<int> pos(N, -1); for (int a = 0; a < n1; ++a) pos[cases[a] - 1] = a;
  for (int m = 0; m < N; ++m) {
    double ym = y[m], dnum = 0;
    if (pos[m] >= 0) dnum += A[pos[m]] + (1 - A[pos[m]]) / S[pos[m]];
    for (int a = 0; a < n1; ++a) { int i = cases[a] - 1; if (i == m) continue; dnum += cmp(a, m) * (ym - A[a]) / S[a]; }
    c[m] = ap + N * (dnum - ap * ym) / n1;
  }
  return Rcpp::List::create(Rcpp::Named("estimate") = ap, Rcpp::Named("contrib") = c);
}
