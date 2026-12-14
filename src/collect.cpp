// Collecting the output of the sweep tasks into arrays, in C++ (a deep estimate has tens of thousands of block runs
// per dataset). Same arrays as the R collector it replaces.

#include "no_fma.h"
#include <Rcpp.h>

// blocks: list over the S tasks of one layer, each a list of nb block results (lists with est, defined, s2, null,
// n_null as L x M matrices, the four model counts as length-L vectors, contrib as a x L x M array, rows).
// s_index: the sweep number of each task (1-based). nk: how many leading sweeps keep their contributions.
// [[Rcpp::export(.collect_sweeps_cpp)]]
Rcpp::List collect_sweeps_cpp(const Rcpp::List& blocks, const Rcpp::IntegerVector& s_index, int S, int nb, int L, int M, int n, int nk, int a) {
  const int SB = S * nb;
  Rcpp::NumericVector est(SB * L * M, NA_REAL), s2(SB * L * M, NA_REAL);
  Rcpp::LogicalVector def(SB * L * M, false), nul(SB * L * M, NA_LOGICAL);
  Rcpp::IntegerVector nnull(SB * L * M, NA_INTEGER);
  const char* mf[4] = {"n_rank_deficient", "n_not_converged", "n_no_pred", "n_warn"};
  std::vector<Rcpp::IntegerVector> mod(4); for (int f = 0; f < 4; ++f) mod[f] = Rcpp::IntegerVector(SB * L, NA_INTEGER);
  Rcpp::IntegerVector oc(n * L * M, 0); Rcpp::NumericVector os(n * L * M, 0.0), oq(n * L * M, 0.0);
  Rcpp::NumericVector C; if (nk > 0) { C = Rcpp::NumericVector(nk * nb * a * L * M, NA_REAL); }
  for (int t = 0; t < blocks.size(); ++t) {
    const int s = s_index[t] - 1; Rcpp::List bl = blocks[t];
    for (int j = 0; j < nb; ++j) {
      Rcpp::List x = bl[j];
      Rcpp::NumericMatrix e = x["est"], v = x["s2"]; Rcpp::LogicalMatrix d = x["defined"], nu = x["null"]; Rcpp::IntegerMatrix nn = x["n_null"];
      for (int l = 0; l < L; ++l) for (int m = 0; m < M; ++m) {
        const int ix = s + S * (j + nb * (l + L * m));
        est[ix] = e(l, m); s2[ix] = v(l, m); def[ix] = d(l, m); nul[ix] = nu(l, m); nnull[ix] = nn(l, m);
      }
      for (int f = 0; f < 4; ++f) { Rcpp::IntegerVector c = x[mf[f]]; for (int l = 0; l < L; ++l) mod[f][s + S * (j + nb * l)] = c[l]; }
      Rcpp::NumericVector ct = x["contrib"]; Rcpp::IntegerVector rows = x["rows"]; const int ar = rows.size();
      for (int m = 0; m < M; ++m) for (int l = 0; l < L; ++l) for (int i = 0; i < ar; ++i) {
        double c = ct[i + ar * (l + L * m)]; const int o = (rows[i] - 1) + n * (l + L * m);
        if (R_finite(c)) { oc[o] += 1; os[o] += c; oq[o] += c * c; }
        if (s < nk) C[s + nk * (j + nb * (i + a * (l + L * m)))] = c;
      }
    }
  }
  Rcpp::List out = Rcpp::List::create(Rcpp::Named("est") = est, Rcpp::Named("defined") = def, Rcpp::Named("s2") = s2, Rcpp::Named("null") = nul,
                                      Rcpp::Named("n_null") = nnull, Rcpp::Named("obs_count") = oc, Rcpp::Named("obs_sum") = os, Rcpp::Named("obs_sumsq") = oq);
  for (int f = 0; f < 4; ++f) out[mf[f]] = mod[f];
  if (nk > 0) out["contrib"] = C;
  return out;
}

// Synthetic task output: full runs, halves and lower-layer blocks into arrays. syn: list over RQ datasets, each a list
// with ok, full (a run), half (two runs), layers (list over lower layers of lists of block runs).
// [[Rcpp::export(.collect_syn_cpp)]]
Rcpp::List collect_syn_cpp(const Rcpp::List& syn, int RQ, int L, int M, const Rcpp::IntegerVector& nb_layers) {
  const int LM = L * M;
  Rcpp::NumericVector fe(RQ * LM, NA_REAL), fs(RQ * LM, NA_REAL), he(RQ * 2 * LM, NA_REAL), hs(RQ * 2 * LM, NA_REAL);
  Rcpp::LogicalVector fn(RQ * LM, NA_LOGICAL), hn(RQ * 2 * LM, NA_LOGICAL);
  Rcpp::IntegerVector fnn(RQ * LM, NA_INTEGER), hnn(RQ * 2 * LM, NA_INTEGER);
  Rcpp::LogicalVector ok(RQ); Rcpp::NumericVector smax(RQ, NA_REAL);
  const int nl = nb_layers.size();
  std::vector<Rcpp::NumericVector> le(nl); std::vector<Rcpp::LogicalVector> ln(nl);
  for (int k = 0; k < nl; ++k) { le[k] = Rcpp::NumericVector(RQ * nb_layers[k] * LM, NA_REAL); ln[k] = Rcpp::LogicalVector(RQ * nb_layers[k] * LM, NA_LOGICAL); }
  for (int r = 0; r < RQ; ++r) {
    Rcpp::List z = syn[r]; bool zok = Rcpp::as<bool>(z["ok"]); ok[r] = zok; if (!zok) continue;
    if (z.containsElementNamed("sigma_ratio_max") && !Rf_isNull(z["sigma_ratio_max"])) smax[r] = Rcpp::as<double>(z["sigma_ratio_max"]);
    Rcpp::List f = z["full"]; Rcpp::NumericMatrix e = f["est"], v = f["s2"]; Rcpp::LogicalMatrix nu = f["null"]; Rcpp::IntegerMatrix nn = f["n_null"];
    for (int l = 0; l < L; ++l) for (int m = 0; m < M; ++m) { int ix = r + RQ * (l + L * m); fe[ix] = e(l, m); fs[ix] = v(l, m); fn[ix] = nu(l, m); fnn[ix] = nn(l, m); }
    Rcpp::List hh = z["half"];
    for (int j = 0; j < 2; ++j) { Rcpp::List hj = hh[j]; Rcpp::NumericMatrix e2 = hj["est"], v2 = hj["s2"]; Rcpp::LogicalMatrix nu2 = hj["null"]; Rcpp::IntegerMatrix nn2 = hj["n_null"];
      for (int l = 0; l < L; ++l) for (int m = 0; m < M; ++m) { int ix = r + RQ * (j + 2 * (l + L * m)); he[ix] = e2(l, m); hs[ix] = v2(l, m); hn[ix] = nu2(l, m); hnn[ix] = nn2(l, m); } }
    Rcpp::List lay = z["layers"];
    for (int k = 0; k < nl; ++k) { Rcpp::List bk = lay[k]; const int nb = nb_layers[k];
      for (int j = 0; j < (int) bk.size() && j < nb; ++j) { Rcpp::List x = bk[j]; Rcpp::NumericMatrix e3 = x["est"]; Rcpp::LogicalMatrix nu3 = x["null"];
        for (int l = 0; l < L; ++l) for (int m = 0; m < M; ++m) { int ix = r + RQ * (j + nb * (l + L * m)); le[k][ix] = e3(l, m); ln[k][ix] = nu3(l, m); } } }
  }
  Rcpp::List layers(nl); for (int k = 0; k < nl; ++k) layers[k] = Rcpp::List::create(Rcpp::Named("est") = le[k], Rcpp::Named("null") = ln[k]);
  return Rcpp::List::create(Rcpp::Named("ok") = ok, Rcpp::Named("full_est") = fe, Rcpp::Named("half_est") = he, Rcpp::Named("full_s2") = fs, Rcpp::Named("half_s2") = hs,
                            Rcpp::Named("full_null") = fn, Rcpp::Named("half_null") = hn, Rcpp::Named("full_n_null") = fnn, Rcpp::Named("half_n_null") = hnn,
                            Rcpp::Named("sigma_ratio_max") = smax, Rcpp::Named("layers") = layers);
}
