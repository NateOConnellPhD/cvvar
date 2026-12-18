// The block engine: many CV runs on blocks of one dataset in one C++ call, for models whose fits are in C++
// (lm/glm, k-nearest neighbors). For each block it draws the folds from the block's seed with the copy of R's
// generator (rrng.h, identical to set.seed() and .draw_folds()), applies the one-class rule, runs every model and
// scores every built-in metric. It replaces, block for block, the R path set.seed() -> .draw_folds() -> .cv_run(),
// and returns the arrays the collector builds. Results are identical to that path.

#include "no_fma.h"
#include <RcppArmadillo.h>
#include "rrng.h"
#include "glm_core.h"
#include "knn_core.h"
#include "score_core.h"
#include "gnet.h"
#include "rpart_cpp.h"
// [[Rcpp::depends(RcppArmadillo)]]

namespace {

// kinds: 1 lm/glm, 2 k-nearest neighbors, 3 cv.glmnet, 4 rpart
struct Spec { int kind; int fam; bool is_lm; double eps; int maxit; int k; int nm; arma::mat X; arma::imat codes; gnet::Params gp; rpt::Params rp; int seed = 0; };

gnet::Params gnet_params(const Rcpp::List& L) {
  gnet::Params P;
  P.family = Rcpp::as<int>(L["family"]); P.alpha = Rcpp::as<double>(L["alpha"]); P.nlambda = Rcpp::as<int>(L["nlambda"]);
  P.lmr = Rcpp::as<double>(L["lmr"]); P.lambda = Rcpp::as<std::vector<double>>(L["lambda"]);
  P.standardize = Rcpp::as<bool>(L["standardize"]); P.intercept = Rcpp::as<bool>(L["intercept"]); P.thresh = Rcpp::as<double>(L["thresh"]);
  P.dfmax = Rcpp::as<int>(L["dfmax"]); P.pmax = Rcpp::as<int>(L["pmax"]); P.pf = Rcpp::as<std::vector<double>>(L["pf"]);
  P.exclude = Rcpp::as<std::vector<int>>(L["exclude"]); P.maxit = Rcpp::as<int>(L["maxit"]); P.type_gaussian = Rcpp::as<int>(L["type_gaussian"]);
  P.kopt = Rcpp::as<int>(L["kopt"]); P.type_measure = Rcpp::as<int>(L["type_measure"]); P.nfolds = Rcpp::as<int>(L["nfolds"]);
  P.grouped = Rcpp::as<bool>(L["grouped"]); P.s_kind = Rcpp::as<int>(L["s_kind"]); P.s_value = Rcpp::as<double>(L["s_value"]);
  if (L.containsElementNamed("stop_after")) P.stop_after = Rcpp::as<int>(L["stop_after"]);
  return P;
}
rpt::Params rpart_params(const Rcpp::List& L) {
  rpt::Params P; P.method = Rcpp::as<int>(L["method"]); P.minsplit = Rcpp::as<double>(L["minsplit"]); P.minbucket = Rcpp::as<double>(L["minbucket"]);
  P.cp = Rcpp::as<double>(L["cp"]); P.maxcompete = Rcpp::as<double>(L["maxcompete"]); P.maxsurrogate = Rcpp::as<double>(L["maxsurrogate"]);
  P.usesurrogate = Rcpp::as<double>(L["usesurrogate"]); P.surrogatestyle = Rcpp::as<double>(L["surrogatestyle"]); P.maxdepth = Rcpp::as<double>(L["maxdepth"]);
  P.split = Rcpp::as<int>(L["split"]);
  if (L.containsElementNamed("skip_search")) P.skip_search = Rcpp::as<bool>(L["skip_search"]);
  if (L.containsElementNamed("own")) P.own = Rcpp::as<bool>(L["own"]);
  return P;
}

// cv.glmnet (kind 3) or rpart (kind 4) fit on training rows tr of Xb and predictions for rows te (all rows of Xb when
// te is empty); n_warn gets glmnet's warnings. False when the fit fails or a prediction is not finite.
bool fit_predict_34(const Spec& sp, const arma::mat& Xb, const arma::vec& yb, const arma::uvec& tr, const arma::uvec& te, double* out, int& n_warn) {
  const int p = Xb.n_cols, nt = tr.n_elem;
  arma::mat Xt = Xb.rows(tr); arma::vec yt = yb.elem(tr); arma::mat Xe = te.n_elem ? arma::mat(Xb.rows(te)) : Xb;
  bool ok;
  if (sp.kind == 3) {
    gnet::CV f = gnet::cv(Xt.memptr(), nt, p, yt.memptr(), sp.gp, gnet::draw_foldid(sp.seed, nt, sp.gp.nfolds)); n_warn += f.n_warn;
    if (!f.ok) return false;
    ok = gnet::predict(f.full, f.s, sp.gp.family, Xe.memptr(), Xe.n_rows, Xe.n_rows, out);
  } else {
    // the fits on rows of the same block share one sort of each predictor without ties, and one look for missing
    // values: the training and held-out rows are rows of the block
    static thread_local std::vector<int> presorted, scratch, rows; static thread_local std::vector<unsigned char> have;
    rpt::SortHint hint{nullptr, nullptr}; bool hinted = false;
    const rpt::BlockSort* bs = sp.rp.own && sp.rp.skip_search ? rpt::block_sort(Xb.memptr(), Xb.n_rows, p) : nullptr;
    const bool complete = (bs && bs->complete) || (!rpt::any_missing(Xt.memptr(), Xt.n_elem) && !rpt::any_missing(Xe.memptr(), Xe.n_elem));
    if (bs && bs->complete) {
      rows.resize(nt); for (int i = 0; i < nt; ++i) rows[i] = (int) tr[i];
      hinted = rpt::sort_hint(*bs, rows.data(), nt, presorted, have, scratch);
      if (hinted) { hint.presorted = presorted.data(); hint.have = have.data(); }
    }
    rpt::Tree t = rpt::fit(Xt.memptr(), nt, p, yt.memptr(), sp.rp, complete, hinted ? &hint : nullptr);
    if (!t.ok) return false;
    ok = rpt::predict(t, Xe.memptr(), Xe.n_rows, Xe.n_rows, p, out);
    for (arma::uword i = 0; i < Xe.n_rows && ok; ++i) if (!R_finite(out[i])) ok = false;
  }
  return ok;
}

Spec make_spec(const Rcpp::List& s, const Rcpp::NumericMatrix& xin) {
  Spec sp; sp.kind = Rcpp::as<int>(s["kind"]);
  arma::mat X(const_cast<double*>(xin.begin()), xin.nrow(), xin.ncol(), false, true);
  if (sp.kind == 1) {
    sp.fam = Rcpp::as<int>(s["fam"]); sp.is_lm = Rcpp::as<bool>(s["is_lm"]); sp.eps = Rcpp::as<double>(s["epsilon"]); sp.maxit = Rcpp::as<int>(s["maxit"]);
    sp.nm = Rcpp::as<int>(s["nm"]);
    sp.X = X.cols(0, sp.nm - 1);
    if ((int) X.n_cols > sp.nm) sp.codes = arma::conv_to<arma::imat>::from(X.cols(sp.nm, X.n_cols - 1)); else sp.codes.set_size(X.n_rows, 0);
  } else if (sp.kind == 2) { sp.k = Rcpp::as<int>(s["k"]); sp.X = X; }
  else { sp.X = X; sp.seed = s.containsElementNamed("seed") ? Rcpp::as<int>(s["seed"]) : 0;
         if (sp.kind == 3) sp.gp = gnet_params(s["params"]); else sp.rp = rpart_params(s["params"]); }
  return sp;
}

// One model on one block: held-out predictions for the rows with a fold label 1..K (label 0: trained on, never
// held out), and the fold counts (rank deficient, not converged, no predictions, warnings).
void run_model(const Spec& sp, const arma::uvec& rows, const arma::vec& yb, const arma::ivec& fr, int K, arma::vec& pred, int cnt[4]) {
  const arma::uword a = rows.n_elem;
  if (sp.kind == 1) {
    arma::mat Xb = sp.X.rows(rows); arma::imat cb = sp.codes.n_cols ? arma::imat(sp.codes.rows(rows)) : arma::imat(a, 0);
    for (int k = 1; k <= K; ++k) {
      arma::uvec te = arma::find(fr == k); if (te.n_elem == 0) continue;
      arma::uvec tr = arma::find(fr != k);
      if (cb.n_cols > 0 && !glmcore::factor_ok(cb, tr, te)) { cnt[2]++; for (arma::uword r : te) pred[r] = NA_REAL; continue; }
      glmcore::GlmFit f = sp.is_lm ? glmcore::fit_lm(Xb.rows(tr), yb.elem(tr)) : glmcore::fit_glm(Xb.rows(tr), yb.elem(tr), sp.fam, sp.eps, sp.maxit);
      if (f.failed) { cnt[2]++; for (arma::uword r : te) pred[r] = NA_REAL; continue; }
      if (f.rank < (int) Xb.n_cols) cnt[0]++;
      if (!f.converged) cnt[1]++;
      cnt[3] += f.n_warn;
      arma::vec eta = la::matvec_r(arma::mat(Xb.rows(te)), f.coef); bool fin = true;
      for (arma::uword r = 0; r < te.n_elem; ++r) { double m = glmcore::linkinv(eta[r], sp.fam); if (!std::isfinite(m)) fin = false; pred[te[r]] = m; }
      if (!fin) { for (arma::uword r : te) pred[r] = NA_REAL; cnt[2]++; }
    }
  } else if (sp.kind == 2) {
    arma::mat Xt = sp.X.rows(rows).t();
    for (int k = 1; k <= K; ++k) {
      arma::uvec te = arma::find(fr == k); if (te.n_elem == 0) continue;
      arma::uvec tr = arma::find(fr != k); if (tr.n_elem == 0) continue;
      knncore::knn_block(Xt, yb, tr, te, sp.k, pred);
    }
  } else {
    arma::mat Xb = sp.X.rows(rows);
    for (int k = 1; k <= K; ++k) {
      arma::uvec te = arma::find(fr == k); if (te.n_elem == 0) continue;
      arma::uvec tr = arma::find(fr != k);
      std::vector<double> pr(te.n_elem);
      if (!fit_predict_34(sp, Xb, yb, tr, te, pr.data(), cnt[3])) { cnt[2]++; for (arma::uword r : te) pred[r] = NA_REAL; continue; }
      for (arma::uword r = 0; r < te.n_elem; ++r) pred[te[r]] = pr[r];
    }
  }
}

// One fit of model sp on training rows tr of the block, predicting every row of the block (leave-one-out and
// leave-pair-out predict the held-out rows and the training rows). Mirrors .fit_predict() with the C++ model's fit and
// predict: training factor levels fewer than two -> failed fit (nothing counted but the missing predictions); a held-out
// level absent from training -> the fit's counts are kept and the predictions are missing; non-finite predictions are
// missing. Returns false when there are no predictions.
bool fit_all(const Spec& sp, const arma::mat& Xb, const arma::imat& cb, const arma::mat& Xtb, const arma::vec& yb, const arma::uvec& tr,
             const arma::uvec& held, arma::vec& pall, int cnt[4]) {
  const arma::uword a = yb.n_elem;
  if (sp.kind == 1) {
    if (cb.n_cols > 0) {   // training levels
      for (arma::uword f = 0; f < cb.n_cols; ++f) { std::vector<int> seen; for (arma::uword i : tr) { int c = cb(i, f); if (c > 0 && std::find(seen.begin(), seen.end(), c) == seen.end()) seen.push_back(c); } if (seen.size() < 2) return false; }
    }
    glmcore::GlmFit fit = sp.is_lm ? glmcore::fit_lm(Xb.rows(tr), yb.elem(tr)) : glmcore::fit_glm(Xb.rows(tr), yb.elem(tr), sp.fam, sp.eps, sp.maxit);
    if (fit.failed) return false;
    if (fit.rank < (int) Xb.n_cols) cnt[0]++;
    if (!fit.converged) cnt[1]++;
    cnt[3] += fit.n_warn;
    if (cb.n_cols > 0 && !glmcore::factor_ok(cb, tr, held)) return false;
    arma::vec eta = la::matvec_r(Xb, fit.coef);
    for (arma::uword i = 0; i < a; ++i) { pall[i] = glmcore::linkinv(eta[i], sp.fam); if (!std::isfinite(pall[i])) return false; }
    return true;
  }
  if (sp.kind == 3 || sp.kind == 4) return fit_predict_34(sp, Xb, yb, tr, arma::uvec(), pall.memptr(), cnt[3]);
  arma::uvec all = arma::regspace<arma::uvec>(0, a - 1);
  knncore::knn_block(Xtb, yb, tr, all, sp.k, pall);
  return true;
}

// Leave-one-out (unit metrics) and leave-pair-out (pairwise metrics) on one block, for one model (.cv_run_loo()).
void loo_block(const Spec& sp, const arma::uvec& rows, const arma::vec& yb, const int* codes, const double* par, int M, bool binary,
               double eps, double lo, double hi, double oneclass_eps, std::vector<double>& est, std::vector<double>& s2,
               std::vector<char>& def, std::vector<int>& nnull, int cnt[4], std::vector<std::vector<double>>& contrib) {
  const int a = rows.n_elem;
  arma::mat Xb = sp.X.rows(rows); arma::imat cb = (sp.kind == 1 && sp.codes.n_cols) ? arma::imat(sp.codes.rows(rows)) : arma::imat(a, 0);
  arma::mat Xtb; if (sp.kind == 2) Xtb = Xb.t();
  auto is_const = [&](const arma::vec& p) {
    if (a < 2) return false;
    double v0 = binary ? std::min(std::max(p[0], eps), 1.0 - eps) : p[0];
    for (int i = 1; i < a; ++i) { double v = binary ? std::min(std::max(p[i], eps), 1.0 - eps) : p[i]; if (v != v0) return false; }
    return binary ? (v0 > lo && v0 < hi) : true;
  };
  auto one_fit = [&](const arma::uvec& tr, const arma::uvec& held, arma::vec& p) {
    if (binary && tr.n_elem > 0) { double y0 = yb[tr[0]]; bool one = true; for (arma::uword i : tr) if (yb[i] != y0) { one = false; break; }
      if (one) { p.fill(y0 == 1 ? 1 - oneclass_eps : oneclass_eps); return true; } }
    bool ok = fit_all(sp, Xb, cb, Xtb, yb, tr, held, p, cnt); if (!ok) cnt[2]++; return ok;
  };
  est.assign(M, NA_REAL); s2.assign(M, NA_REAL); def.assign(M, 0); nnull.assign(M, NA_INTEGER); contrib.assign(M, std::vector<double>(a, NA_REAL));
  bool any_unit = false, any_pair = false, any_pr = false;
  for (int m = 0; m < M; ++m) { if (codes[m] == 27) any_pr = true; else if (is_pairwise(codes[m])) any_pair = true; else any_unit = true; }
  arma::vec p(a);
  if (any_unit) {
    std::vector<double> oof(a, NA_REAL); int nf = 0; bool ok = true;
    for (int i = 0; i < a; ++i) {
      arma::uvec tr(a - 1); int t = 0; for (int r = 0; r < a; ++r) if (r != i) tr[t++] = r;
      arma::uvec held = {(arma::uword) i};
      if (!one_fit(tr, held, p)) { ok = false; continue; }
      oof[i] = p[i]; nf += is_const(p);
    }
    std::vector<int> fold(a); for (int i = 0; i < a; ++i) fold[i] = i + 1;
    std::vector<int> ucodes; std::vector<double> upar; std::vector<int> uidx;
    for (int m = 0; m < M; ++m) if (!is_pairwise(codes[m])) { ucodes.push_back(codes[m]); upar.push_back(par[m]); uidx.push_back(m); }
    for (int u : uidx) nnull[u] = nf;
    if (ok) {
      RunScore R = score_one(oof.data(), yb.memptr(), fold.data(), a, a, ucodes.data(), upar.data(), ucodes.size(), binary, eps, lo, hi, true);
      for (std::size_t t = 0; t < uidx.size(); ++t) if (R.def[t]) { int m = uidx[t]; est[m] = R.est[t]; s2[m] = R.s2[t]; def[m] = 1; contrib[m] = R.contrib[t]; }
    }
  }
  if (any_pair) {
    std::vector<int> cases, controls; for (int i = 0; i < a; ++i) { if (yb[i] == 1) cases.push_back(i); else if (yb[i] == 0) controls.push_back(i); }
    const int n1 = cases.size(), n0 = controls.size();
    std::vector<double> conc((std::size_t) n1 * n0, NA_REAL); int nf = 0; bool ok = n1 > 0 && n0 > 0;
    for (int ai = 0; ai < n1; ++ai) for (int bi = 0; bi < n0; ++bi) {
      int i = cases[ai], j = controls[bi];
      arma::uvec tr(a - 2); int t = 0; for (int r = 0; r < a; ++r) if (r != i && r != j) tr[t++] = r;
      arma::uvec held = {(arma::uword) i, (arma::uword) j};
      if (!one_fit(tr, held, p)) { ok = false; continue; }
      double pi = std::min(std::max(p[i], eps), 1.0 - eps), pj = std::min(std::max(p[j], eps), 1.0 - eps);
      conc[(std::size_t) ai + (std::size_t) n1 * bi] = pi > pj ? 1.0 : (pi == pj ? 0.5 : 0.0);
      nf += is_const(p);
    }
    for (int m = 0; m < M; ++m) if (codes[m] == 3 || codes[m] == 15 || codes[m] == 16) {
      nnull[m] = nf;
      if (!ok) continue;
      long double sc = 0; for (double c : conc) sc += c; double th = (double) (sc / conc.size());
      std::vector<double> psi(a, 0.0);
      for (int ai = 0; ai < n1; ++ai) for (int bi = 0; bi < n0; ++bi) { double hh = conc[(std::size_t) ai + (std::size_t) n1 * bi] - th; psi[cases[ai]] += hh; psi[controls[bi]] += hh; }
      for (int i = 0; i < a; ++i) psi[i] = psi[i] / ((double) n1 * n0) * a;
      double e = th; if (codes[m] == 15) { e = 2 * th - 1; for (double& v : psi) v *= 2; } else if (codes[m] == 16) { e = 1 - th; for (double& v : psi) v = -v; }
      est[m] = e; def[m] = 1; s2[m] = vfin(psi); contrib[m] = psi;
    }
  }
  if (any_pr) {   // PR-AUC: a fit without case i and observation j for every such pair, comparing the two predictions
    std::vector<int> cases; for (int i = 0; i < a; ++i) if (yb[i] == 1) cases.push_back(i);
    const int n1 = cases.size(); int nf = 0; bool ok = n1 > 0;
    std::vector<double> cmp((std::size_t) n1 * a, 1.0);
    for (int ai = 0; ai < n1; ++ai) for (int j = 0; j < a; ++j) {
      int i = cases[ai]; if (j == i) continue;
      arma::uvec tr(a - 2); int t = 0; for (int r = 0; r < a; ++r) if (r != i && r != j) tr[t++] = r;
      arma::uvec held = {(arma::uword) i, (arma::uword) j};
      if (!one_fit(tr, held, p)) { ok = false; continue; }
      double pi = std::min(std::max(p[i], eps), 1.0 - eps), pj = std::min(std::max(p[j], eps), 1.0 - eps);
      cmp[(std::size_t) ai + (std::size_t) n1 * j] = pj >= pi ? 1.0 : 0.0;
      nf += is_const(p);
    }
    for (int m = 0; m < M; ++m) if (codes[m] == 27) {
      nnull[m] = nf;
      if (!ok) continue;
      std::vector<double> A(n1), Sv(n1); long double num = 0;
      for (int ai = 0; ai < n1; ++ai) { int i = cases[ai]; double T = 1, S = 1; for (int j = 0; j < a; ++j) if (j != i) { double c = cmp[(std::size_t) ai + (std::size_t) n1 * j]; T += yb[j] * c; S += c; } A[ai] = T / S; Sv[ai] = S; num += A[ai]; }
      double ap = (double) (num / n1); std::vector<double> c(a);
      for (int mm = 0; mm < a; ++mm) { double ym = yb[mm] == 1 ? 1.0 : 0.0, dnum = 0;
        for (int ai = 0; ai < n1; ++ai) { int i = cases[ai]; if (i == mm) dnum += A[ai] + (1 - A[ai]) / Sv[ai]; else dnum += cmp[(std::size_t) ai + (std::size_t) n1 * mm] * (ym - A[ai]) / Sv[ai]; }
        c[mm] = ap + a * (dnum - ap * ym) / n1; }
      est[m] = ap; def[m] = 1; s2[m] = vfin(c); contrib[m] = c;
    }
  }
}

}  // namespace

// specs: list of model specs (kind 1: lm/glm with fam, is_lm, epsilon, maxit, nm; kind 2: knn with k);
// xs: their inputs on the dataset's rows; y: outcomes; perm: n x S row orders (1-based), sweep s cut into nb
// consecutive blocks of a rows; seeds: S x nb fold seeds; sweep_ids: the global sweep number of each column;
// nk: contributions are kept for global sweeps 1..nk; want_obs: accumulate each observation's contributions;
// fold_mat: a x (S nb) folds given for block (s, j) in column s nb + j (a column starting with 0: draw from the seed).
// [[Rcpp::export(.cv_blocks_cpp)]]
Rcpp::List cv_blocks_cpp(const Rcpp::List& specs, const Rcpp::List& xs, const arma::vec& y, const Rcpp::IntegerMatrix& perm,
                         const Rcpp::IntegerVector& sweep_ids, int a, int nb, const Rcpp::IntegerMatrix& seeds, int K, bool stratified,
                         const Rcpp::IntegerVector& codes, const Rcpp::NumericVector& params, bool binary, double eps, double lo, double hi,
                         double oneclass_eps, int nk, bool want_obs, const Rcpp::IntegerMatrix& fold_mat, bool loo) {
  const int S = perm.ncol(), n = y.n_elem, L = specs.size(), M = codes.size(), SB = S * nb;
  std::vector<Spec> sp; for (int l = 0; l < L; ++l) sp.push_back(make_spec(specs[l], xs[l]));
  Rcpp::NumericVector est(SB * L * M, NA_REAL), s2(SB * L * M, NA_REAL);
  Rcpp::LogicalVector def(SB * L * M, false), nul(SB * L * M, NA_LOGICAL);
  Rcpp::IntegerVector nnull(SB * L * M, NA_INTEGER);
  std::vector<Rcpp::IntegerVector> mod(4); for (int f = 0; f < 4; ++f) mod[f] = Rcpp::IntegerVector(SB * L, NA_INTEGER);
  Rcpp::IntegerVector oc; Rcpp::NumericVector os, oq;
  if (want_obs) { oc = Rcpp::IntegerVector(n * L * M, 0); os = Rcpp::NumericVector(n * L * M, 0.0); oq = Rcpp::NumericVector(n * L * M, 0.0); }
  std::vector<int> keep_cols; for (int s = 0; s < S; ++s) if (sweep_ids[s] <= nk) keep_cols.push_back(s);
  const int Sk = keep_cols.size();
  Rcpp::NumericVector C; if (Sk > 0) C = Rcpp::NumericVector(Sk * nb * a * L * M, NA_REAL);
  std::vector<int> keep_pos(S, -1); for (int t = 0; t < Sk; ++t) keep_pos[keep_cols[t]] = t;

  for (int s = 0; s < S; ++s) for (int j = 0; j < nb; ++j) {
    arma::uvec rows(a); for (int i = 0; i < a; ++i) rows[i] = perm(j * a + i, s) - 1;
    arma::vec yb = y.elem(rows);
    if (loo) {   // leave-one-out / leave-pair-out (.cv_run_loo())
      const bool keep = keep_pos[s] >= 0;
      for (int l = 0; l < L; ++l) {
        std::vector<double> e, v; std::vector<char> d; std::vector<int> nn; std::vector<std::vector<double>> ct; int cnt[4] = {0, 0, 0, 0};
        loo_block(sp[l], rows, yb, codes.begin(), params.begin(), M, binary, eps, lo, hi, oneclass_eps, e, v, d, nn, cnt, ct);
        const int bi = s + S * (j + nb * l);
        for (int q = 0; q < 4; ++q) mod[q][bi] = cnt[q];
        for (int m = 0; m < M; ++m) {
          const int ix = s + S * (j + nb * (l + L * m));
          nnull[ix] = nn[m]; nul[ix] = nn[m] == NA_INTEGER ? NA_LOGICAL : (nn[m] > 0);
          if (!d[m]) continue;
          est[ix] = e[m]; def[ix] = true; s2[ix] = v[m];
          if (want_obs) for (int i = 0; i < a; ++i) { double c = ct[m][i]; if (R_finite(c)) { int o = rows[i] + n * (l + L * m); oc[o] += 1; os[o] += c; oq[o] += c * c; } }
          if (keep) for (int i = 0; i < a; ++i) C[keep_pos[s] + Sk * (j + nb * (i + a * (l + L * m)))] = ct[m][i];
        }
      }
      continue;
    }
    arma::ivec f(a);
    const int fc = s * nb + j;
    if (fold_mat.ncol() > fc && fold_mat(0, fc) > 0) { for (int i = 0; i < a; ++i) f[i] = fold_mat(i, fc); }   // folds given
    else { rrng::MT g(seeds(s, j)); std::vector<int> fv = rrng::draw_folds(g, K, stratified, yb.memptr(), a); for (int i = 0; i < a; ++i) f[i] = fv[i]; }
    // one-class training sets (binary outcome): every model predicts the clamped prevalence, no fit
    arma::ivec fr = f; std::vector<double> oneval(K + 1, NA_REAL);
    if (binary) {
      double n1 = arma::accu(yb);
      for (int k = 1; k <= K; ++k) {
        double nk_ = 0, n1k = 0; for (int i = 0; i < a; ++i) if (f[i] == k) { nk_ += 1; n1k += yb[i]; }
        double trn = a - nk_, tr1 = n1 - n1k;
        if (nk_ > 0 && trn > 0 && (tr1 == 0 || tr1 == trn)) { oneval[k] = tr1 > 0 ? 1 - oneclass_eps : oneclass_eps; for (int i = 0; i < a; ++i) if (f[i] == k) fr[i] = 0; }
      }
    }
    const bool keep = keep_pos[s] >= 0;
    for (int l = 0; l < L; ++l) {
      arma::vec pred(a); pred.fill(NA_REAL); int cnt[4] = {0, 0, 0, 0};
      run_model(sp[l], rows, yb, fr, K, pred, cnt);
      for (int i = 0; i < a; ++i) if (fr[i] == 0 && R_finite(oneval[f[i]])) pred[i] = oneval[f[i]];
      const int bi = s + S * (j + nb * l);
      for (int q = 0; q < 4; ++q) mod[q][bi] = cnt[q];
      bool complete = true; for (int i = 0; i < a; ++i) if (!R_finite(pred[i])) { complete = false; break; }
      if (!complete) continue;
      RunScore R = score_one(pred.memptr(), yb.memptr(), f.memptr(), a, K, codes.begin(), params.begin(), M, binary, eps, lo, hi, true);
      for (int m = 0; m < M; ++m) {
        const int ix = s + S * (j + nb * (l + L * m));
        nnull[ix] = R.n_null; nul[ix] = R.n_null > 0;
        if (!R.def[m]) continue;
        est[ix] = R.est[m]; def[ix] = true; s2[ix] = R.s2[m];
        const std::vector<double>& ct = R.contrib[m];
        if (want_obs) for (int i = 0; i < a; ++i) { double c = ct[i]; if (R_finite(c)) { int o = rows[i] + n * (l + L * m); oc[o] += 1; os[o] += c; oq[o] += c * c; } }
        if (keep) for (int i = 0; i < a; ++i) C[keep_pos[s] + Sk * (j + nb * (i + a * (l + L * m)))] = ct[i];
      }
    }
  }
  Rcpp::List out = Rcpp::List::create(Rcpp::Named("est") = est, Rcpp::Named("defined") = def, Rcpp::Named("s2") = s2, Rcpp::Named("null") = nul,
                                      Rcpp::Named("n_null") = nnull);
  const char* mf[4] = {"n_rank_deficient", "n_not_converged", "n_no_pred", "n_warn"};
  for (int q = 0; q < 4; ++q) out[mf[q]] = mod[q];
  if (want_obs) { out["obs_count"] = oc; out["obs_sum"] = os; out["obs_sumsq"] = oq; }
  if (Sk > 0) { Rcpp::IntegerVector ids(Sk); for (int t = 0; t < Sk; ++t) ids[t] = sweep_ids[keep_cols[t]]; out["contrib"] = C; out["contrib_ids"] = ids; }
  return out;
}
