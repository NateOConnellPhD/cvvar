// rpart() refits in C++: rpart()'s R code for numeric predictors and the "class" and "anova" methods done step for step
// (rpart.class() and rpart.anova(), rpart.control()'s option vector, the frame rpart() builds, pred.rpart() and
// predict.rpart()). Where no value is missing the tree is grown by rpart's algorithm in cvvar (rpart_own.cpp), once a
// comparison with the installed rpart on generated data, made at first use, has shown the same trees, node for node
// and bit for bit; otherwise, and whenever a value is missing, by the installed rpart's own compiled routines (C_rpart
// and C_pred_rpart). Either way a refit is the user's rpart on every platform, however that rpart was compiled.
// options(cvvar.rpart_own = FALSE), set before the model is built, keeps rpart's routines.
// The internal cross-validation (xval) is skipped: it never changes the tree or its predictions (tested), only the
// cp table's cross-validated error, which prediction does not use.
// Where no row has a missing value, in the rows the tree is grown from or in the rows it predicts, the searches for
// surrogate and competitor splits are skipped too (maxsurrogate = maxcompete = 0 in the call): a surrogate split is
// used only for a row whose value of the splitting variable is missing, and competitor splits are only listed, so
// the tree's splits, its node values and its predictions are the same (tested), in about a third less time on a few
// hundred rows. options(cvvar.rpart_skip_search = FALSE), set before the model is built, keeps the searches.

#include "no_fma.h"
#include <Rcpp.h>
#include <Rversion.h>
#include <R_ext/Memory.h>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstring>
#include "rpart_cpp.h"

namespace rpt {
namespace {

struct CallData { SEXP args[12]; int nargs; bool pred; SEXP result; };
// .Call(rpart:::C_rpart, ...) or .Call(rpart:::C_pred_rpart, ...), as rpart() and pred.rpart() make it
SEXP body(void* d) {
  CallData* c = static_cast<CallData*>(d);
  SEXP ns = PROTECT(R_FindNamespace(PROTECT(Rf_mkString("rpart"))));
  SEXP sym = Rf_install(c->pred ? "C_pred_rpart" : "C_rpart");
  // The routine's object in rpart's namespace. From R 4.5.0 the lookup offered to packages is R_getVarEx(), and from
  // R 4.6 Rf_findVarInFrame() is no longer declared for them; earlier versions have only the latter.
#if R_VERSION >= R_Version(4, 5, 0)
  SEXP fn = PROTECT(R_getVarEx(sym, ns, FALSE, R_NilValue));
  if (fn == R_NilValue) Rf_error("rpart's compiled routines were not found");
#else
  SEXP fn = PROTECT(Rf_findVarInFrame(ns, sym));
  if (fn == R_UnboundValue) Rf_error("rpart's compiled routines were not found");
  if (TYPEOF(fn) == PROMSXP) fn = Rf_eval(fn, ns);
#endif
  SEXP args = PROTECT(Rf_allocList(c->nargs)), q = args;
  for (int i = 0; i < c->nargs; ++i, q = CDR(q)) SETCAR(q, c->args[i]);
  SEXP call = PROTECT(Rf_lcons(Rf_install(".Call"), PROTECT(Rf_cons(fn, args))));
  SEXP res = Rf_eval(call, R_BaseEnv);
  UNPROTECT(6);
  return res;
}
SEXP on_error(SEXP, void*) { return R_NilValue; }
// rpart's C code signals errors through R; they are caught here (R_NilValue) instead of unwinding through C++
SEXP safe_call(CallData& c) { return R_tryCatchError(body, &c, on_error, nullptr); }

}  // namespace

// NA and NaN are the values that differ from themselves
bool any_missing(const double* x, std::size_t len) { std::size_t bad = 0; for (std::size_t i = 0; i < len; ++i) bad += x[i] != x[i]; return bad != 0; }

namespace {
Tree fit_rpart(const double* X, int n, int p, const double* y, const Params& P, bool no_missing);
}

Tree fit(const double* X, int n, int p, const double* y, const Params& P, bool no_missing, const SortHint* hint) {
  if (no_missing && P.skip_search && P.own) {            // grown here, where that reproduces the installed rpart
    const int variant = own_state(P.method);
    if (variant > 0) { Tree t; if (grow_own(X, n, p, y, P, variant, false, t, hint)) return t; }
  }
  return fit_rpart(X, n, p, y, P, no_missing);
}

namespace {
// The tree from the installed rpart's routine
Tree fit_rpart(const double* X, int n, int p, const double* y, const Params& P, bool no_missing) {
  Tree t; t.ok = false;
  const bool skip = P.skip_search && no_missing;
  const void* vmax = vmaxget();                      // rpart's R_alloc memory is released after each fit
  Rcpp::IntegerVector ncat(p, 0), method = Rcpp::IntegerVector::create(P.method), xvals = Rcpp::IntegerVector::create(0),
                      xgrp = Rcpp::IntegerVector::create(0), ny = Rcpp::IntegerVector::create(1);
  Rcpp::NumericVector opt = Rcpp::NumericVector::create(P.minsplit, P.minbucket, P.cp, skip ? 0.0 : P.maxcompete, skip ? 0.0 : P.maxsurrogate, P.usesurrogate,
                                                        P.surrogatestyle, P.maxdepth, 0.0);
  Rcpp::NumericVector parms, ymat(n), wt(n, 1.0), cost(p, 1.0);
  double c1 = 0, c2 = 0, pr1 = 0, pr2 = 0, cf1 = 0, cf2 = 0;
  if (P.method == 3) {                               // rpart.class(): codes 1, 2; prior = counts / sum(counts); loss 1 - I
    for (int i = 0; i < n; ++i) { ymat[i] = y[i] == 1.0 ? 2.0 : 1.0; if (y[i] == 1.0) c2 += 1; else c1 += 1; }
    class_priors(c1, c2, &pr1, &pr2, &cf1, &cf2);
    parms = Rcpp::NumericVector::create(pr1, pr2, 0.0, 1.0, 1.0, 0.0, (double) P.split);
  } else { for (int i = 0; i < n; ++i) ymat[i] = y[i]; parms = Rcpp::NumericVector::create(0.0); }
  Rcpp::NumericMatrix xm(n, p); std::copy(X, X + (std::size_t) n * p, xm.begin());
  CallData c; c.pred = false; c.nargs = 11;
  SEXP a[11] = {ncat, method, opt, parms, xvals, xgrp, ymat, xm, wt, ny, cost}; std::copy(a, a + 11, c.args);
  SEXP res = PROTECT(safe_call(c));
  if (Rf_isNull(res)) { UNPROTECT(1); vmaxset(vmax); return t; }
  Rcpp::List L(res);
  Rcpp::IntegerMatrix inode = L["inode"]; Rcpp::NumericMatrix dnode = L["dnode"];
  const int nnode = inode.nrow();
  t.nnode = nnode; t.usesur = (int) P.usesurrogate;
  t.leafval.resize(nnode);
  if (P.method == 3) {                               // yprob: dnode class counts %*% diag(prior / pmax(1, counts)), / rowSums
    for (int r = 0; r < nnode; ++r) t.leafval[r] = class_value(dnode(r, 4), dnode(r, 5), cf1, cf2);
  } else for (int r = 0; r < nnode; ++r) t.leafval[r] = dnode(r, 3);
  Rcpp::IntegerMatrix isplit = L["isplit"]; Rcpp::NumericMatrix dsplit = L["dsplit"];
  t.nsplit = isplit.nrow();
  if (t.nsplit > 0) {
    t.nnum.resize(nnode); t.nodes.resize((std::size_t) nnode * 4);
    std::vector<int> ncomp(nnode), nsur(nnode), isn(nnode);
    for (int r = 0; r < nnode; ++r) { t.nnum[r] = inode(r, 0); ncomp[r] = std::max(0, inode(r, 2) - 1); nsur[r] = inode(r, 3); isn[r] = inode(r, 1) != 0; }
    int cum = 0;                                     // pred.rpart(): index of each node's first split, 0 for a leaf
    for (int r = 0; r < nnode; ++r) {
      int idx = 1 + cum; cum += isn[r] + ncomp[r] + nsur[r];
      t.nodes[r] = inode(r, 4); t.nodes[r + nnode] = ncomp[r]; t.nodes[r + 2 * nnode] = nsur[r]; t.nodes[r + 3 * nnode] = isn[r] ? idx : 0;
    }
    t.vnum.resize(t.nsplit); t.split.resize((std::size_t) t.nsplit * 5);
    for (int s = 0; s < t.nsplit; ++s) {
      t.vnum[s] = isplit(s, 0);
      t.split[s] = isplit(s, 1); t.split[s + t.nsplit] = isplit(s, 2);
      t.split[s + 2 * t.nsplit] = dsplit(s, 0); t.split[s + 3 * t.nsplit] = dsplit(s, 1); t.split[s + 4 * t.nsplit] = dsplit(s, 2);
    }
  }
  UNPROTECT(1); vmaxset(vmax);
  t.ok = true;
  return t;
}
}  // namespace

bool predict(const Tree& t, const double* Xnew, int m, int ld, int p, double* out) {
  if (t.own) { predict_own(t, Xnew, m, ld, out); return true; }
  if (t.nsplit == 0) { for (int i = 0; i < m; ++i) out[i] = t.leafval[0]; return true; }   // root-only tree
  const void* vmax = vmaxget();
  Rcpp::NumericVector xd((std::size_t) m * p); Rcpp::IntegerVector xmiss((std::size_t) m * p);
  for (int j = 0; j < p; ++j) for (int i = 0; i < m; ++i) { double v = Xnew[i + (std::size_t) ld * j]; xd[i + (std::size_t) m * j] = v; xmiss[i + (std::size_t) m * j] = ISNAN(v); }
  Rcpp::IntegerVector dimx = Rcpp::IntegerVector::create(m, p), nnode = Rcpp::IntegerVector::create(t.nnode), nsplit = Rcpp::IntegerVector::create(t.nsplit, 5),
                      dimc = Rcpp::IntegerVector::create(0, 0), nnum(t.nnum.begin(), t.nnum.end()), nodes(t.nodes.begin(), t.nodes.end()),
                      vnum(t.vnum.begin(), t.vnum.end()), csplit(0), usesur = Rcpp::IntegerVector::create(t.usesur);
  Rcpp::NumericVector split(t.split.begin(), t.split.end());
  CallData c; c.pred = true; c.nargs = 12;
  SEXP a[12] = {dimx, nnode, nsplit, dimc, nnum, nodes, vnum, split, csplit, usesur, xd, xmiss}; std::copy(a, a + 12, c.args);
  SEXP res = PROTECT(safe_call(c));
  bool ok = !Rf_isNull(res);
  if (ok) { const int* w = INTEGER(res); for (int i = 0; i < m; ++i) out[i] = t.leafval[w[i] - 1]; }
  UNPROTECT(1); vmaxset(vmax);
  return ok;
}

namespace {

// ---- which code grows the trees: decided once per method and session by comparison with the installed rpart ----
int own_states[2] = {0, 0};                          // anova, class: 0 not decided yet

// Whether the tree grown here (b, with its node and split details) is the tree rpart's routine returned (a): the same
// nodes with the same numbers, sizes and values, and the same splits (predictor, point, direction, count, improvement),
// doubles compared bit for bit
bool same_tree(const Tree& a, const Tree& b) {
  if (!a.ok || !b.ok || !b.own || a.nnode != b.nnode || a.nsplit != b.nsplit) return false;
  const int nn = a.nnode, ns = a.nsplit;
  if ((int) a.leafval.size() != nn || (int) b.leafval.size() != nn || std::memcmp(a.leafval.data(), b.leafval.data(), sizeof(double) * nn) != 0) return false;
  if (ns == 0) return true;
  if ((int) b.nnum.size() != nn || (int) b.o_nobs.size() != nn || (int) b.o_improve.size() != ns || (int) b.o_count.size() != ns) return false;
  int s = 0;
  for (int r = 0; r < nn; ++r) {
    if (a.nnum[r] != b.nnum[r] || a.nodes[r] != b.o_nobs[r]) return false;
    if (b.o_var[r] < 0) { if (a.nodes[r + 3 * nn] != 0) return false; continue; }
    if (s >= ns || a.nodes[r + 3 * nn] != s + 1 || a.vnum[s] != b.o_var[r] + 1) return false;
    if (a.split[s] != (double) b.o_count[s] || a.split[s + ns] != (double) b.o_dir[r]) return false;
    if (std::memcmp(&a.split[s + 2 * ns], &b.o_improve[s], sizeof(double)) != 0 || std::memcmp(&a.split[s + 3 * ns], &b.o_split[r], sizeof(double)) != 0) return false;
    ++s;
  }
  return s == ns;
}

// rpart's routine against the code here on one dataset: 1 the same tree and the same predictions for the rows of
// Xnew, 0 not the same, -1 no comparison (one of the two has no tree for this dataset)
int compare_one(const double* X, int n, int p, const double* y, const Params& P0, int variant, const double* Xnew, int m) {
  Params P = P0; P.skip_search = true;
  Tree a = fit_rpart(X, n, p, y, P, true);
  Tree b; const bool grown = grow_own(X, n, p, y, P, variant, true, b);
  if (!a.ok || !grown) return -1;
  if (!same_tree(a, b)) return 0;
  if (m > 0) {
    std::vector<double> pa(m), pb(m);
    if (!predict(a, Xnew, m, m, p, pa.data())) return -1;
    predict_own(b, Xnew, m, m, pb.data());
    if (std::memcmp(pa.data(), pb.data(), sizeof(double) * m) != 0) return 0;
  }
  return 1;
}

// A generator of its own, so that the comparison leaves R's random numbers alone
struct Draws { unsigned long long s; double unif() { s ^= s >> 12; s ^= s << 25; s ^= s >> 27; return (double) ((s * 2685821657736338717ULL) >> 11) * (1.0 / 9007199254740992.0); } };

// Datasets of 8 to 300 rows with continuous, rounded (tied) and binary predictors, continuous, tied and binary outcomes,
// and six settings of minsplit, minbucket, cp and maxdepth (both splitting rules for classes): the first kernel
// variant that reproduces rpart's routine on every one of them, or -1
int decide(int method) {
  static const int sizes[] = {8, 20, 40, 80, 160, 300}, ps[] = {1, 4};
  static const double controls[][4] = {{20, 7, 0.01, 30}, {10, 3, 0.001, 30}, {2, 1, 0.0, 30}, {5, 2, 0.05, 30}, {20, 7, 0.01, 2}, {6, 2, 0.0001, 4}};
  for (int variant = 1; variant <= 2; ++variant) {
    Draws d{0x9E3779B97F4A7C15ULL + 1000003ULL * (unsigned long long) method}; for (int i = 0; i < 20; ++i) d.unif();
    bool all = true; int compared = 0;
    for (int n : sizes) for (int p : ps) for (int kind = 0; kind < 3 && all; ++kind) {
      const int m = 40; std::vector<double> X((std::size_t) n * p), y(n), Xnew((std::size_t) m * p);
      for (int j = 0; j < p; ++j) { const int type = (j + kind) % 3;
        for (int i = 0; i < n + m; ++i) { double v = 4.0 * d.unif() - 2.0; if (type == 1) v = std::floor(v * 5.0 + 0.5) / 5.0; else if (type == 2) v = v > 0.3 ? 1.0 : 0.0;
          if (i < n) X[i + (std::size_t) n * j] = v; else Xnew[(i - n) + (std::size_t) m * j] = v; } }
      for (int i = 0; i < m / 2; ++i) for (int j = 0; j < p; ++j) Xnew[i + (std::size_t) m * j] = X[(i * 7) % n + (std::size_t) n * j];   // some rows of X itself
      for (int i = 0; i < n; ++i) { double eta = X[i] - (p > 1 ? 0.6 * X[i + (std::size_t) n] : 0.0) + (p > 2 ? 0.5 * X[i] * X[i + (std::size_t) n * 2] : 0.0);
        if (method == 3) y[i] = d.unif() < 1.0 / (1.0 + std::exp(-1.5 * eta)) ? 1.0 : 0.0;
        else { y[i] = eta + 2.0 * d.unif() - 1.0; if (kind == 2) y[i] = std::floor(y[i] * 2.0 + 0.5) / 2.0; } }
      for (const double* c : controls) for (int split = 1; split <= (method == 3 ? 2 : 1) && all; ++split) {
        Params P; P.method = method; P.minsplit = c[0]; P.minbucket = c[1]; P.cp = c[2]; P.maxdepth = c[3]; P.split = split;
        const int r = compare_one(X.data(), n, p, y.data(), P, variant, Xnew.data(), m);
        if (r == 0) all = false; else if (r == 1) ++compared;
      }
    }
    if (all && compared >= 100) return variant;
  }
  return -1;
}

}  // namespace

int compare_one_public(const double* X, int n, int p, const double* y, const Params& P, int variant, const double* Xnew, int m) {
  return compare_one(X, n, p, y, P, variant, Xnew, m);
}

int own_state(int method) {
  int& st = own_states[method == 3 ? 1 : 0];
  if (st == 0) st = decide(method);
  return st;
}

}  // namespace rpt

// How the trees of the "anova" and "class" methods are grown where no value is missing: 1 or 2 by the code here (which
// of its two ways of rounding reproduces the installed rpart), -1 by rpart's routine. The first call makes the comparison.
// [[Rcpp::export(.rpart_own_state_cpp)]]
Rcpp::IntegerVector rpart_own_state_cpp() {
  Rcpp::IntegerVector out = Rcpp::IntegerVector::create(rpt::own_state(1), rpt::own_state(3));
  out.names() = Rcpp::CharacterVector::create("anova", "class");
  return out;
}

namespace {
rpt::Params params_from(const Rcpp::List& L) {
  rpt::Params P; P.method = Rcpp::as<int>(L["method"]); P.minsplit = Rcpp::as<double>(L["minsplit"]); P.minbucket = Rcpp::as<double>(L["minbucket"]);
  P.cp = Rcpp::as<double>(L["cp"]); P.maxcompete = Rcpp::as<double>(L["maxcompete"]); P.maxsurrogate = Rcpp::as<double>(L["maxsurrogate"]);
  P.usesurrogate = Rcpp::as<double>(L["usesurrogate"]); P.surrogatestyle = Rcpp::as<double>(L["surrogatestyle"]); P.maxdepth = Rcpp::as<double>(L["maxdepth"]);
  P.split = Rcpp::as<int>(L["split"]);
  if (L.containsElementNamed("skip_search")) P.skip_search = Rcpp::as<bool>(L["skip_search"]);
  if (L.containsElementNamed("own")) P.own = Rcpp::as<bool>(L["own"]);
  return P;
}
}  // namespace

// One fit and its predictions for newx (for the cv_model's fit/predict pair: the fit is kept as an external tree).
// [[Rcpp::export(.rpart_fit_predict_cpp)]]
Rcpp::NumericVector rpart_fit_predict_cpp(const Rcpp::NumericMatrix& X, const Rcpp::NumericVector& y, const Rcpp::List& params, const Rcpp::NumericMatrix& newx) {
  const bool complete = !rpt::any_missing(X.begin(), (std::size_t) X.nrow() * X.ncol()) && !rpt::any_missing(newx.begin(), (std::size_t) newx.nrow() * newx.ncol());
  rpt::Tree t = rpt::fit(X.begin(), X.nrow(), X.ncol(), y.begin(), params_from(params), complete);
  Rcpp::NumericVector out(newx.nrow(), NA_REAL);
  if (!t.ok) return Rcpp::NumericVector(0);
  rpt::predict(t, newx.begin(), newx.nrow(), newx.nrow(), newx.ncol(), out.begin());
  return out;
}

// A whole K-fold run (cv_model's run hook).
// [[Rcpp::export(.rpart_run_cpp)]]
Rcpp::List rpart_run_cpp(const Rcpp::NumericMatrix& X, const Rcpp::NumericVector& y, const Rcpp::IntegerVector& folds, int K, const Rcpp::List& params) {
  rpt::Params P = params_from(params); const int n = X.nrow(), p = X.ncol();
  const bool complete = !rpt::any_missing(X.begin(), (std::size_t) n * p);        // every fold trains on and predicts rows of X
  Rcpp::NumericVector pred(n, NA_REAL); int no_pred = 0;
  // the folds share one sort of each predictor without ties (and so do the runs of the same rows)
  const rpt::BlockSort* bs = complete && P.own && P.skip_search ? rpt::block_sort(X.begin(), n, p) : nullptr;
  std::vector<int> presorted, scratch; std::vector<unsigned char> have;
  for (int k = 1; k <= K; ++k) {
    std::vector<int> tr, te; for (int i = 0; i < n; ++i) { if (folds[i] == k) te.push_back(i); else tr.push_back(i); }
    if (te.empty()) continue;
    std::vector<double> Xt((std::size_t) tr.size() * p), yt(tr.size()), Xe((std::size_t) te.size() * p);
    for (int j = 0; j < p; ++j) { for (std::size_t r = 0; r < tr.size(); ++r) Xt[r + tr.size() * j] = X(tr[r], j); for (std::size_t r = 0; r < te.size(); ++r) Xe[r + te.size() * j] = X(te[r], j); }
    for (std::size_t r = 0; r < tr.size(); ++r) yt[r] = y[tr[r]];
    rpt::SortHint hint{nullptr, nullptr};
    const bool hinted = bs && rpt::sort_hint(*bs, tr.data(), (int) tr.size(), presorted, have, scratch);
    if (hinted) { hint.presorted = presorted.data(); hint.have = have.data(); }
    rpt::Tree t = rpt::fit(Xt.data(), tr.size(), p, yt.data(), P, complete, hinted ? &hint : nullptr);
    if (!t.ok) { ++no_pred; continue; }
    std::vector<double> pr(te.size());
    if (!rpt::predict(t, Xe.data(), te.size(), te.size(), p, pr.data())) { ++no_pred; continue; }
    bool fin = true; for (double v : pr) if (!R_finite(v)) fin = false;
    if (!fin) { ++no_pred; continue; }
    for (std::size_t r = 0; r < te.size(); ++r) pred[te[r]] = pr[r];
  }
  return Rcpp::List::create(Rcpp::Named("p") = pred, Rcpp::Named("n_no_pred") = no_pred, Rcpp::Named("n_rank_deficient") = 0,
                            Rcpp::Named("n_not_converged") = 0, Rcpp::Named("n_warn") = 0);
}

// rpart's routine against the tree-growing code here on the given data (tests): 1 the same tree, node for node and bit
// for bit, and the same predictions for newx; 0 not the same; -1 no comparison
// [[Rcpp::export(.rpart_own_compare_cpp)]]
int rpart_own_compare_cpp(const Rcpp::NumericMatrix& X, const Rcpp::NumericVector& y, const Rcpp::List& params, const Rcpp::NumericMatrix& newx, int variant) {
  return rpt::compare_one_public(X.begin(), X.nrow(), X.ncol(), y.begin(), params_from(params), variant, newx.begin(), newx.nrow());
}
