// rpart() refits in C++: rpart()'s R code for numeric predictors and the "class" and "anova" methods done step for step
// (rpart.class() and rpart.anova(), rpart.control()'s option vector, the frame rpart() builds, pred.rpart() and
// predict.rpart()), with the tree grown and predicted by the installed rpart's own compiled routines (C_rpart and
// C_pred_rpart), so that a refit is the user's rpart on every platform, however that rpart was compiled.
// The internal cross-validation (xval) is skipped: it never changes the tree or its predictions (tested), only the
// cp table's cross-validated error, which prediction does not use.
// Where no row has a missing value, in the rows the tree is grown from or in the rows it predicts, the searches for
// surrogate and competitor splits are skipped too (maxsurrogate = maxcompete = 0 in the call): a surrogate split is
// used only for a row whose value of the splitting variable is missing, and competitor splits are only listed, so
// the tree's splits, its node values and its predictions are the same (tested), in about a third less time on a few
// hundred rows. options(cvvar.rpart_skip_search = FALSE), set before the model is built, keeps the searches.

#include "no_fma.h"
#include <Rcpp.h>
#include <R_ext/Memory.h>
#include <vector>
#include <algorithm>
#include "rpart_cpp.h"

namespace rpt {
namespace {

struct CallData { SEXP args[12]; int nargs; bool pred; SEXP result; };
// .Call(rpart:::C_rpart, ...) or .Call(rpart:::C_pred_rpart, ...), as rpart() and pred.rpart() make it
SEXP body(void* d) {
  CallData* c = static_cast<CallData*>(d);
  SEXP ns = PROTECT(R_FindNamespace(PROTECT(Rf_mkString("rpart"))));
  SEXP fn = PROTECT(Rf_findVarInFrame(ns, Rf_install(c->pred ? "C_pred_rpart" : "C_rpart")));
  if (fn == R_UnboundValue) Rf_error("rpart's compiled routines were not found");
  if (TYPEOF(fn) == PROMSXP) fn = Rf_eval(fn, ns);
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

bool any_missing(const double* x, std::size_t len) { for (std::size_t i = 0; i < len; ++i) if (ISNAN(x[i])) return true; return false; }

Tree fit(const double* X, int n, int p, const double* y, const Params& P, bool no_missing) {
  Tree t; t.ok = false;
  const bool skip = P.skip_search && no_missing;
  const void* vmax = vmaxget();                      // rpart's R_alloc memory is released after each fit
  Rcpp::IntegerVector ncat(p, 0), method = Rcpp::IntegerVector::create(P.method), xvals = Rcpp::IntegerVector::create(0),
                      xgrp = Rcpp::IntegerVector::create(0), ny = Rcpp::IntegerVector::create(1);
  Rcpp::NumericVector opt = Rcpp::NumericVector::create(P.minsplit, P.minbucket, P.cp, skip ? 0.0 : P.maxcompete, skip ? 0.0 : P.maxsurrogate, P.usesurrogate,
                                                        P.surrogatestyle, P.maxdepth, 0.0);
  Rcpp::NumericVector parms, ymat(n), wt(n, 1.0), cost(p, 1.0);
  double c1 = 0, c2 = 0, pr1 = 0, pr2 = 0;
  if (P.method == 3) {                               // rpart.class(): codes 1, 2; prior = counts / sum(counts); loss 1 - I
    for (int i = 0; i < n; ++i) { ymat[i] = y[i] == 1.0 ? 2.0 : 1.0; if (y[i] == 1.0) c2 += 1; else c1 += 1; }
    long double s = 0; s += c1; s += c2; double tot = (double) s;
    pr1 = c1 / tot; pr2 = c2 / tot;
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
    const double f1 = pr1 / std::max(1.0, c1), f2 = pr2 / std::max(1.0, c2);
    for (int r = 0; r < nnode; ++r) { double t1 = dnode(r, 4) * f1, t2 = dnode(r, 5) * f2; long double s = 0; s += t1; s += t2; t.leafval[r] = t2 / (double) s; }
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

bool predict(const Tree& t, const double* Xnew, int m, int ld, int p, double* out) {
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

}  // namespace rpt

namespace {
rpt::Params params_from(const Rcpp::List& L) {
  rpt::Params P; P.method = Rcpp::as<int>(L["method"]); P.minsplit = Rcpp::as<double>(L["minsplit"]); P.minbucket = Rcpp::as<double>(L["minbucket"]);
  P.cp = Rcpp::as<double>(L["cp"]); P.maxcompete = Rcpp::as<double>(L["maxcompete"]); P.maxsurrogate = Rcpp::as<double>(L["maxsurrogate"]);
  P.usesurrogate = Rcpp::as<double>(L["usesurrogate"]); P.surrogatestyle = Rcpp::as<double>(L["surrogatestyle"]); P.maxdepth = Rcpp::as<double>(L["maxdepth"]);
  P.split = Rcpp::as<int>(L["split"]);
  if (L.containsElementNamed("skip_search")) P.skip_search = Rcpp::as<bool>(L["skip_search"]);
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
  for (int k = 1; k <= K; ++k) {
    std::vector<int> tr, te; for (int i = 0; i < n; ++i) { if (folds[i] == k) te.push_back(i); else tr.push_back(i); }
    if (te.empty()) continue;
    std::vector<double> Xt((std::size_t) tr.size() * p), yt(tr.size()), Xe((std::size_t) te.size() * p);
    for (int j = 0; j < p; ++j) { for (std::size_t r = 0; r < tr.size(); ++r) Xt[r + tr.size() * j] = X(tr[r], j); for (std::size_t r = 0; r < te.size(); ++r) Xe[r + te.size() * j] = X(te[r], j); }
    for (std::size_t r = 0; r < tr.size(); ++r) yt[r] = y[tr[r]];
    rpt::Tree t = rpt::fit(Xt.data(), tr.size(), p, yt.data(), P, complete);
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
