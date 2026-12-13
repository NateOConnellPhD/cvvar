// rpart() refits in C++: rpart 4.1.23's C code (Therneau, Atkinson and Ripley; GPL-2 | GPL-3; the files rpart.c,
// partition.c, ... in this directory, unchanged but for its routine registration, which is not used) called directly,
// with rpart()'s R code for numeric predictors and the "class" and "anova" methods done step for step: rpart.class()
// and rpart.anova(), rpart.control()'s option vector, the frame rpart() builds, pred.rpart() and predict.rpart().
// The internal cross-validation (xval) is skipped: it never changes the tree or its predictions (tested), only the
// cp table's cross-validated error, which prediction does not use.

#include <Rcpp.h>
#include <R_ext/Memory.h>
#include <vector>
#include <algorithm>
#include "rpart_cpp.h"

extern "C" {
SEXP rpart(SEXP ncat2, SEXP method2, SEXP opt2, SEXP parms2, SEXP xvals2, SEXP xgrp2, SEXP ymat2, SEXP xmat2, SEXP wt2, SEXP ny2, SEXP cost2);
SEXP pred_rpart(SEXP dimx, SEXP nnode, SEXP nsplit, SEXP dimc, SEXP nnum, SEXP nodes2, SEXP vnum, SEXP split2, SEXP csplit2, SEXP usesur,
                SEXP xdata2, SEXP xmiss2);
}

namespace rpt {
namespace {

struct CallData { SEXP args[12]; int nargs; bool pred; SEXP result; };
SEXP body(void* d) {
  CallData* c = static_cast<CallData*>(d);
  return c->pred ? pred_rpart(c->args[0], c->args[1], c->args[2], c->args[3], c->args[4], c->args[5], c->args[6], c->args[7], c->args[8],
                              c->args[9], c->args[10], c->args[11])
                 : rpart(c->args[0], c->args[1], c->args[2], c->args[3], c->args[4], c->args[5], c->args[6], c->args[7], c->args[8],
                         c->args[9], c->args[10]);
}
SEXP on_error(SEXP, void*) { return R_NilValue; }
// rpart's C code signals errors through R; they are caught here (R_NilValue) instead of unwinding through C++
SEXP safe_call(CallData& c) { return R_tryCatchError(body, &c, on_error, nullptr); }

}  // namespace

Tree fit(const double* X, int n, int p, const double* y, const Params& P) {
  Tree t; t.ok = false;
  const void* vmax = vmaxget();                      // rpart's R_alloc memory is released after each fit
  Rcpp::IntegerVector ncat(p, 0), method = Rcpp::IntegerVector::create(P.method), xvals = Rcpp::IntegerVector::create(0),
                      xgrp = Rcpp::IntegerVector::create(0), ny = Rcpp::IntegerVector::create(1);
  Rcpp::NumericVector opt = Rcpp::NumericVector::create(P.minsplit, P.minbucket, P.cp, P.maxcompete, P.maxsurrogate, P.usesurrogate,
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
  CallData c; c.pred = false;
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
  CallData c; c.pred = true;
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
  return P;
}
}  // namespace

// One fit and its predictions for newx (for the cv_model's fit/predict pair: the fit is kept as an external tree).
// [[Rcpp::export(.rpart_fit_predict_cpp)]]
Rcpp::NumericVector rpart_fit_predict_cpp(const Rcpp::NumericMatrix& X, const Rcpp::NumericVector& y, const Rcpp::List& params, const Rcpp::NumericMatrix& newx) {
  rpt::Tree t = rpt::fit(X.begin(), X.nrow(), X.ncol(), y.begin(), params_from(params));
  Rcpp::NumericVector out(newx.nrow(), NA_REAL);
  if (!t.ok) return Rcpp::NumericVector(0);
  rpt::predict(t, newx.begin(), newx.nrow(), newx.nrow(), newx.ncol(), out.begin());
  return out;
}

// A whole K-fold run (cv_model's run hook).
// [[Rcpp::export(.rpart_run_cpp)]]
Rcpp::List rpart_run_cpp(const Rcpp::NumericMatrix& X, const Rcpp::NumericVector& y, const Rcpp::IntegerVector& folds, int K, const Rcpp::List& params) {
  rpt::Params P = params_from(params); const int n = X.nrow(), p = X.ncol();
  Rcpp::NumericVector pred(n, NA_REAL); int no_pred = 0;
  for (int k = 1; k <= K; ++k) {
    std::vector<int> tr, te; for (int i = 0; i < n; ++i) { if (folds[i] == k) te.push_back(i); else tr.push_back(i); }
    if (te.empty()) continue;
    std::vector<double> Xt((std::size_t) tr.size() * p), yt(tr.size()), Xe((std::size_t) te.size() * p);
    for (int j = 0; j < p; ++j) { for (std::size_t r = 0; r < tr.size(); ++r) Xt[r + tr.size() * j] = X(tr[r], j); for (std::size_t r = 0; r < te.size(); ++r) Xe[r + te.size() * j] = X(te[r], j); }
    for (std::size_t r = 0; r < tr.size(); ++r) yt[r] = y[tr[r]];
    rpt::Tree t = rpt::fit(Xt.data(), tr.size(), p, yt.data(), P);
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
