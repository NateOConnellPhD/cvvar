// rpart's tree growing for numeric predictors without missing values, in cvvar: rpart.c, partition.c, bsplit.c,
// nodesplit.c, mysort.c, anova.c and gini.c of rpart (Therneau, Atkinson and Ripley; GPL-2 | GPL-3) with the branches a
// refit here never takes left out (categorical predictors, missing values and surrogates, competitor lists, weights,
// the internal cross-validation, the cp table). What is left is rpart's own sequence of operations: the same sort, the
// same order of observations in every sum, the same expressions, the same comparisons. Calling rpart's routine through
// R costs more than the tree on a few hundred rows (R objects for every argument and result, rpart's memory
// management, pointers to every response); here a fit works in buffers kept between fits.
//
// A refit must be the installed rpart's tree to the last bit, and how that rpart was compiled is not known: clang fuses
// a*b + c into one rounding by default on arm64, older builds do not, and the split criterion of the "class" method is
// the one place where that changes a number. So the kernels are compiled both ways (rpart_kernels.h), and before the
// first use in a session both are compared with the installed rpart's routine on a few hundred generated datasets
// (rpart_cpp.cpp): the way that reproduces it, node for node and bit for bit, is used; if neither does, every refit
// goes through rpart's routine as before.

#include "no_fma.h"
#include <cmath>
#include <cstddef>
#include <cstring>
#include <vector>
#include "rpart_cpp.h"

#define RPT_MAX_CLASS 2

namespace rpt {
namespace {

struct Gini { int numclass; bool entropy; double prior[RPT_MAX_CLASS], aprior[RPT_MAX_CLASS], freq[RPT_MAX_CLASS], loss[RPT_MAX_CLASS * RPT_MAX_CLASS]; };

struct Kernels {
  void (*anova_eval)(int, const double*, double*, double*, const double*);
  void (*anova_choose)(int, const double*, const double*, int, double*, double*, int*, double, const double*);
  void (*gini_init)(int, const double*, const double*, Gini*, const double*);
  void (*gini_eval)(int, const double*, double*, double*, const double*, Gini*);
  void (*gini_choose)(int, const double*, const double*, int, double*, double*, int*, const double*, const Gini*, const double*);
};

#ifdef __clang__
#pragma STDC FP_CONTRACT OFF
#endif
namespace two_steps {
#include "rpart_kernels.h"
const Kernels kernels = {anova_eval, anova_choose, gini_init, gini_eval, gini_choose_fast};
}
#ifdef __clang__
#pragma STDC FP_CONTRACT ON
#endif
namespace fused {
#include "rpart_kernels.h"
const Kernels kernels = {anova_eval, anova_choose, gini_init, gini_eval, gini_choose_fast};
}
#ifdef __clang__
#pragma STDC FP_CONTRACT OFF
#endif

// mysort(): rpart's quicksort of x carrying cvec along. The order it leaves tied values in decides the order of the
// observations in later sums, so it is rpart's routine line for line.
void mysort(int start, int stop, double* x, int* cvec) {
  int i, j, k;
  double temp, median;
  int tempd;
  while (start < stop) {
    if ((stop - start) < 11) {
      for (i = start + 1; i <= stop; i++) {
        temp = x[i];
        tempd = cvec[i];
        j = i - 1;
        while (j >= start && x[j] > temp) {
          x[j + 1] = x[j];
          cvec[j + 1] = cvec[j];
          j--;
        }
        x[j + 1] = temp;
        cvec[j + 1] = tempd;
      }
      return;
    }
    i = start;
    j = stop;
    k = (start + stop) / 2;
    median = x[k];
    if (x[i] >= x[k]) {
      if (x[j] > x[k]) {
        if (x[i] > x[j])
          median = x[j];
        else
          median = x[i];
      }
    } else {
      if (x[j] < x[k]) {
        if (x[i] > x[j])
          median = x[i];
        else
          median = x[j];
      }
    }
    while (i < j) {
      while (x[i] < median)
        i++;
      while (x[j] > median)
        j--;
      if (i < j) {
        if (x[i] > x[j]) {
          temp = x[i];
          x[i] = x[j];
          x[j] = temp;
          tempd = cvec[i];
          cvec[i] = cvec[j];
          cvec[j] = tempd;
        }
        i++;
        j--;
      }
    }
    while (x[i] >= median && i > start)
      i--;
    while (x[j] <= median && j < stop)
      j++;
    if ((i - start) < (stop - j)) {
      if ((i - start) > 0)
        mysort(start, i, x, cvec);
      start = j;
    } else {
      if ((stop - j) > 0)
        mysort(j, stop, x, cvec);
      stop = i;
    }
  }
}

struct Node { double risk, complexity, sum_wt, improve, spoint; int num_obs, left, right, var, dir, count; double resp[RPT_MAX_CLASS + 2]; };

// Buffers kept between fits (one set per thread)
struct Work {
  std::vector<int> sorts, tempvec; std::vector<unsigned char> goes_left;
  std::vector<double> xtemp, ytemp, wt, ycode; std::vector<Node> nodes;
};

struct Grower {
  const Kernels* K; const double* X; const double* y; int n, p, method;
  int min_node, min_split, maxnode; double alpha, iscale;
  Gini gini; Work* w;

  void eval(int m, const double* yy, double* value, double* risk) {
    if (method == 1) K->anova_eval(m, yy, value, risk, w->wt.data()); else K->gini_eval(m, yy, value, risk, w->wt.data(), &gini);
  }

  // bsplit(): the best split of the node over the predictors; the first of equally good ones is kept
  void bsplit(int me, int n1, int n2) {
    double improve, split = 0.0; int csplit = 0; bool have = false;
    double* xtemp = w->xtemp.data(); double* ytemp = w->ytemp.data(); const double* wt = w->wt.data();
    const double myrisk = w->nodes[me].risk;
    for (int i = 0; i < p; i++) {
      const int* index = w->sorts.data() + (std::size_t) i * n; const double* xi = X + (std::size_t) i * n;
      int k = 0;
      for (int j = n1; j < n2; j++) { const int kk = index[j]; xtemp[k] = xi[kk]; ytemp[k] = y[kk]; k++; }
      if (k == 0 || xtemp[0] == xtemp[k - 1]) continue;
      if (method == 1) K->anova_choose(k, ytemp, xtemp, min_node, &improve, &split, &csplit, myrisk, wt);
      else K->gini_choose(k, ytemp, xtemp, min_node, &improve, &split, &csplit, wt, &gini, w->nodes[me].resp + 1);
      if (improve > iscale) iscale = improve;
      if (improve > (iscale * 1e-10)) {
        Node& nd = w->nodes[me];
        if (!have || improve > nd.improve) { nd.improve = improve; nd.var = i; nd.spoint = split; nd.count = k; nd.dir = csplit; have = true; }
      }
    }
    if (!have) w->nodes[me].var = -1;
  }

  // nodesplit(): send the node's observations left or right and reorder every predictor's sorted list to match,
  // keeping the order within each side
  void nodesplit(int me, int n1, int n2, int* nnleft, int* nnright) {
    const Node& nd = w->nodes[me]; const int pvar = nd.var; const double psplit = nd.spoint; const int extra = nd.dir;
    const double* xp = X + (std::size_t) pvar * n; const int* sp = w->sorts.data() + (std::size_t) pvar * n;
    unsigned char* gl = w->goes_left.data(); int* tempvec = w->tempvec.data();
    int nleft = 0, nright = 0;
    for (int i = n1; i < n2; i++) {
      const int j = sp[i]; int k;
      if (xp[j] < psplit) k = extra; else k = -extra;
      if (k == -1) { gl[j] = 1; nleft++; } else { gl[j] = 0; nright++; }
    }
    for (int k = 0; k < p; k++) {
      int* sindex = w->sorts.data() + (std::size_t) k * n;
      int i1 = n1, i2 = n1 + nleft;
      for (int i = n1; i < n2; i++) { const int j = sindex[i]; if (gl[j]) sindex[i1++] = j; else tempvec[i2++] = j; }
      for (int i = n1 + nleft; i < n2; i++) sindex[i] = tempvec[i];
    }
    *nnleft = nleft; *nnright = nright;
  }

  int new_node() { Node nd = Node(); nd.left = nd.right = nd.var = -1; w->nodes.push_back(nd); return (int) w->nodes.size() - 1; }

  // partition(): split the node and its children; returns the number of splits kept below it
  int partition(int nodenum, int me, double* sumrisk, int n1, int n2) {
    double tempcp, tempcp2, left_risk, right_risk, twt;
    int left_split, right_split, nleft, nright;
    const int m = n2 - n1;
    if (nodenum > 1) {
      const int* s0 = w->sorts.data(); double* ytemp = w->ytemp.data(); const double* wt = w->wt.data();
      twt = 0; int k = 0;
      for (int i = n1; i < n2; i++) { const int j = s0[i]; ytemp[k] = y[j]; twt += wt[j]; k++; }
      double value[RPT_MAX_CLASS + 2] = {0, 0, 0, 0}, risk = 0;
      eval(m, ytemp, value, &risk);
      Node& nd = w->nodes[me];
      for (int r = 0; r < RPT_MAX_CLASS + 2; r++) nd.resp[r] = value[r];
      nd.risk = risk; nd.num_obs = m; nd.sum_wt = twt;
      tempcp = nd.risk;
      if (tempcp > nd.complexity) tempcp = nd.complexity;
    } else tempcp = w->nodes[me].risk;
    if (w->nodes[me].num_obs < min_split || tempcp <= alpha || nodenum > maxnode) {
      Node& nd = w->nodes[me]; nd.complexity = alpha; *sumrisk = nd.risk; nd.left = nd.right = nd.var = -1;
      return 0;
    }
    bsplit(me, n1, n2);
    if (w->nodes[me].var < 0) {
      Node& nd = w->nodes[me]; nd.complexity = alpha; nd.left = nd.right = -1; *sumrisk = nd.risk;
      return 0;
    }
    nodesplit(me, n1, n2, &nleft, &nright);
    const int left = new_node();
    w->nodes[left].complexity = tempcp - alpha;
    w->nodes[me].left = left;
    left_split = partition(2 * nodenum, left, &left_risk, n1, n1 + nleft);
    tempcp = (w->nodes[me].risk - left_risk) / (left_split + 1);
    tempcp2 = (w->nodes[me].risk - w->nodes[left].risk);
    if (tempcp < tempcp2) tempcp = tempcp2;
    if (tempcp > w->nodes[me].complexity) tempcp = w->nodes[me].complexity;
    const int right = new_node();
    w->nodes[right].complexity = tempcp - alpha;
    w->nodes[me].right = right;
    right_split = partition(1 + 2 * nodenum, right, &right_risk, n1 + nleft, n1 + nleft + nright);
    const double myrisk = w->nodes[me].risk, lc = w->nodes[left].complexity, rc = w->nodes[right].complexity;
    tempcp = (myrisk - (left_risk + right_risk)) / (left_split + right_split + 1);
    if (rc > lc) {
      if (tempcp > lc) {
        left_risk = w->nodes[left].risk;
        left_split = 0;
        tempcp = (myrisk - (left_risk + right_risk)) / (left_split + right_split + 1);
        if (tempcp > rc) {
          right_risk = w->nodes[right].risk;
          right_split = 0;
        }
      }
    } else if (tempcp > rc) {
      right_split = 0;
      right_risk = w->nodes[right].risk;
      tempcp = (myrisk - (left_risk + right_risk)) / (left_split + right_split + 1);
      if (tempcp > lc) {
        left_risk = w->nodes[left].risk;
        left_split = 0;
      }
    }
    Node& nd = w->nodes[me];
    nd.complexity = (myrisk - (left_risk + right_risk)) / (left_split + right_split + 1);
    if (nd.complexity <= alpha) {
      nd.left = nd.right = nd.var = -1;                    // the node does not split after all
      *sumrisk = nd.risk;
      return 0;
    }
    *sumrisk = left_risk + right_risk;
    return left_split + right_split + 1;
  }
};

// The grown tree in rpart's order (a node, its left subtree, its right subtree), in the form Tree holds
void emit(const std::vector<Node>& nodes, int me, int id, int method, double f1, double f2, bool full, Tree& t) {
  const Node& nd = nodes[me];
  const int pos = (int) t.o_var.size();
  const bool leaf = nd.left < 0;
  t.o_var.push_back(leaf ? -1 : nd.var); t.o_split.push_back(leaf ? 0.0 : nd.spoint); t.o_dir.push_back(leaf ? 0 : nd.dir);
  t.o_left.push_back(-1); t.o_right.push_back(-1);
  t.leafval.push_back(method == 3 ? class_value(nd.resp[1], nd.resp[2], f1, f2) : nd.resp[0]);
  if (full) { t.nnum.push_back(id); t.o_nobs.push_back(nd.num_obs); if (!leaf) { t.o_improve.push_back(nd.improve); t.o_count.push_back(nd.count); } }
  if (!leaf) {
    t.o_left[pos] = (int) t.o_var.size(); emit(nodes, nd.left, 2 * id, method, f1, f2, full, t);
    t.o_right[pos] = (int) t.o_var.size(); emit(nodes, nd.right, 2 * id + 1, method, f1, f2, full, t);
  }
}

}  // namespace

// Grow the tree rpart() grows from complete numeric predictors X (n x p, column-major) and y (class: 0/1; anova:
// numeric). variant: 1 two-step rounding of a*b + c in the kernels, 2 fused. False (and no tree) where rpart's routine
// has to do it: fewer than two rows, a class absent from y, or a control value outside what this code covers.
// full: also keep each node's number, size and each split's improvement and count, for comparison with rpart's result.
bool grow_own(const double* X, int n, int p, const double* y, const Params& P, int variant, bool full, Tree& t, const SortHint* hint) {
  if (n < 2 || p < 1 || (P.method != 1 && P.method != 3) || (variant != 1 && variant != 2)) return false;
  if (!(P.minsplit >= 1 && P.minsplit < 2e9 && P.minbucket >= 1 && P.minbucket < 2e9 && P.maxdepth >= 0 && P.maxdepth <= 30) || !std::isfinite(P.cp)) return false;
  static thread_local Work work;
  Work& w = work;
  w.sorts.resize((std::size_t) n * p); w.tempvec.resize(n); w.goes_left.resize(n); w.xtemp.resize((std::size_t) n + 1); w.ytemp.resize(n);
  w.wt.assign(n, 1.0); w.nodes.clear();
  Grower g; g.K = variant == 2 ? &fused::kernels : &two_steps::kernels; g.X = X; g.n = n; g.p = p; g.method = P.method; g.w = &w;
  g.min_split = (int) P.minsplit; g.min_node = (int) P.minbucket; g.maxnode = (int) std::pow((double) 2.0, (double) P.maxdepth) - 1; g.iscale = 0.0;
  double f1 = 0, f2 = 0;
  if (P.method == 3) {                                  // rpart.class(): codes 1 and 2, prior = the class shares, loss 1 - I
    w.ycode.resize(n); double c1 = 0, c2 = 0;
    for (int i = 0; i < n; ++i) { w.ycode[i] = y[i] == 1.0 ? 2.0 : 1.0; if (y[i] == 1.0) c2 += 1; else c1 += 1; }
    if (c1 == 0 || c2 == 0) return false;
    double pr1, pr2; class_priors(c1, c2, &pr1, &pr2, &f1, &f2);
    const double parms[7] = {pr1, pr2, 0.0, 1.0, 1.0, 0.0, (double) P.split};
    g.K->gini_init(n, w.ycode.data(), parms, &g.gini, w.wt.data());
    if (g.gini.numclass != 2) return false;
    g.y = w.ycode.data();
  } else g.y = y;
  // the sort of every predictor, "once and for all" (rpart.c)
  for (int i = 0; i < p; i++) {
    const double* xi = X + (std::size_t) i * n; int* si = w.sorts.data() + (std::size_t) i * n;
    if (hint && hint->have[i]) {                       // no ties: the ascending order is unique, and the caller has it
      const int* hi = hint->presorted + (std::size_t) i * n;
      for (int k = 0; k < n; k++) si[k] = hi[k];
      continue;
    }
    for (int k = 0; k < n; k++) { if (!std::isfinite(xi[k])) return false; w.tempvec[k] = k; w.xtemp[k] = xi[k]; }
    mysort(0, n - 1, w.xtemp.data(), w.tempvec.data());
    for (int k = 0; k < n; k++) si[k] = w.tempvec[k];
  }
  // the top node (rpart.c): evaluated on the rows in their own order
  const int root = g.new_node();
  double temp = 0; for (int i = 0; i < n; i++) temp += w.wt[i];
  double value[RPT_MAX_CLASS + 2] = {0, 0, 0, 0}, risk = 0;
  g.eval(n, g.y, value, &risk);
  { Node& nd = w.nodes[root]; for (int r = 0; r < RPT_MAX_CLASS + 2; r++) nd.resp[r] = value[r]; nd.risk = risk; nd.num_obs = n; nd.sum_wt = temp; nd.complexity = risk; }
  g.alpha = P.cp * risk;
  g.partition(1, root, &temp, 0, n);
  t.own = true; t.o_var.clear(); t.o_split.clear(); t.o_dir.clear(); t.o_left.clear(); t.o_right.clear(); t.leafval.clear();
  t.nnum.clear(); t.o_nobs.clear(); t.o_improve.clear(); t.o_count.clear();
  emit(w.nodes, root, 1, P.method, f1, f2, full, t);
  t.nnode = (int) t.o_var.size(); t.nsplit = 0; for (int v : t.o_var) if (v >= 0) ++t.nsplit;
  t.usesur = (int) P.usesurrogate; t.ok = true;
  return true;
}

const BlockSort* block_sort(const double* X, int n, int p) {
  static thread_local BlockSort cache[4]; static thread_local unsigned long long clock = 0;
  if (n < 2 || p < 1) return nullptr;
  const std::size_t len = (std::size_t) n * p;
  BlockSort* oldest = &cache[0];
  for (BlockSort& b : cache) {
    if (b.n == n && b.p == p && std::memcmp(b.X.data(), X, len * sizeof(double)) == 0) { b.stamp = ++clock; return &b; }
    if (b.stamp < oldest->stamp) oldest = &b;
  }
  BlockSort& b = *oldest; b.n = n; b.p = p; b.stamp = ++clock;
  b.X.assign(X, X + len); b.order.resize(len); b.tie_free.assign(p, 0); b.complete = true;
  std::vector<double> xs(n);
  for (int j = 0; j < p; j++) {
    const double* xj = X + (std::size_t) j * n; int* oj = b.order.data() + (std::size_t) j * n;
    bool finite = true;
    for (int k = 0; k < n; k++) { if (xj[k] != xj[k]) b.complete = false; if (!std::isfinite(xj[k])) finite = false; oj[k] = k; xs[k] = xj[k]; }
    if (!finite) continue;
    mysort(0, n - 1, xs.data(), oj);
    bool ties = false;
    for (int k = 1; k < n; k++) if (xs[k] == xs[k - 1]) { ties = true; break; }
    b.tie_free[j] = !ties;
  }
  return &b;
}

bool sort_hint(const BlockSort& bs, const int* tr, int nt, std::vector<int>& presorted, std::vector<unsigned char>& have, std::vector<int>& scratch) {
  const int n = bs.n, p = bs.p;
  scratch.assign(n, -1);
  for (int k = 0; k < nt; k++) { if (tr[k] < 0 || tr[k] >= n || scratch[tr[k]] >= 0) return false; scratch[tr[k]] = k; }
  presorted.resize((std::size_t) nt * p); have.assign(p, 0);
  const int* pos = scratch.data();
  for (int j = 0; j < p; j++) {
    if (!bs.tie_free[j]) continue;
    const int* oj = bs.order.data() + (std::size_t) j * n; int* out = presorted.data() + (std::size_t) j * nt;
    int k = 0;
    for (int r = 0; r < n; r++) { const int q = pos[oj[r]]; if (q >= 0) out[k++] = q; }
    have[j] = 1;
  }
  return true;
}

// The predictions of a tree grown here: each row walked down the tree as pred_rpart.c does for a present value
void predict_own(const Tree& t, const double* Xnew, int m, int ld, double* out) {
  const int* var = t.o_var.data(); const int* dir = t.o_dir.data(); const int* left = t.o_left.data(); const int* right = t.o_right.data();
  const double* split = t.o_split.data();
  for (int i = 0; i < m; i++) {
    int node = 0;
    while (var[node] >= 0) {
      const int d = Xnew[i + (std::size_t) ld * var[node]] < split[node] ? dir[node] : -dir[node];
      node = d == -1 ? left[node] : right[node];
    }
    out[i] = t.leafval[node];
  }
}

}  // namespace rpt
