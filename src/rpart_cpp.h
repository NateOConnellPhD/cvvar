// rpart() refits in C++ (src/rpart_cpp.cpp): rpart's own C code with rpart()'s R code around it.
#ifndef CVVAR_RPART_CPP_H
#define CVVAR_RPART_CPP_H
#include <vector>
#include <cstddef>
#include <algorithm>

namespace rpt {

struct Params {
  int method = 3;                 // 1 anova, 3 class
  double minsplit = 20, minbucket = 7, cp = 0.01, maxcompete = 4, maxsurrogate = 5, usesurrogate = 2, surrogatestyle = 0, maxdepth = 30;
  int split = 1;                  // class: 1 gini, 2 information
  bool skip_search = true;        // leave out the surrogate and competitor searches where no row has a missing value
  bool own = true;                // grow the tree with rpart's algorithm here (rpart_own.cpp) where no row has a missing value
};

// The fitted tree in the form pred.rpart() passes to the C prediction code, and each node's prediction on the
// response scale (class: the probability of the second class; anova: the node mean).
struct Tree { bool ok = false; int nnode = 0, nsplit = 0, usesur = 2; std::vector<int> nnum, nodes, vnum; std::vector<double> split, leafval;
              // a tree grown here (own): each node's splitting predictor (-1 for a leaf), split point, direction and children,
              // in rpart's node order; and, when asked for, what rpart reports of each node and split
              bool own = false; std::vector<int> o_var, o_dir, o_left, o_right, o_nobs, o_count; std::vector<double> o_split, o_improve; };

// rpart.class() and predict.rpart() for two classes with the class shares as priors: the priors, each divided by its
// class count, and a node's probability of the second class from its two class counts
inline void class_priors(double c1, double c2, double* pr1, double* pr2, double* f1, double* f2) {
  long double s = 0; s += c1; s += c2; const double tot = (double) s;
  *pr1 = c1 / tot; *pr2 = c2 / tot;
  *f1 = *pr1 / std::max(1.0, c1); *f2 = *pr2 / std::max(1.0, c2);
}
inline double class_value(double n1, double n2, double f1, double f2) {
  const double t1 = n1 * f1, t2 = n2 * f2; long double s = 0; s += t1; s += t2;
  return t2 / (double) s;
}

// The ascending order of the training rows by a predictor, where the caller already has it: presorted holds, for each
// predictor (n values each), the positions 0..n-1 of the training matrix's rows in ascending order of that predictor;
// have[j] says whether predictor j's order is there. Only for predictors without tied values among those rows, whose
// ascending order is unique, so that it is the order rpart's own sort gives.
struct SortHint { const int* presorted; const unsigned char* have; };

// The ascending order of every tie-free predictor of a block of rows (n x p, column-major), kept while later calls
// bring the same block, value for value: the folds and runs of a block then sort its predictors once.
struct BlockSort { int n = 0, p = 0; unsigned long long stamp = 0; bool complete = false; std::vector<double> X; std::vector<int> order; std::vector<unsigned char> tie_free; };
const BlockSort* block_sort(const double* X, int n, int p);
// The hint for training rows tr (distinct rows of the block, in the order of the training matrix's rows). False (no
// hint) when a row repeats.
bool sort_hint(const BlockSort& bs, const int* tr, int nt, std::vector<int>& presorted, std::vector<unsigned char>& have, std::vector<int>& scratch);

// X: n x p column-major numeric predictors; y: 0/1 (class) or numeric (anova). no_missing: neither these rows nor
// the rows the tree will predict have a missing value; the tree is then grown without rpart's searches for surrogate
// and competitor splits (P.skip_search), which change neither its splits nor its predictions there.
Tree fit(const double* X, int n, int p, const double* y, const Params& P, bool no_missing = false, const SortHint* hint = nullptr);
// Whether any of the len values is missing (NA or NaN)
bool any_missing(const double* x, std::size_t len);
bool predict(const Tree& t, const double* Xnew, int m, int ld, int p, double* out);

// rpart_own.cpp: the tree grown here, and its predictions
bool grow_own(const double* X, int n, int p, const double* y, const Params& P, int variant, bool full, Tree& t, const SortHint* hint = nullptr);
void predict_own(const Tree& t, const double* Xnew, int m, int ld, double* out);
// How trees are grown for a method (1 anova, 3 class) where no value is missing: 1 or 2 here (the kernels with a*b + c
// rounded in two steps, or fused), -1 by rpart's routine. Decided at the first call by comparing with the installed rpart.
int own_state(int method);
int compare_one_public(const double* X, int n, int p, const double* y, const Params& P, int variant, const double* Xnew, int m);

}  // namespace rpt
#endif
