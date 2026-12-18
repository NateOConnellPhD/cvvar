// rpart() refits in C++ (src/rpart_cpp.cpp): rpart's own C code with rpart()'s R code around it.
#ifndef CVVAR_RPART_CPP_H
#define CVVAR_RPART_CPP_H
#include <vector>
#include <cstddef>

namespace rpt {

struct Params {
  int method = 3;                 // 1 anova, 3 class
  double minsplit = 20, minbucket = 7, cp = 0.01, maxcompete = 4, maxsurrogate = 5, usesurrogate = 2, surrogatestyle = 0, maxdepth = 30;
  int split = 1;                  // class: 1 gini, 2 information
  bool skip_search = true;        // leave out the surrogate and competitor searches where no row has a missing value
};

// The fitted tree in the form pred.rpart() passes to the C prediction code, and each node's prediction on the
// response scale (class: the probability of the second class; anova: the node mean).
struct Tree { bool ok = false; int nnode = 0, nsplit = 0, usesur = 2; std::vector<int> nnum, nodes, vnum; std::vector<double> split, leafval; };

// X: n x p column-major numeric predictors; y: 0/1 (class) or numeric (anova). no_missing: neither these rows nor
// the rows the tree will predict have a missing value; the tree is then grown without rpart's searches for surrogate
// and competitor splits (P.skip_search), which change neither its splits nor its predictions there.
Tree fit(const double* X, int n, int p, const double* y, const Params& P, bool no_missing = false);
// Whether any of the len values is missing (NA or NaN)
bool any_missing(const double* x, std::size_t len);
bool predict(const Tree& t, const double* Xnew, int m, int ld, int p, double* out);

}  // namespace rpt
#endif
