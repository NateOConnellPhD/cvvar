// rpart() refits in C++ (src/rpart_cpp.cpp): rpart's own C code with rpart()'s R code around it.
#ifndef CVVAR_RPART_CPP_H
#define CVVAR_RPART_CPP_H
#include <vector>

namespace rpt {

struct Params {
  int method = 3;                 // 1 anova, 3 class
  double minsplit = 20, minbucket = 7, cp = 0.01, maxcompete = 4, maxsurrogate = 5, usesurrogate = 2, surrogatestyle = 0, maxdepth = 30;
  int split = 1;                  // class: 1 gini, 2 information
};

// The fitted tree in the form pred.rpart() passes to the C prediction code, and each node's prediction on the
// response scale (class: the probability of the second class; anova: the node mean).
struct Tree { bool ok = false; int nnode = 0, nsplit = 0, usesur = 2; std::vector<int> nnum, nodes, vnum; std::vector<double> split, leafval; };

// X: n x p column-major numeric predictors; y: 0/1 (class) or numeric (anova).
Tree fit(const double* X, int n, int p, const double* y, const Params& P);
bool predict(const Tree& t, const double* Xnew, int m, int ld, int p, double* out);

}  // namespace rpt
#endif
