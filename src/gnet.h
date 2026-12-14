// cv.glmnet() and glmnet() for dense x and the gaussian, binomial and poisson families, in C++ (src/glmnet_cv.cpp):
// glmnet's own solver (glmnetpp, from glmnet 4.1-8, in src/glmnetpp) with the R code of glmnet(), elnet(), lognet(),
// fishnet(), getcoef(), fix.lam(), lambda.interp(), predict.glmnet(), cv.glmnet(), cv.glmnet.raw(), buildPredmat(),
// cv.elnet(), cv.lognet(), cv.fishnet(), cvcompute(), cvstats() and getOptcv.glmnet() done step for step.
// This header has no Eigen, so the block engine can use it.
#ifndef CVVAR_GNET_H
#define CVVAR_GNET_H
#include <vector>

namespace gnet {

struct Params {
  int family = 0;                 // 0 gaussian, 1 binomial, 2 poisson
  double alpha = 1.0;
  int nlambda = 100;
  double lmr = -1.0;              // lambda.min.ratio; < 0: glmnet's default, ifelse(nobs < nvars, 1e-2, 1e-4)
  std::vector<double> lambda;     // user lambda (empty: none)
  bool standardize = true, intercept = true;
  double thresh = 1e-7;
  int dfmax = -1, pmax = -1;      // < 0: glmnet's defaults
  std::vector<double> pf;         // penalty.factor (empty: all 1)
  std::vector<int> exclude;       // 1-based
  int maxit = 100000;
  int type_gaussian = 0;          // 0 default (covariance when nvars < 500), 1 covariance, 2 naive
  int kopt = 0;                   // type.logistic: 0 Newton, 1 modified.Newton
  int type_measure = 0;           // 0 default, 1 mse, 2 deviance, 3 class, 5 mae (4, auc, is not done here)
  int nfolds = 10;
  bool grouped = true;
  int s_kind = 0;                 // predict at 0 lambda.1se, 1 lambda.min, 2 s_value
  double s_value = 0.0;
  int stop_after = -1;            // cv(): stop the paths this many penalties past the CV minimum (< 0: never)
};

// One glmnet() fit: intercepts, coefficients (p x lmu, column-major) and lambdas (fix.lam applied without user lambda).
struct Path { bool ok = false; int p = 0, lmu = 0; std::vector<double> a0, beta, lambda; int n_warn = 0; };

// X: n x p column-major.
Path fit(const double* X, int n, int p, const double* y, const Params& P);

// The coefficients at s (lambda.interp) and the predictions on the response scale for m rows of Xnew (column-major,
// leading dimension ld); out has m values. Returns false when a prediction is not finite.
bool predict(const Path& f, double s, int family, const double* Xnew, int m, int ld, double* out);

// One cv.glmnet() fit with the inner folds foldid (1..nfolds): the full path and the penalty predictions use.
struct CV { bool ok = false; Path full; double s = 0.0, lambda_min = 0.0, lambda_1se = 0.0; int n_warn = 0, n_curve = 0; };
CV cv(const double* X, int n, int p, const double* y, const Params& P, const std::vector<int>& foldid);

// The inner folds cv.glmnet() draws after set.seed(seed): sample(rep(seq(nfolds), length = N)).
std::vector<int> draw_foldid(int seed, int N, int nfolds);

}  // namespace gnet
#endif
