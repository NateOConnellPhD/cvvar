// k-nearest-neighbor regression (mean of the k nearest training outcomes, Euclidean distance on the columns as
// given), in C++. Ties in distance are broken by the lower training row.

#include "no_fma.h"
#include <RcppArmadillo.h>
// [[Rcpp::depends(RcppArmadillo)]]

#include "knn_core.h"
using namespace knncore;


// [[Rcpp::export(.knn_predict_cpp)]]
arma::vec knn_predict_cpp(const arma::mat& Xtr, const arma::vec& ytr, const arma::mat& Xte, int k) {
  arma::mat All = arma::join_cols(Xtr, Xte); arma::mat At = All.t();
  arma::vec yy(All.n_rows, arma::fill::zeros); yy.head(ytr.n_elem) = ytr;
  arma::uvec tr = arma::regspace<arma::uvec>(0, Xtr.n_rows - 1), te = arma::regspace<arma::uvec>(Xtr.n_rows, All.n_rows - 1);
  arma::vec pred(All.n_rows, arma::fill::zeros); knn_block(At, yy, tr, te, k, pred);
  return pred.elem(te);
}

// A whole K-fold run: held-out predictions for every row.
// [[Rcpp::export(.knn_cv_cpp)]]
arma::vec knn_cv_cpp(const arma::mat& X, const arma::vec& y, const arma::ivec& folds, int K, int k) {
  arma::mat Xt = X.t(); arma::vec pred(y.n_elem); pred.fill(NA_REAL);
  for (int f = 1; f <= K; ++f) {
    arma::uvec te = arma::find(folds == f); if (te.n_elem == 0) continue;
    arma::uvec tr = arma::find(folds != f); if (tr.n_elem == 0) continue;
    knn_block(Xt, y, tr, te, k, pred);
  }
  return pred;
}
