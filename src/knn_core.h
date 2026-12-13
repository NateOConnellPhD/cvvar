// k-nearest-neighbor regression, shared by src/knn.cpp and the block engine.
#ifndef CVVAR_KNN_CORE_H
#define CVVAR_KNN_CORE_H
#include <RcppArmadillo.h>
#include <vector>
#include <algorithm>
namespace knncore {

// predictions for the rows te of X from the rows tr, written into pred
inline void knn_block(const arma::mat& Xt, const arma::vec& y, const arma::uvec& tr, const arma::uvec& te, int k, arma::vec& pred) {
  const arma::uword p = Xt.n_rows, ntr = tr.n_elem; const int kk = std::min<int>(k, int(ntr));
  std::vector<std::pair<double, arma::uword>> d(ntr);
  const double* xp = Xt.memptr();
  for (arma::uword t : te) {
    const double* xt = xp + t * p;
    for (arma::uword j = 0; j < ntr; ++j) {
      const double* xj = xp + tr[j] * p; double s = 0.0;
      for (arma::uword a = 0; a < p; ++a) { double u = xt[a] - xj[a]; s += u * u; }
      d[j] = std::make_pair(s, j);
    }
    // the k nearest, ordered by distance (ties by the lower training row), summed nearest first in long double
    // as rowMeans() does over FNN's distance-ordered neighbors, so the mean is the same to the last bit
    std::partial_sort(d.begin(), d.begin() + kk, d.end());
    long double sum = 0.0L;
    for (int m = 0; m < kk; ++m) sum += (long double) y[tr[d[m].second]];
    pred[t] = (double) (sum / (long double) kk);
  }
}

}  // namespace knncore
#endif
