// The codec's decoding of a numeric draw back to the predictors' values (R/codec.R .decode_numeric()), for
// predictors that are all numeric or two-valued: column j of the result is column idx[j] of M, or, for a
// two-valued predictor, v1[j] where that column exceeds 0.5 and v0[j] elsewhere (NA where it is NA).

#include "no_fma.h"
#include <Rcpp.h>

// [[Rcpp::export(.decode_numeric_cpp)]]
Rcpp::NumericMatrix decode_numeric_cpp(const Rcpp::NumericMatrix& M, const Rcpp::IntegerVector& idx, const Rcpp::LogicalVector& bin,
                                       const Rcpp::NumericVector& v0, const Rcpp::NumericVector& v1, const Rcpp::CharacterVector& names) {
  const int n = M.nrow(), p = idx.size(); Rcpp::NumericMatrix out(n, p);
  for (int j = 0; j < p; ++j) {
    const double* m = &M(0, idx[j] - 1); double* o = &out(0, j);
    if (bin[j]) for (int i = 0; i < n; ++i) o[i] = ISNAN(m[i]) ? NA_REAL : (m[i] > 0.5 ? v1[j] : v0[j]);
    else for (int i = 0; i < n; ++i) o[i] = m[i];
  }
  out.attr("dimnames") = Rcpp::List::create(R_NilValue, names);
  return out;
}
