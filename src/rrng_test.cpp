// R's generator from C++ (rrng.h): exports used by the package and by the tests that check it against R.
#include "no_fma.h"
#include <Rcpp.h>
#include "rrng.h"

// [[Rcpp::export(.rrng_unif)]]
Rcpp::NumericVector rrng_unif(int seed, int k) { rrng::MT g(seed); Rcpp::NumericVector o(k); for (int i = 0; i < k; ++i) o[i] = g.unif_rand(); return o; }
// [[Rcpp::export(.rrng_sample_int)]]
Rcpp::IntegerVector rrng_sample_int(int seed, int n) { rrng::MT g(seed); return Rcpp::wrap(g.sample_int(n)); }
// [[Rcpp::export(.rrng_draw_folds)]]
Rcpp::IntegerVector rrng_draw_folds(int seed, int K, bool stratified, const Rcpp::NumericVector& y) {
  rrng::MT g(seed); return Rcpp::wrap(rrng::draw_folds(g, K, stratified, y.begin(), y.size()));
}

// B permutations of 1..n drawn one after another from one seed (set.seed(seed); replicate(B, sample.int(n)))
// [[Rcpp::export(.rrng_perms)]]
Rcpp::IntegerMatrix rrng_perms(int seed, int n, int B) {
  rrng::MT g(seed); Rcpp::IntegerMatrix out(n, B);
  for (int b = 0; b < B; ++b) { std::vector<int> p = g.sample_int(n); for (int i = 0; i < n; ++i) out(i, b) = p[i]; }
  return out;
}

// rnorm(k) after set.seed(seed) (normal.kind "Inversion"), without touching the session's generator.
// [[Rcpp::export(.rrng_norm)]]
Rcpp::NumericVector rrng_norm(int seed, int k) {
  rrng::MT g(seed); Rcpp::NumericVector out(k); for (int i = 0; i < k; ++i) out[i] = g.norm_rand(); return out;
}
