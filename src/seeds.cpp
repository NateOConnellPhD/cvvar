// Hashed task seeds.
//
// A task is identified by the dataset's seed, a stage code and up to three
// indices (for example layer, sweep and block). The seed is a SplitMix64 hash
// of those five integers mapped into 1 .. 2^31 - 2, the range of
// set.seed() seeds produced by safe_seed(). The hash depends on
// the task only, so a task's random numbers do not depend on which worker runs
// it or in what order tasks finish.

#include "no_fma.h"
#include <Rcpp.h>
#include <cstdint>

#include "seeds.h"

// [[Rcpp::export(.seed_hash)]]
Rcpp::IntegerVector seed_hash(Rcpp::NumericVector base, int code,
                              Rcpp::NumericVector i, Rcpp::NumericVector j,
                              Rcpp::NumericVector k) {
  const R_xlen_t n = std::max({base.size(), i.size(), j.size(), k.size()});
  Rcpp::IntegerVector out(n);
  for (R_xlen_t t = 0; t < n; ++t) out[t] = seeds::hash(base[t % base.size()], code, i[t % i.size()], j[t % j.size()], k[t % k.size()]);
  return out;
}

// task_seed() for vectors of indices (recycled).
// [[Rcpp::export(.task_seed_cpp)]]
Rcpp::IntegerVector task_seed_cpp(double base, std::string stage, Rcpp::NumericVector i, Rcpp::NumericVector j, Rcpp::NumericVector k) {
  const R_xlen_t n = std::max({i.size(), j.size(), k.size()});
  Rcpp::IntegerVector out(n);
  for (R_xlen_t t = 0; t < n; ++t) {
    int s = seeds::task(base, stage, i[t % i.size()], j[t % j.size()], k[t % k.size()]);
    if (s < 0) Rcpp::stop("Unknown seed stage: " + stage);
    out[t] = s;
  }
  return out;
}

// .block_seeds(): the default fold seed of block j of sweep ss[t] at a stage (half, layer, syn_half, syn_layer).
// [[Rcpp::export(.block_seeds_cpp)]]
Rcpp::IntegerMatrix block_seeds_cpp(double base, std::string stage, int k, const Rcpp::IntegerVector& ss, int nb) {
  if (stage != "half" && stage != "layer" && stage != "syn_half" && stage != "syn_layer") Rcpp::stop("Unknown block stage: " + stage);
  Rcpp::IntegerMatrix out(ss.size(), nb);
  for (int t = 0; t < ss.size(); ++t) for (int j = 1; j <= nb; ++j) {
    const double s = ss[t];
    out(t, j - 1) = stage == "half" ? seeds::task(base, "half", s, j) : stage == "layer" ? seeds::task(base, "layer_block", k, s, j)
                  : stage == "syn_half" ? seeds::task(base, "syn_half", s, j) : seeds::task(base, "syn_layer_block", s, k, j);
  }
  return out;
}
