// R's random number generator, reproduced: set.seed() with kind Mersenne-Twister (R's RNG_Init and FixupSeeds),
// unif_rand() (R's MT_genrand with fixup), R_unif_index() with sample.kind "Rejection" (rbits), and sample() /
// sample.int() without replacement (do_sample), and norm_rand() with normal.kind "Inversion" (snorm.c). R's code,
// copyright the R Core Team, GPL-2 or later. A generator object of its own, so a task can draw folds from a seed
// without touching the session's generator and without a call into R. Checked against R in tests/testthat.
#ifndef CVVAR_RRNG_H
#define CVVAR_RRNG_H

#include <cstdint>
#include <cmath>
#include <vector>

extern "C" double Rf_qnorm5(double, double, double, int, int);

namespace rrng {

class MT {
  static const int N = 624, M = 397;
  uint32_t mt[N]; int mti;
 public:
  explicit MT(int seed) { set_seed(seed); }
  void set_seed(int seed_in) {
    uint32_t seed = (uint32_t) seed_in;
    for (int j = 0; j < 50; ++j) seed = 69069u * seed + 1u;               // initial scrambling
    seed = 69069u * seed + 1u;                                            // i_seed[0] (dummy[0], overwritten: mti = 624)
    for (int j = 0; j < N; ++j) { seed = 69069u * seed + 1u; mt[j] = seed; }
    mti = N;                                                              // FixupSeeds(initial = 1)
  }
  double genrand() {
    static const uint32_t mag01[2] = {0x0u, 0x9908b0dfu};
    uint32_t y;
    if (mti >= N) {
      int kk;
      for (kk = 0; kk < N - M; ++kk) { y = (mt[kk] & 0x80000000u) | (mt[kk + 1] & 0x7fffffffu); mt[kk] = mt[kk + M] ^ (y >> 1) ^ mag01[y & 0x1u]; }
      for (; kk < N - 1; ++kk) { y = (mt[kk] & 0x80000000u) | (mt[kk + 1] & 0x7fffffffu); mt[kk] = mt[kk + (M - N)] ^ (y >> 1) ^ mag01[y & 0x1u]; }
      y = (mt[N - 1] & 0x80000000u) | (mt[0] & 0x7fffffffu); mt[N - 1] = mt[M - 1] ^ (y >> 1) ^ mag01[y & 0x1u];
      mti = 0;
    }
    y = mt[mti++];
    y ^= (y >> 11); y ^= (y << 7) & 0x9d2c5680u; y ^= (y << 15) & 0xefc60000u; y ^= (y >> 18);
    return (double) y * 2.3283064365386963e-10;
  }
  double unif_rand() {
    const double i2_32m1 = 2.328306437080797e-10;
    double v = genrand();
    if (v <= 0.0) return 0.5 * i2_32m1;
    if (1.0 - v <= 0.0) return 1.0 - 0.5 * i2_32m1;
    return v;
  }
  double rbits(int bits) {
    int_least64_t v = 0;
    for (int n = 0; n <= bits; n += 16) { int v1 = (int) std::floor(unif_rand() * 65536); v = 65536 * v + v1; }
    const int_least64_t one64 = 1L;
    return (double) (v & ((one64 << bits) - 1));
  }
  double unif_index(double dn) {
    if (dn <= 0) return 0.0;
    int bits = (int) std::ceil(std::log2(dn));
    double dv; do { dv = rbits(bits); } while (dn <= dv);
    return dv;
  }
  // norm_rand() with normal.kind "Inversion"
  double norm_rand() {
    const double BIG = 134217728;   /* 2^27 */
    double u = unif_rand(); u = (int) (BIG * u) + unif_rand();
    return Rf_qnorm5(u / BIG, 0.0, 1.0, 1, 0);
  }
  // sample.int(n): a permutation of 1..n (do_sample without replacement; size 1 draws one index)
  std::vector<int> sample_int(int n) {
    std::vector<int> out(n);
    if (n < 2) { for (int i = 0; i < n; ++i) out[i] = (int) (unif_index((double) n) + 1); return out; }
    std::vector<int> x(n); for (int i = 0; i < n; ++i) x[i] = i;
    int m = n;
    for (int i = 0; i < n; ++i) { int j = (int) unif_index((double) m); out[i] = x[j] + 1; x[j] = x[--m]; }
    return out;
  }
  // sample(v) for a vector v of length >= 2: v[sample.int(length(v))]
  std::vector<int> sample_vec(const std::vector<int>& v) {
    std::vector<int> p = sample_int((int) v.size()), out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = v[p[i] - 1];
    return out;
  }
};

// .draw_folds(): fold labels 1..K for N observations with outcomes y (non-stratified: sample(rep(1:K, length.out = N));
// stratified: per class in order of first appearance, sample(rep(sample(1:K), length.out = n_class)), where a class
// of one observation draws sample() of the single number, keeping its first value, as R does with recycling).
inline std::vector<int> draw_folds(MT& g, int K, bool stratified, const double* y, int N) {
  std::vector<int> f(N, 0);
  if (!stratified) {
    std::vector<int> v(N); for (int i = 0; i < N; ++i) v[i] = (i % K) + 1;
    if (N >= 2) return g.sample_vec(v);
    std::vector<int> s = g.sample_int(v[0]); f[0] = s[0]; return f;   // sample() of one number
  }
  std::vector<double> classes;
  for (int i = 0; i < N; ++i) { bool seen = false; for (double c : classes) if (c == y[i]) { seen = true; break; } if (!seen) classes.push_back(y[i]); }
  for (double cl : classes) {
    std::vector<int> ii; for (int i = 0; i < N; ++i) if (y[i] == cl) ii.push_back(i);
    std::vector<int> pk = g.sample_int(K);                                // sample(seq_len(K))
    std::vector<int> v(ii.size()); for (std::size_t t = 0; t < ii.size(); ++t) v[t] = pk[t % K];
    if (ii.size() >= 2) { std::vector<int> s = g.sample_vec(v); for (std::size_t t = 0; t < ii.size(); ++t) f[ii[t]] = s[t]; }
    else { std::vector<int> s = g.sample_int(v[0]); f[ii[0]] = s[0]; }
  }
  return f;
}

}  // namespace rrng

#endif
