// Task seeds in C++ (R/seeds.R): safe_seed(), the SplitMix64 hash for hashed stages, and task_seed().
#ifndef CVVAR_SEEDS_H
#define CVVAR_SEEDS_H
#include <cstdint>
#include <cmath>
#include <string>

namespace seeds {

inline uint64_t splitmix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}
inline int hash(double base, int code, double i, double j, double k) {
  const uint64_t M = 2147483646ULL;
  uint64_t h = splitmix64(static_cast<uint64_t>(static_cast<int64_t>(base)));
  h = splitmix64(h ^ static_cast<uint64_t>(code));
  h = splitmix64(h ^ static_cast<uint64_t>(static_cast<int64_t>(i)));
  h = splitmix64(h ^ static_cast<uint64_t>(static_cast<int64_t>(j)));
  h = splitmix64(h ^ static_cast<uint64_t>(static_cast<int64_t>(k)));
  return static_cast<int>(h % M) + 1;
}
// safe_seed(): as.integer(x %% (.Machine$integer.max - 1) + 1), with R's %% (myfmod)
inline int safe_seed(double x) {
  const double m = 2147483646.0;
  double q = x / m; long double tmp = (long double) x - std::floor(q) * (long double) m;
  double z = (double) (tmp - floorl(tmp / m) * m);
  return (int) (z + 1);
}
// stage codes of the hashed stages (R/seeds.R .SEED_CODES)
enum Hashed { SMOOTH_X = 1, SMOOTH_E = 2, LAYER_PERM = 3, LAYER_BLOCK = 4, SYN_LAYER_PERM = 5, SYN_LAYER_BLOCK = 6, MC_DRAWS = 7, FULL_FOLDS = 8, MODEL = 9, TRUTH = 10, PROCEDURE_RUN = 11 };
// task_seed(base, stage, i, j, k); returns NA_INTEGER-like -1 for an unknown stage
inline int task(double b, const std::string& stage, double i = 0, double j = 0, double k = 0) {
  if (stage == "split_perm") return safe_seed(b + 700001);
  if (stage == "half") return safe_seed(b + 710000 + 2 * i + j);
  if (stage == "xgen") return safe_seed(b + 200003 + 503);
  if (stage == "wm_ridge") return safe_seed(b + 950001);
  if (stage == "wm_obs_cv") return safe_seed(b + 960001);
  if (stage == "wm_cal_data") return safe_seed(b + 5000001 + i);
  if (stage == "wm_cal_folds") return safe_seed(b + 5500001 + i);
  if (stage == "syn_data") return safe_seed(b + 3000001 + i);
  if (stage == "syn_run") return safe_seed(b + 3000001 + 1e8 + i);
  if (stage == "full_run") return safe_seed(b + 800000 + i);
  if (stage == "syn_split") return safe_seed(b + 3200001 + i);
  if (stage == "syn_half") return safe_seed(b + 3400000 + 2 * i + j);
  int code = stage == "smooth_x" ? 1 : stage == "smooth_e" ? 2 : stage == "layer_perm" ? 3 : stage == "layer_block" ? 4 : stage == "syn_layer_perm" ? 5 :
             stage == "syn_layer_block" ? 6 : stage == "mc_draws" ? 7 : stage == "full_folds" ? 8 : stage == "model" ? 9 : stage == "truth" ? 10 : stage == "procedure_run" ? 11 : stage == "mix_sign" ? 12 : -1;
  if (code < 0) return -1;
  return hash(b, code, i, j, k);
}

}  // namespace seeds
#endif
