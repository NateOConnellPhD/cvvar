// cv.glmnet() in C++: glmnet's solver (glmnetpp, from glmnet 4.1-8 by Friedman, Hastie, Tibshirani, Narasimhan, Tay,
// Simon and Yang, GPL-2; headers in src/glmnetpp/include, unchanged) called directly, with glmnet's R code around it
// done step for step (see gnet.h). Sums follow R's sum() (long double), interpolation R's approx().
// cv() fits the paths of a CV fit one penalty at a time, with the code of glmnetpp's drivers (ElnetDriver::fit,
// FitPathBinomial, FitPathGaussian) and of its path loop (ElnetPathCRTPBase::fit) opened up so the four paths advance
// together, and stops them P.stop_after penalties past the CV minimum (cv_full() is the call that runs them to their ends).

#include "no_fma.h"
#include <RcppEigen.h>
// [[Rcpp::depends(RcppEigen)]]
#include <glmnetpp>
#include <cmath>
#include <algorithm>
#include <cfloat>
#include "gnet.h"
#include "rrng.h"
#include <memory>

// glmnet's internal parameters at their factory values (glmnet.control())
struct InternalParams {
  static double sml, eps, big, rsqmax, pmin, exmx, bnorm_thr, epsnr;
  static int mnlam, itrace, bnorm_mxit, mxitnr;
};
double InternalParams::sml = 1e-5;
double InternalParams::eps = 1e-6;
double InternalParams::big = 9.9e35;
int InternalParams::mnlam = 5;
double InternalParams::rsqmax = 0.999;
double InternalParams::pmin = 1e-9;
double InternalParams::exmx = 250.0;
int InternalParams::itrace = 0;
double InternalParams::bnorm_thr = 1e-10;
int InternalParams::bnorm_mxit = 100;
double InternalParams::epsnr = 1e-6;
int InternalParams::mxitnr = 25;

namespace gnet {

namespace {

// R's sum() of doubles
template <class It> double rsum(It b, It e) { long double s = 0.0L; for (It i = b; i != e; ++i) s += *i; return (double) s; }

template <class F> void run_driver(F f, int& jerr) {
  try { f(); } catch (const std::bad_alloc&) { jerr = glmnetpp::util::bad_alloc_error().err_code(); } catch (const std::exception&) { jerr = 10001; }
}

// R's approx(x, y, v) for increasing x without ties, v inside the range (approx1)
double approx1(double v, const std::vector<double>& x, const std::vector<double>& y) {
  int n = x.size(), i = 0, j = n - 1;
  if (v < x[i] || v > x[j]) return NA_REAL;
  while (i < j - 1) { int ij = (i + j) / 2; if (v < x[ij]) j = ij; else i = ij; }
  if (v == x[j]) return y[j];
  if (v == x[i]) return y[i];
  return y[i] + (y[j] - y[i]) * ((v - x[i]) / (x[j] - x[i]));
}

// coefficients (intercept first) at s: lambda.interp() and nbeta[, left] * frac + nbeta[, right] * (1 - frac)
std::vector<double> coef_at(const Path& f, double s) {
  const int k = f.lmu, p = f.p; int left, right; double frac;
  if (k == 1) { left = right = 0; frac = 1.0; }
  else {
    const std::vector<double>& lam = f.lambda; double den = lam[0] - lam[k - 1];
    double sf = (lam[0] - s) / den;
    std::vector<double> ln(k), idx(k); for (int i = 0; i < k; ++i) { ln[i] = (lam[0] - lam[i]) / den; idx[i] = i + 1; }
    double lo = *std::min_element(ln.begin(), ln.end()), hi = *std::max_element(ln.begin(), ln.end());
    if (sf < lo) sf = lo; if (sf > hi) sf = hi;
    double coord = approx1(sf, ln, idx);
    left = (int) std::floor(coord) - 1; right = (int) std::ceil(coord) - 1;
    frac = (sf - ln[right]) / (ln[left] - ln[right]);
    if (left == right) frac = 1.0;
    if (std::abs(ln[left] - ln[right]) < DBL_EPSILON) frac = 1.0;
  }
  std::vector<double> c(p + 1);
  auto at = [&](int row, int col) { return row == 0 ? f.a0[col] : f.beta[(row - 1) + (std::size_t) p * col]; };
  for (int r = 0; r <= p; ++r) c[r] = at(r, left) * frac + at(r, right) * (1.0 - frac);
  return c;
}

// cbind2(1, newx) %*% nbeta for one coefficient column, at the given rows: each row's sum adds the stored entries in
// row order (0 + intercept, then x_j * beta_j for each nonzero beta_j by increasing j). The stored entries are listed
// once per column and the sums are built column by column, which reads the column-major data in order.
void link_rows(const std::vector<double>& c, const double* Xnew, const int* rows, int m, int ld, int p, double* out) {
  std::vector<int> stored; stored.reserve(p);
  for (int j = 0; j < p; ++j) if (c[j + 1] != 0.0) stored.push_back(j);
  for (int r = 0; r < m; ++r) { double e = 0.0; if (c[0] != 0.0) e += c[0]; out[r] = e; }
  for (int j : stored) {
    const double* col = Xnew + (std::size_t) ld * j; const double cj = c[j + 1];
    for (int r = 0; r < m; ++r) out[r] += col[rows[r]] * cj;
  }
}
inline double response(double eta, int family) { return family == 1 ? 1.0 / (1.0 + std::exp(-eta)) : (family == 2 ? std::exp(eta) : eta); }

}  // namespace

// glmnet()'s checks and the inputs it hands the solver, before the family's own code (elnet(), lognet(), fishnet())
struct Args {
  bool ok = false; int n_warn = 0;
  double alpha = 1.0, flmin = 0.0; int nlam = 0, isd = 1, intr = 1, ne = 0, nx = 0, maxit = 0;
  Eigen::VectorXi jd; Eigen::VectorXd vp, ulam; Eigen::MatrixXd cl, x;
};
Args prep(const double* X, int n, int p, const Params& P) {
  Args a;
  if (p <= 1) return a;                                                    // "x should be a matrix with 2 or more columns"
  for (std::size_t t = 0; t < (std::size_t) n * p; ++t) if (std::isnan(X[t])) return a;
  std::vector<double> pf = P.pf.empty() ? std::vector<double>(p, 1.0) : P.pf;
  if ((int) pf.size() != p) return a;
  double alpha = P.alpha;
  if (alpha > 1) { a.n_warn++; alpha = 1; }
  if (alpha < 0) { a.n_warn++; alpha = 0; }
  int nlam = P.nlambda;
  const int dfmax = P.dfmax >= 0 ? P.dfmax : p + 1, pmx = P.pmax >= 0 ? P.pmax : std::min(dfmax * 2 + 20, p);
  std::vector<int> ex = P.exclude; for (int j = 0; j < p; ++j) if (std::isinf(pf[j]) && pf[j] > 0) ex.push_back(j + 1);
  std::sort(ex.begin(), ex.end()); ex.erase(std::unique(ex.begin(), ex.end()), ex.end());
  Eigen::VectorXi jd;
  if (!ex.empty()) {
    for (int e : ex) if (e < 1 || e > p) return a;                         // "Some excluded variables out of range"
    for (int e : ex) pf[e - 1] = 1.0;
    jd.resize(ex.size() + 1); jd[0] = ex.size(); for (std::size_t t = 0; t < ex.size(); ++t) jd[t + 1] = ex[t];
  } else { jd.resize(1); jd[0] = 0; }
  Eigen::VectorXd vp = Eigen::Map<const Eigen::VectorXd>(pf.data(), p);
  Eigen::MatrixXd cl(2, p); cl.row(0).setConstant(-InternalParams::big); cl.row(1).setConstant(InternalParams::big);
  double flmin; Eigen::VectorXd ulam;
  if (P.lambda.empty()) {
    double lmr = P.lmr >= 0 ? P.lmr : (n < p ? 1e-2 : 1e-4);
    if (lmr >= 1) return a;
    flmin = lmr; ulam = Eigen::VectorXd::Zero(1);
  } else {
    for (double l : P.lambda) if (l < 0) return a;
    flmin = 1.0; std::vector<double> u = P.lambda; std::sort(u.begin(), u.end(), std::greater<double>());
    ulam = Eigen::Map<Eigen::VectorXd>(u.data(), u.size()); nlam = u.size();
  }
  a.alpha = alpha; a.flmin = flmin; a.nlam = nlam; a.isd = P.standardize ? 1 : 0; a.intr = P.intercept ? 1 : 0; a.ne = dfmax; a.nx = pmx;
  a.maxit = P.maxit; a.jd = jd; a.vp = vp; a.ulam = ulam; a.cl = cl; a.x = Eigen::Map<const Eigen::MatrixXd>(X, n, p);
  a.ok = true;
  return a;
}

Path fit(const double* X, int n, int p, const double* y, const Params& P) {
  Path out; out.p = p;
  Args A = prep(X, n, p, P); out.n_warn += A.n_warn;
  if (!A.ok) return out;
  double alpha = A.alpha, flmin = A.flmin; int nlam = A.nlam;
  Eigen::VectorXi& jd = A.jd; Eigen::VectorXd& vp = A.vp; Eigen::VectorXd& ulam = A.ulam; Eigen::MatrixXd& cl = A.cl;
  const int isd = A.isd, intr = A.intr, ne = A.ne, nx = A.nx, maxit = A.maxit;
  Eigen::MatrixXd x = A.x;
  int lmu = 0, nlp = 0, jerr = 0; Eigen::VectorXi ia = Eigen::VectorXi::Zero(nx), nin = Eigen::VectorXi::Zero(nlam);
  Eigen::VectorXd alm = Eigen::VectorXd::Zero(nlam); std::vector<double> ca_flat; std::vector<double> a0v;
  auto pb = [](int) {};
  if (P.family == 0) {                                                     // elnet()
    Eigen::VectorXd yy = Eigen::Map<const Eigen::VectorXd>(y, n), w = Eigen::VectorXd::Ones(n);
    double ybar = 0.0; if (intr) { long double s = 0; for (int i = 0; i < n; ++i) s += yy[i] * 1.0; ybar = (double) s / (double) n; }
    long double nd = 0; for (int i = 0; i < n; ++i) { double d = yy[i] - ybar; nd += 1.0 * (d * d); }
    if ((double) nd == 0.0) return out;                                    // "y is constant"
    int ka = P.type_gaussian == 0 ? (p < 500 ? 1 : 2) : P.type_gaussian;
    Eigen::VectorXd a0 = Eigen::VectorXd::Zero(nlam), rsq = Eigen::VectorXd::Zero(nlam); Eigen::MatrixXd ca = Eigen::MatrixXd::Zero(nx, nlam);
    glmnetpp::ElnetDriver<glmnetpp::util::glm_type::gaussian> driver;
    run_driver([&]() { driver.fit(ka == 2, alpha, x, yy, w, jd, vp, cl, ne, nx, nlam, flmin, ulam, P.thresh, isd == 1, intr == 1, maxit,
                                  lmu, a0, ca, ia, nin, rsq, alm, nlp, jerr, pb, ::InternalParams()); }, jerr);
    a0v.assign(a0.data(), a0.data() + nlam); ca_flat.assign(ca.data(), ca.data() + (std::size_t) nx * nlam);
  } else if (P.family == 1) {                                              // lognet()
    int n1 = 0; for (int i = 0; i < n; ++i) n1 += y[i] == 1.0;
    int minclass = std::min(n1, n - n1);
    if (minclass <= 1) return out;                                         // "one ... class has 1 or 0 observations"
    if (minclass < 8) out.n_warn++;
    Eigen::MatrixXd yy(n, 2); for (int i = 0; i < n; ++i) { yy(i, 0) = y[i] == 1.0 ? 1.0 : 0.0; yy(i, 1) = 1.0 - yy(i, 0); }
    Eigen::MatrixXd g = Eigen::MatrixXd::Zero(n, 1), a0 = Eigen::MatrixXd::Zero(1, nlam);
    Eigen::VectorXd ca = Eigen::VectorXd::Zero((std::size_t) nx * nlam), dev = Eigen::VectorXd::Zero(nlam); double nulldev = 0;
    glmnetpp::ElnetDriver<glmnetpp::util::glm_type::binomial> driver;
    run_driver([&]() { driver.fit(alpha, x, yy, g, jd, vp, cl, ne, nx, nlam, flmin, ulam, P.thresh, isd, intr, maxit, P.kopt,
                                  lmu, a0, ca, ia, nin, nulldev, dev, alm, nlp, jerr, pb, ::InternalParams()); }, jerr);
    a0v.assign(a0.data(), a0.data() + nlam); ca_flat.assign(ca.data(), ca.data() + (std::size_t) nx * nlam);
  } else {                                                                 // fishnet()
    for (int i = 0; i < n; ++i) if (y[i] < 0) return out;
    Eigen::VectorXd yy = Eigen::Map<const Eigen::VectorXd>(y, n), g = Eigen::VectorXd::Zero(n), w = Eigen::VectorXd::Ones(n);
    Eigen::VectorXd a0 = Eigen::VectorXd::Zero(nlam), dev = Eigen::VectorXd::Zero(nlam); Eigen::MatrixXd ca = Eigen::MatrixXd::Zero(nx, nlam); double nulldev = 0;
    glmnetpp::ElnetDriver<glmnetpp::util::glm_type::poisson> driver;
    run_driver([&]() { driver.fit(alpha, x, yy, g, w, jd, vp, cl, ne, nx, nlam, flmin, ulam, P.thresh, isd, intr, maxit,
                                  lmu, a0, ca, ia, nin, nulldev, dev, alm, nlp, jerr, pb, ::InternalParams()); }, jerr);
    a0v.assign(a0.data(), a0.data() + nlam); ca_flat.assign(ca.data(), ca.data() + (std::size_t) nx * nlam);
  }
  if (jerr > 0) return out;                                                // fatal
  if (jerr < 0) out.n_warn++;                                              // non-fatal: the path stops early
  if (lmu < 1) return out;                                                 // getcoef(): an empty model, which predict() cannot use
  int ninmax = 0; for (int l = 0; l < lmu; ++l) ninmax = std::max(ninmax, nin[l]);
  out.lmu = lmu; out.beta.assign((std::size_t) p * lmu, 0.0);
  for (int l = 0; l < lmu; ++l) for (int k = 0; k < ninmax; ++k) out.beta[(ia[k] - 1) + (std::size_t) p * l] = ca_flat[k + (std::size_t) nx * l];
  out.a0.assign(a0v.begin(), a0v.begin() + lmu);
  out.lambda.assign(alm.data(), alm.data() + lmu);
  if (P.lambda.empty() && lmu > 2) out.lambda[0] = std::exp(2 * std::log(out.lambda[1]) - std::log(out.lambda[2]));   // fix.lam()
  out.ok = true;
  return out;
}

bool predict(const Path& f, double s, int family, const double* Xnew, int m, int ld, double* out) {
  std::vector<double> c = coef_at(f, s); bool fin = true;
  std::vector<int> rows(m); for (int i = 0; i < m; ++i) rows[i] = i;
  link_rows(c, Xnew, rows.data(), m, ld, f.p, out);
  for (int i = 0; i < m; ++i) { out[i] = response(out[i], family); if (!std::isfinite(out[i])) fin = false; }
  return fin;
}

std::vector<int> draw_foldid(int seed, int N, int nfolds) {
  rrng::MT g(seed); std::vector<int> perm = g.sample_int(N); std::vector<int> f(N);
  for (int i = 0; i < N; ++i) f[i] = ((perm[i] - 1) % nfolds) + 1;
  return f;
}

CV cv_full(const double* X, int n, int p, const double* y, const Params& P, const std::vector<int>& foldid) {
  CV out;
  if (!P.lambda.empty() && P.lambda.size() < 2) return out;
  int nfolds = 0; for (int v : foldid) nfolds = std::max(nfolds, v);
  if (nfolds < 3) return out;
  out.full = fit(X, n, p, y, P); out.n_warn += out.full.n_warn;
  if (!out.full.ok) return out;
  // cvtype(): the measures each family allows, else the default with a warning
  int tm = P.type_measure;
  const int def = P.family == 0 ? 1 : 2;
  bool allowed = tm == 0 || (P.family == 0 ? (tm == 1 || tm == 2 || tm == 5) : P.family == 1 ? (tm == 1 || tm == 2 || tm == 3 || tm == 5) : (tm == 1 || tm == 2 || tm == 5));
  if (tm == 0) tm = def; else if (!allowed) { tm = def; out.n_warn++; }
  const std::vector<double>& lambda = out.full.lambda; const int L = lambda.size();
  // fold fits and the held-out link predictions at the full fit's penalties (buildPredmat(), alignment = "lambda")
  std::vector<double> predmat((std::size_t) n * L, NA_REAL);
  for (int k = 1; k <= nfolds; ++k) {
    std::vector<int> tr, te; for (int i = 0; i < n; ++i) (foldid[i] == k ? te : tr).push_back(i);
    std::vector<double> Xt((std::size_t) tr.size() * p), yt(tr.size());
    for (int j = 0; j < p; ++j) for (std::size_t r = 0; r < tr.size(); ++r) Xt[r + tr.size() * j] = X[tr[r] + (std::size_t) n * j];
    for (std::size_t r = 0; r < tr.size(); ++r) yt[r] = y[tr[r]];
    Path fk = fit(Xt.data(), tr.size(), p, yt.data(), P); out.n_warn += fk.n_warn;
    if (!fk.ok) return out;
    std::vector<double> eta(te.size());
    for (int l = 0; l < L; ++l) {
      std::vector<double> c = coef_at(fk, lambda[l]);
      link_rows(c, X, te.data(), te.size(), n, p, eta.data());
      for (std::size_t r = 0; r < te.size(); ++r) predmat[te[r] + (std::size_t) n * l] = eta[r];
    }
  }
  // cv.elnet(), cv.lognet(), cv.fishnet(): per-observation measures
  std::vector<double> cvraw((std::size_t) n * L);
  for (int l = 0; l < L; ++l) for (int i = 0; i < n; ++i) {
    double e = predmat[i + (std::size_t) n * l], v;
    if (P.family == 0) { double d = y[i] - e; v = tm == 5 ? std::abs(d) : d * d; }
    else if (P.family == 1) {
      double pr = 1.0 / (1.0 + std::exp(-e)), y2 = y[i] == 1.0 ? 1.0 : 0.0, y1 = 1.0 - y2;
      if (tm == 1) { double a = y1 - (1 - pr), b = y2 - pr; v = a * a + b * b; }
      else if (tm == 5) v = std::abs(y1 - (1 - pr)) + std::abs(y2 - pr);
      else if (tm == 3) v = y1 * (pr > 0.5) + y2 * (pr <= 0.5);
      else { double pc = std::min(std::max(pr, 1e-5), 1 - 1e-5); double lp = y1 * std::log(1 - pc) + y2 * std::log(pc); v = 2 * (0.0 - lp); }
    } else {
      if (tm == 1) { double d = y[i] - std::exp(e); v = d * d; }
      else if (tm == 5) v = std::abs(y[i] - std::exp(e));
      else { double deveta = y[i] * e - std::exp(e), devy = y[i] == 0 ? 0.0 : y[i] * std::log(y[i]) - y[i]; v = 2 * (devy - deveta); }
    }
    cvraw[i + (std::size_t) n * l] = v;
  }
  bool grouped = P.grouped;
  if (((double) n / (double) nfolds < 3) && grouped) { out.n_warn++; grouped = false; }
  // cvstats() (with cvcompute() when grouped)
  std::vector<double> cvm(L), cvsd(L);
  if (grouped) {
    std::vector<double> wis(nfolds + 1, 0.0); for (int i = 0; i < n; ++i) wis[foldid[i]] += 1.0;
    for (int l = 0; l < L; ++l) {
      std::vector<double> fm(nfolds + 1);
      for (int k = 1; k <= nfolds; ++k) {               // weighted.mean over the fold, na.rm, with Inf set to NA
        long double sx = 0, sw = 0;
        for (int i = 0; i < n; ++i) if (foldid[i] == k) { double v = cvraw[i + (std::size_t) n * l]; if (std::isinf(v) || ISNAN(v)) continue; sx += v * 1.0; sw += 1.0; }
        fm[k] = (double) sx / (double) sw;
      }
      long double sx = 0, sw = 0; for (int k = 1; k <= nfolds; ++k) { if (ISNAN(fm[k])) continue; if (wis[k] != 0) sx += fm[k] * wis[k]; sw += wis[k]; }
      cvm[l] = (double) sx / (double) sw;
      long double sq = 0, sw2 = 0; for (int k = 1; k <= nfolds; ++k) { double d = fm[k] - cvm[l]; double q = d * d; if (ISNAN(q)) continue; if (wis[k] != 0) sq += q * wis[k]; sw2 += wis[k]; }
      cvsd[l] = std::sqrt(((double) sq / (double) sw2) / ((double) nfolds - 1));
    }
  } else {
    for (int l = 0; l < L; ++l) {
      long double sx = 0, sw = 0; int Nl = 0;
      for (int i = 0; i < n; ++i) { double v = cvraw[i + (std::size_t) n * l]; if (ISNAN(v)) continue; sx += v * 1.0; sw += 1.0; }
      for (int i = 0; i < n; ++i) if (!ISNAN(predmat[i + (std::size_t) n * l])) ++Nl;
      cvm[l] = (double) sx / (double) sw;
      long double sq = 0, sw2 = 0; for (int i = 0; i < n; ++i) { double d = cvraw[i + (std::size_t) n * l] - cvm[l]; double q = d * d; if (ISNAN(q)) continue; sq += q * 1.0; sw2 += 1.0; }
      cvsd[l] = std::sqrt(((double) sq / (double) sw2) / ((double) Nl - 1));
    }
  }
  std::vector<double> lam2, cvm2, cvsd2; for (int l = 0; l < L; ++l) if (!ISNAN(cvsd[l])) { lam2.push_back(lambda[l]); cvm2.push_back(cvm[l]); cvsd2.push_back(cvsd[l]); }
  if (lam2.empty()) return out;
  // getOptcv.glmnet()
  double cvmin = R_PosInf; for (double v : cvm2) if (!ISNAN(v) && v < cvmin) cvmin = v;
  double lmin = R_NegInf; for (std::size_t t = 0; t < lam2.size(); ++t) if (cvm2[t] <= cvmin && lam2[t] > lmin) lmin = lam2[t];
  std::size_t idmin = 0; while (idmin < lam2.size() && lam2[idmin] != lmin) ++idmin;
  double semin = cvm2[idmin] + cvsd2[idmin];
  double l1se = R_NegInf; for (std::size_t t = 0; t < lam2.size(); ++t) if (cvm2[t] <= semin && lam2[t] > l1se) l1se = lam2[t];
  out.lambda_min = lmin; out.lambda_1se = l1se;
  out.s = P.s_kind == 0 ? l1se : (P.s_kind == 1 ? lmin : P.s_value);
  out.ok = true;
  return out;
}


// ---- cv.glmnet() with the paths fit one penalty at a time ---------------------------------------------------------
// The four fits of a refit (the training set's path and the inner folds' paths) advance together, one penalty at a
// time, and the CV curve is built as they go. Each path is glmnet's own driver and path code (ElnetDriver::fit,
// FitPathBinomial / FitPathGaussian and ElnetPathCRTPBase::fit of glmnetpp) with its loop over the penalties opened
// up, so every penalty a path reaches is fit exactly as glmnet fits it. When P.stop_after = W >= 0, the paths stop
// once W penalties have passed the CV minimum without a lower value.

namespace {

namespace gp = glmnetpp;
struct NoPb { void operator()(int) const {} };

struct Runner { virtual ~Runner() {} virtual bool step() = 0; virtual bool done() const = 0; virtual double alf() const = 0; };

// glmnetpp's ElnetPathCRTPBase::fit(), one penalty per step()
template <class PathT, class Pack>
struct RunnerT : Runner {
  using Cfg = decltype(std::declval<const PathT&>().initialize_path(std::declval<const Pack&>()));
  using Point = decltype(std::declval<const PathT&>().get_elnet_point(std::declval<const Pack&>(), std::declval<const Cfg&>()));
  PathT path; Pack pack; Cfg cfg; Point point; double lmda_curr = 0; int m = 0; bool fin = false; int& jerr;
  RunnerT(const Pack& p, int& je) : pack(p), cfg(path.initialize_path(pack)), point(path.get_elnet_point(pack, cfg)), jerr(je) {}
  bool done() const override { return fin; }
  double alf() const override { return cfg.alf; }
  bool step() override {
    if (fin) return false;
    if (m >= pack.path_size()) { finish(); return false; }
    auto&& pc = path.initialize_point(m, lmda_curr, pack, cfg, point);
    try { point.fit(pc); }
    catch (const gp::util::maxit_reached_error& e) { jerr = e.err_code(m); fin = true; return false; }
    catch (const gp::util::bnorm_maxit_reached_error& e) { jerr = e.err_code(m); fin = true; return false; }
    catch (const gp::util::elnet_error& e) { jerr = e.err_code(m); finish(); return false; }
    auto state = path.process_point_fit(pack, cfg, pc, point);
    ++m;
    if (state == gp::util::control_flow::break_) { finish(); return false; }
    return true;
  }
  void finish() { if (!fin) { path.process_path_fit(pack, point); fin = true; } }
};
template <class PathT, class Pack> std::unique_ptr<Runner> make_runner(const Pack& p, int& jerr) {
  try { return std::unique_ptr<Runner>(new RunnerT<PathT, Pack>(p, jerr)); }
  catch (const gp::util::elnet_error& e) { jerr = e.err_code(0); return nullptr; }
}

// The FitPack of glmnetpp's gaussian cov and naive paths (private there): the gaussian base pack plus g (cov) or y (naive)
template <class Sub, class GT, bool cov> struct GPack;
template <class Sub, class GT> struct GPack<Sub, GT, true> {
  using sub_pack_t = Sub; using value_t = typename Sub::value_t; using int_t = typename Sub::int_t;
  int_t& err_code() const { return sub_pack.err_code(); }
  int_t path_size() const { return sub_pack.path_size(); }
  sub_pack_t sub_pack; GT& g;
};
template <class Sub, class GT> struct GPack<Sub, GT, false> {
  using sub_pack_t = Sub; using value_t = typename Sub::value_t; using int_t = typename Sub::int_t;
  int_t& err_code() const { return sub_pack.err_code(); }
  int_t path_size() const { return sub_pack.path_size(); }
  sub_pack_t sub_pack; GT& y;
};

// access to the path classes' FitPack, built as their fit() builds it
template <class PathT, bool IsCov = true> struct PackOf : PathT {
  template <class V, class JU, class VP, class CL, class I, class XT, class YT, class GT, class WT, class UL, class A0, class AO, class IA, class KI,
            class DV, class AL, class SP, class IP>
  static auto binom(V beta, const JU& ju, const VP& vp, const CL& cl, I ne, I nx, const XT& x, const YT& y, GT& g, const WT& w, I nlam, V flmin,
                    const UL& ulam, V thr, bool isd, bool intr, I maxit, I kopt, I& lmu, A0& a0, AO& ao, IA& ia, KI& kin, V& dev0, DV& dev, AL& alm,
                    I& nlp, I& jerr, SP setpb_f, const IP& int_param) {
    using FP = typename PathT::template FitPack<V, JU, VP, CL, I, XT, YT, GT, WT, UL, A0, AO, IA, KI, DV, AL, SP, IP>;
    return FP{{beta, ju, vp, cl, ne, nx, x, nlam, flmin, ulam, thr, maxit, lmu, ao, ia, kin, alm, nlp, jerr, setpb_f, int_param}, y, g, w, isd, intr, kopt, a0, dev0, dev};
  }
  template <class V, class JU, class VP, class CL, class GT, class I, class XT, class UL, class XV, class AO, class IA, class KI, class RS, class AL,
            class SP, class IP>
  static auto gauss(V beta, const JU& ju, const VP& vp, const CL& cl, GT& g, I ne, I nx, const XT& x, I nlam, V flmin, const UL& ulam, V thr, I maxit,
                    const XV& xv, I& lmu, AO& ao, IA& ia, KI& kin, RS& rsqo, AL& almo, I& nlp, I& jerr, SP setpb_f, const IP& int_param) {
    using Sub = typename gp::ElnetPathGaussianBase::template FitPack<V, JU, VP, CL, I, XT, UL, XV, AO, IA, KI, RS, AL, SP, IP>;
    return GPack<Sub, GT, IsCov>{{{beta, ju, vp, cl, ne, nx, x, nlam, flmin, ulam, thr, maxit, lmu, ao, ia, kin, almo, nlp, jerr, setpb_f, int_param}, xv, rsqo}, g};
  }
};

// One glmnet() fit whose path advances on demand. Penalty m's coefficients are put back on the scale of x (the
// driver's loop after the path, done for that penalty only) and spread out as getcoef() does.
struct StepFit {
  bool ok = false; int n_warn = 0, p = 0, family = 0;
  virtual ~StepFit() {}
  virtual int count() const = 0;                     // penalties fit so far
  virtual bool finished() const = 0;
  virtual bool step() = 0;
  virtual double lam(int m) const = 0;               // alm on the returned scale (before fix.lam)
  virtual double lam_assumed_end() const = 0;        // the last penalty if the path runs its full length
  virtual void column(int m, double* beta, double& a0) = 0;
  virtual int jerr() const = 0;
};

struct BinomFit : StepFit {
  static constexpr gp::util::glm_type glm = gp::util::glm_type::binomial;
  using PathT = gp::ElnetPath<glm, gp::util::mode_type<glm>::two_class>;
  using ColT = decltype(std::declval<Eigen::MatrixXd&>().col(0));
  Args A; Eigen::MatrixXd yy, g, a0; Eigen::VectorXd ca, dev, alm, vq, ww, xm, xv, xs; Eigen::VectorXi ia, nin;
  std::vector<bool> ju; double nulldev = 0, sw = 0; int lmu = 0, nlp = 0, jerr_ = 0, nlam = 0, nx = 0;
  std::unique_ptr<ColT> y1, g1; std::unique_ptr<Eigen::Map<Eigen::MatrixXd>> ca_slice; std::unique_ptr<Eigen::Map<Eigen::VectorXd>> a0_slice;
  InternalParams ip; std::unique_ptr<Runner> run; std::vector<char> post;
  BinomFit(const double* X, int n, int p_, const double* y, const Params& P) {
    p = p_; family = 1; A = prep(X, n, p, P); n_warn += A.n_warn;
    if (!A.ok) return;
    int n1 = 0; for (int i = 0; i < n; ++i) n1 += y[i] == 1.0;
    int minclass = std::min(n1, n - n1);
    if (minclass <= 1) return;
    if (minclass < 8) n_warn++;
    nlam = A.nlam; nx = A.nx;
    yy.resize(n, 2); for (int i = 0; i < n; ++i) { yy(i, 0) = y[i] == 1.0 ? 1.0 : 0.0; yy(i, 1) = 1.0 - yy(i, 0); }
    g = Eigen::MatrixXd::Zero(n, 1); a0 = Eigen::MatrixXd::Zero(1, nlam);
    ca = Eigen::VectorXd::Zero((std::size_t) nx * nlam); dev = Eigen::VectorXd::Zero(nlam);
    ia = Eigen::VectorXi::Zero(nx); nin = Eigen::VectorXi::Zero(nlam); alm = Eigen::VectorXd::Zero(nlam);
    post.assign(nlam, 0);
    // ElnetDriver<binomial>::fit, up to the path
    try {
      vq = A.vp;
      if (vq.maxCoeff() <= 0) throw gp::util::non_positive_penalty_error();
      vq.array() = vq.array().max(0.0);
      vq *= vq.size() / vq.sum();
      const int no = A.x.rows(), ni = A.x.cols();
      ww.resize(no); xm.setZero(ni);
      if (A.isd) xs.setZero(ni);
      ju.assign(ni, false);
      gp::Chkvars::eval(A.x, ju);
      if (A.jd(0) > 0) for (int i = 1; i < A.jd(0) + 1; ++i) ju[A.jd(i) - 1] = false;
      if (std::find_if(ju.begin(), ju.end(), [](auto v) { return v; }) == ju.end()) throw gp::util::all_excluded_error();
      for (int i = 0; i < no; ++i) { ww(i) = yy.row(i).sum(); if (ww(i)) yy.row(i) /= ww(i); }
      sw = ww.sum();
      ww /= sw;
      gp::LStandardize1::eval(A.x, ww, ju, A.isd, A.intr, xm, xs);
      if (A.isd) for (int j = 0; j < ni; ++j) A.cl.col(j) *= xs(j);
      // FitPathBinomial<true>::eval, one class
      y1.reset(new ColT(yy.col(0))); g1.reset(new ColT(g.col(0)));
      ca_slice.reset(new Eigen::Map<Eigen::MatrixXd>(ca.data(), nx, nlam)); a0_slice.reset(new Eigen::Map<Eigen::VectorXd>(a0.data(), a0.size()));
      double parm = A.alpha, flmin = A.flmin, thr = P.thresh; int ne = A.ne, maxit = A.maxit, kopt = P.kopt; bool isd = A.isd, intr = A.intr;
      auto pack = PackOf<PathT>::binom(parm, ju, vq, A.cl, ne, nx, A.x, *y1, *g1, ww, nlam, flmin, A.ulam, thr, isd, intr, maxit, kopt, lmu,
                                       *a0_slice, *ca_slice, ia, nin, nulldev, dev, alm, nlp, jerr_, NoPb(), ip);
      run = make_runner<PathT>(pack, jerr_);
    } catch (const gp::util::elnet_error& e) { jerr_ = e.err_code(0); }
    if (!run || jerr_ > 0) return;
    ok = true;
  }
  int count() const override { return lmu; }
  bool finished() const override { return !run || run->done(); }
  bool step() override { if (!run) return false; return run->step(); }
  int jerr() const override { return jerr_; }
  double lam(int m) const override { return alm(m); }
  double lam_assumed_end() const override {
    if (A.flmin >= 1.0) return A.ulam(nlam - 1);
    double a = alm(lmu - 1); for (int m = lmu; m < nlam; ++m) a *= run->alf(); return a;
  }
  void column(int m, double* beta, double& a0v) override {
    if (!post[m]) {                                          // the driver's loop after the path, for penalty m
      int nk = nin(m); Eigen::Map<Eigen::MatrixXd> cs(ca.data() + (std::size_t) m * nx, nx, 1);
      if (A.isd) for (int l = 0; l < nk; ++l) cs(l, 0) /= xs(ia(l) - 1);
      if (A.intr == 0) a0(0, m) = 0.0; else for (int i = 0; i < nk; ++i) a0(0, m) -= cs(i, 0) * xm(ia(i) - 1);
      post[m] = 1;
    }
    std::fill(beta, beta + p, 0.0);
    for (int k = 0; k < nin(m); ++k) beta[ia[k] - 1] = ca[k + (std::size_t) nx * m];
    a0v = a0(0, m);
  }
};

struct GaussFit : StepFit {
  static constexpr gp::util::glm_type glm = gp::util::glm_type::gaussian;
  using CovT = gp::ElnetPath<glm, gp::util::mode_type<glm>::cov>;
  using NaiveT = gp::ElnetPath<glm, gp::util::mode_type<glm>::naive>;
  Args A; Eigen::VectorXd yy, w, a0, rsq, alm, vq, gv, xm, xs, xv, vlam; Eigen::MatrixXd ca; Eigen::VectorXi ia, nin;
  std::vector<bool> ju; double ym = 0, ys = 0; int lmu = 0, nlp = 0, jerr_ = 0, nlam = 0, nx = 0;
  InternalParams ip; std::unique_ptr<Runner> run; std::vector<char> post;
  GaussFit(const double* X, int n, int p_, const double* y, const Params& P) {
    p = p_; family = 0; A = prep(X, n, p, P); n_warn += A.n_warn;
    if (!A.ok) return;
    yy = Eigen::Map<const Eigen::VectorXd>(y, n); w = Eigen::VectorXd::Ones(n);
    double ybar = 0.0; if (A.intr) { long double s = 0; for (int i = 0; i < n; ++i) s += yy[i] * 1.0; ybar = (double) s / (double) n; }
    long double nd = 0; for (int i = 0; i < n; ++i) { double d = yy[i] - ybar; nd += 1.0 * (d * d); }
    if ((double) nd == 0.0) return;
    const int ka = P.type_gaussian == 0 ? (p < 500 ? 1 : 2) : P.type_gaussian;
    nlam = A.nlam; nx = A.nx;
    a0 = Eigen::VectorXd::Zero(nlam); rsq = Eigen::VectorXd::Zero(nlam); ca = Eigen::MatrixXd::Zero(nx, nlam);
    ia = Eigen::VectorXi::Zero(nx); nin = Eigen::VectorXi::Zero(nlam); alm = Eigen::VectorXd::Zero(nlam);
    post.assign(nlam, 0);
    // ElnetDriver<gaussian>::fit, up to the path (ka here is the driver's: true for naive)
    const bool naive = ka == 2;
    try {
      vq = A.vp;
      if (vq.maxCoeff() <= 0) throw gp::util::non_positive_penalty_error();
      vq.array() = vq.array().max(0.0);
      vq *= vq.size() / vq.sum();
      const int ni = A.x.cols();
      xm.setZero(ni); xs.setZero(ni); xv.setZero(ni); vlam.setZero(nlam);
      ju.assign(ni, false);
      gp::Chkvars::eval(A.x, ju);
      if (A.jd(0) > 0) for (int i = 1; i < A.jd(0) + 1; ++i) ju[A.jd(i) - 1] = false;
      if (std::find_if(ju.begin(), ju.end(), [](auto v) { return v; }) == ju.end()) throw gp::util::all_excluded_error();
      bool isd = A.isd, intr = A.intr;
      if (!naive) { gv.setZero(ni); gp::Standardize::eval(A.x, yy, w, isd, intr, ju, gv, xm, xs, ym, ys, xv); }
      else gp::Standardize1::eval(A.x, yy, w, isd, intr, ju, xm, xs, ym, ys, xv);
      A.cl /= ys;
      if (isd) for (int j = 0; j < ni; ++j) A.cl.col(j) *= xs(j);
      if (A.flmin >= 1.0) vlam = A.ulam / ys;
      double parm = A.alpha, flmin = A.flmin, thr = P.thresh; int ne = A.ne, maxit = A.maxit, nl = nlam, nxx = nx;
      if (!naive) {
        auto pack = PackOf<CovT>::gauss(parm, ju, vq, A.cl, gv, ne, nxx, A.x, nl, flmin, vlam, thr, maxit, xv, lmu, ca, ia, nin, rsq, alm, nlp, jerr_, NoPb(), ip);
        run = make_runner<CovT>(pack, jerr_);
      } else {
        auto pack = PackOf<NaiveT, false>::gauss(parm, ju, vq, A.cl, yy, ne, nxx, A.x, nl, flmin, vlam, thr, maxit, xv, lmu, ca, ia, nin, rsq, alm, nlp, jerr_, NoPb(), ip);
        run = make_runner<NaiveT>(pack, jerr_);
      }
    } catch (const gp::util::elnet_error& e) { jerr_ = e.err_code(0); }
    if (!run || jerr_ > 0) return;
    ok = true;
  }
  int count() const override { return lmu; }
  bool finished() const override { return !run || run->done(); }
  bool step() override { if (!run) return false; return run->step(); }
  int jerr() const override { return jerr_; }
  double lam(int m) const override { double a = alm(m); a *= ys; return a; }
  double lam_assumed_end() const override {
    double a;
    if (A.flmin >= 1.0) a = vlam(nlam - 1);
    else { a = alm(lmu - 1); for (int m = lmu; m < nlam; ++m) a *= run->alf(); }
    a *= ys; return a;
  }
  void column(int m, double* beta, double& a0v) override {
    if (!post[m]) {
      int nk = nin(m);
      for (int l = 0; l < nk; ++l) ca(l, m) *= ys / xs(ia(l) - 1);
      a0(m) = 0.0;
      if (A.intr) { for (int i = 0; i < nk; ++i) a0(m) -= ca(i, m) * xm(ia(i) - 1); a0(m) += ym; }
      post[m] = 1;
    }
    std::fill(beta, beta + p, 0.0);
    for (int k = 0; k < nin(m); ++k) beta[ia[k] - 1] = ca(k, m);
    a0v = a0(m);
  }
};

std::unique_ptr<StepFit> step_fit(const double* X, int n, int p, const double* y, const Params& P) {
  if (P.family == 1) return std::unique_ptr<StepFit>(new BinomFit(X, n, p, y, P));
  return std::unique_ptr<StepFit>(new GaussFit(X, n, p, y, P));
}

// A path as fit so far: its penalties (fix.lam applied once three are known, as glmnet() does when the path has
// more than two) and lambda.interp()'s scale, lam[0] - lam[k - 1] over the path's full length k (the full length
// when the path has ended, else the length it has when it runs to nlambda).
struct Seen {
  StepFit* f; std::vector<double> lam, a0; std::vector<std::vector<double>> beta;
  void sync() {
    int c = f->count();
    while ((int) lam.size() < c) {
      int m = lam.size(); lam.push_back(f->lam(m)); beta.emplace_back(f->p); double a; f->column(m, beta.back().data(), a); a0.push_back(a);
    }
  }
  double lam_fixed(int m) const { if (m == 0 && lam.size() > 2) return std::exp(2 * std::log(lam[1]) - std::log(lam[2])); return lam[m]; }
  double den() const { return lam_fixed(0) - (f->finished() ? lam.back() : f->lam_assumed_end()); }
  // need the path down to s (or to its end) and three penalties (for fix.lam), unless it has ended
  void reach(double s) {
    sync();
    while (!f->finished() && (lam.size() < 3 || lam_fixed((int) lam.size() - 1) > s)) { f->step(); sync(); }
  }
};

// coef_at() for a path seen so far: lambda.interp() with the given scale
std::vector<double> coef_seen(const Seen& f, double s, double den) {
  const int k = f.lam.size(), p = f.f->p; int left, right; double frac;
  if (k == 1) { left = right = 0; frac = 1.0; }
  else {
    double lam0 = f.lam_fixed(0);
    double sf = (lam0 - s) / den;
    std::vector<double> ln(k), idx(k); for (int i = 0; i < k; ++i) { ln[i] = (lam0 - f.lam_fixed(i)) / den; idx[i] = i + 1; }
    double lo = *std::min_element(ln.begin(), ln.end()), hi = *std::max_element(ln.begin(), ln.end());
    if (sf < lo) sf = lo; if (sf > hi) sf = hi;
    double coord = approx1(sf, ln, idx);
    left = (int) std::floor(coord) - 1; right = (int) std::ceil(coord) - 1;
    frac = (sf - ln[right]) / (ln[left] - ln[right]);
    if (left == right) frac = 1.0;
    if (std::abs(ln[left] - ln[right]) < DBL_EPSILON) frac = 1.0;
  }
  std::vector<double> c(p + 1);
  auto at = [&](int row, int col) { return row == 0 ? f.a0[col] : f.beta[col][row - 1]; };
  for (int r = 0; r <= p; ++r) c[r] = at(r, left) * frac + at(r, right) * (1.0 - frac);
  return c;
}

}  // namespace

CV cv_full(const double* X, int n, int p, const double* y, const Params& P, const std::vector<int>& foldid);

CV cv(const double* X, int n, int p, const double* y, const Params& P, const std::vector<int>& foldid) {
  if (P.stop_after < 0 || P.family == 2 || P.s_kind == 2) return cv_full(X, n, p, y, P, foldid);
  CV out;
  if (!P.lambda.empty() && P.lambda.size() < 2) return out;
  int nfolds = 0; for (int v : foldid) nfolds = std::max(nfolds, v);
  if (nfolds < 3) return out;
  // glmnet() of the full data, then of each fold's training rows, as cv.glmnet.raw() calls them; a call that fails ends
  // the CV fit after the calls before it have run their whole paths (their warnings counted as glmnet() counts them)
  auto run_out = [](StepFit* f) { while (!f->finished()) f->step(); };
  auto ended_warn = [](StepFit* f) { return f->jerr() < 0 ? 1 : 0; };
  std::unique_ptr<StepFit> full = step_fit(X, n, p, y, P); out.n_warn += full->n_warn; out.full.p = p;
  if (!full->ok) return out;
  full->step();
  if (full->finished() && full->count() < 1) { out.n_warn += ended_warn(full.get()); return out; }
  Seen F{full.get()};
  auto fill_full = [&]() {
    F.sync();
    out.full.p = p; out.full.lmu = F.lam.size(); out.full.beta.assign((std::size_t) p * out.full.lmu, 0.0);
    for (int l = 0; l < out.full.lmu; ++l) std::copy(F.beta[l].begin(), F.beta[l].end(), out.full.beta.begin() + (std::size_t) p * l);
    out.full.a0 = F.a0; out.full.lambda.resize(out.full.lmu); for (int l = 0; l < out.full.lmu; ++l) out.full.lambda[l] = F.lam_fixed(l);
    out.full.ok = true;
  };
  int tm = P.type_measure;
  const int def = P.family == 0 ? 1 : 2;
  bool allowed = tm == 0 || (P.family == 0 ? (tm == 1 || tm == 2 || tm == 5) : (tm == 1 || tm == 2 || tm == 3 || tm == 5));
  std::vector<std::vector<int>> te(nfolds + 1);
  std::vector<std::unique_ptr<StepFit>> fk(nfolds + 1);
  for (int k = 1; k <= nfolds; ++k) {
    std::vector<int> tr; for (int i = 0; i < n; ++i) (foldid[i] == k ? te[k] : tr).push_back(i);
    std::vector<double> Xt((std::size_t) tr.size() * p), yt(tr.size());
    for (int j = 0; j < p; ++j) for (std::size_t r = 0; r < tr.size(); ++r) Xt[r + tr.size() * j] = X[tr[r] + (std::size_t) n * j];
    for (std::size_t r = 0; r < tr.size(); ++r) yt[r] = y[tr[r]];
    fk[k] = step_fit(Xt.data(), tr.size(), p, yt.data(), P); out.n_warn += fk[k]->n_warn;
    bool failed = !fk[k]->ok;
    if (!failed) { fk[k]->step(); if (fk[k]->finished() && fk[k]->count() < 1) { out.n_warn += ended_warn(fk[k].get()); failed = true; } }
    if (failed) {
      run_out(full.get()); out.n_warn += ended_warn(full.get());
      for (int j = 1; j < k; ++j) { run_out(fk[j].get()); out.n_warn += ended_warn(fk[j].get()); }
      fill_full(); out.full.n_warn = 0;
      return out;
    }
  }
  if (tm == 0) tm = def; else if (!allowed) { tm = def; out.n_warn++; }
  bool grouped = P.grouped;
  if (((double) n / (double) nfolds < 3) && grouped) { out.n_warn++; grouped = false; }
  std::vector<double> wis(nfolds + 1, 0.0); for (int i = 0; i < n; ++i) wis[foldid[i]] += 1.0;
  std::vector<Seen> S(nfolds + 1); for (int k = 1; k <= nfolds; ++k) S[k].f = fk[k].get();
  // the CV curve at penalty l of the full path, from the fold paths as seen now (cv.glmnet's buildPredmat(), cvraw and cvstats())
  std::vector<std::vector<double>> den_used(nfolds + 1);
  auto curve_at = [&](int l, double& cvm, double& cvsd) {
    const double s = F.lam_fixed(l);
    std::vector<double> col(n, NA_REAL), eta;
    for (int k = 1; k <= nfolds; ++k) {
      S[k].reach(s);
      const double dk = S[k].den(); if ((int) den_used[k].size() <= l) den_used[k].resize(l + 1); den_used[k][l] = dk;
      std::vector<double> c = coef_seen(S[k], s, dk);
      eta.resize(te[k].size()); link_rows(c, X, te[k].data(), te[k].size(), n, p, eta.data());
      for (std::size_t r = 0; r < te[k].size(); ++r) col[te[k][r]] = eta[r];
    }
    std::vector<double> raw(n);
    for (int i = 0; i < n; ++i) {
      double e = col[i], v;
      if (P.family == 0) { double d = y[i] - e; v = tm == 5 ? std::abs(d) : d * d; }
      else {
        double pr = 1.0 / (1.0 + std::exp(-e)), y2 = y[i] == 1.0 ? 1.0 : 0.0, y1 = 1.0 - y2;
        if (tm == 1) { double a = y1 - (1 - pr), b = y2 - pr; v = a * a + b * b; }
        else if (tm == 5) v = std::abs(y1 - (1 - pr)) + std::abs(y2 - pr);
        else if (tm == 3) v = y1 * (pr > 0.5) + y2 * (pr <= 0.5);
        else { double pc = std::min(std::max(pr, 1e-5), 1 - 1e-5); double lp = y1 * std::log(1 - pc) + y2 * std::log(pc); v = 2 * (0.0 - lp); }
      }
      raw[i] = v;
    }
    if (grouped) {
      std::vector<double> fm(nfolds + 1);
      for (int k = 1; k <= nfolds; ++k) {
        long double sx = 0, sw = 0;
        for (int i = 0; i < n; ++i) if (foldid[i] == k) { double v = raw[i]; if (std::isinf(v) || ISNAN(v)) continue; sx += v * 1.0; sw += 1.0; }
        fm[k] = (double) sx / (double) sw;
      }
      long double sx = 0, sw = 0; for (int k = 1; k <= nfolds; ++k) { if (ISNAN(fm[k])) continue; if (wis[k] != 0) sx += fm[k] * wis[k]; sw += wis[k]; }
      cvm = (double) sx / (double) sw;
      long double sq = 0, sw2 = 0; for (int k = 1; k <= nfolds; ++k) { double d = fm[k] - cvm; double q = d * d; if (ISNAN(q)) continue; if (wis[k] != 0) sq += q * wis[k]; sw2 += wis[k]; }
      cvsd = std::sqrt(((double) sq / (double) sw2) / ((double) nfolds - 1));
    } else {
      long double sx = 0, sw = 0; int Nl = 0;
      for (int i = 0; i < n; ++i) { double v = raw[i]; if (ISNAN(v)) continue; sx += v * 1.0; sw += 1.0; }
      for (int i = 0; i < n; ++i) if (!ISNAN(col[i])) ++Nl;
      cvm = (double) sx / (double) sw;
      long double sq = 0, sw2 = 0; for (int i = 0; i < n; ++i) { double d = raw[i] - cvm; double q = d * d; if (ISNAN(q)) continue; sq += q * 1.0; sw2 += 1.0; }
      cvsd = std::sqrt(((double) sq / (double) sw2) / ((double) Nl - 1));
    }
  };
  // advance penalty by penalty; stop W penalties past the minimum
  const int W = P.stop_after; int L = 0; double best = R_PosInf; int ibest = -1;
  std::vector<double> cvm_seen, cvsd_seen;
  for (int l = 0; ; ++l) {
    F.sync(); while (!F.f->finished() && ((int) F.lam.size() < l + 1 || F.lam.size() < 3)) { F.f->step(); F.sync(); }
    if (l >= (int) F.lam.size()) break;
    L = l + 1;
    if (W < 0) continue;
    double cvm, cvsd; curve_at(l, cvm, cvsd); cvm_seen.push_back(cvm); cvsd_seen.push_back(cvsd);
    if (!ISNAN(cvsd) && !ISNAN(cvm) && cvm < best) { best = cvm; ibest = l; }
    if (ibest >= 0 && l - ibest >= W) break;
  }
  if (W < 0) for (int k = 1; k <= nfolds; ++k) { S[k].sync(); while (!S[k].f->finished()) { S[k].f->step(); S[k].sync(); } }   // every path to its end
  out.n_curve = L;
  // the curve over the penalties reached, with each fold path's scale as known at the end
  std::vector<double> cvm(L), cvsd(L);
  for (int l = 0; l < L; ++l) {
    bool same = l < (int) cvm_seen.size();                 // computed with each fold path's scale as it is now: keep
    for (int k = 1; same && k <= nfolds; ++k) same = den_used[k][l] == S[k].den();
    if (same) { cvm[l] = cvm_seen[l]; cvsd[l] = cvsd_seen[l]; } else curve_at(l, cvm[l], cvsd[l]);
  }
  for (int k = 0; k <= nfolds; ++k) { StepFit* f = k == 0 ? full.get() : fk[k].get(); if (f->jerr() < 0) out.n_warn++; }
  fill_full();                                             // glmnet() of the full data: the penalties reached
  std::vector<double> lam2, cvm2, cvsd2; for (int l = 0; l < L; ++l) if (!ISNAN(cvsd[l])) { lam2.push_back(F.lam_fixed(l)); cvm2.push_back(cvm[l]); cvsd2.push_back(cvsd[l]); }
  if (lam2.empty()) return out;
  double cvmin = R_PosInf; for (double v : cvm2) if (!ISNAN(v) && v < cvmin) cvmin = v;
  double lmin = R_NegInf; for (std::size_t t = 0; t < lam2.size(); ++t) if (cvm2[t] <= cvmin && lam2[t] > lmin) lmin = lam2[t];
  std::size_t idmin = 0; while (idmin < lam2.size() && lam2[idmin] != lmin) ++idmin;
  double semin = cvm2[idmin] + cvsd2[idmin];
  double l1se = R_NegInf; for (std::size_t t = 0; t < lam2.size(); ++t) if (cvm2[t] <= semin && lam2[t] > l1se) l1se = lam2[t];
  out.lambda_min = lmin; out.lambda_1se = l1se;
  out.s = P.s_kind == 0 ? l1se : lmin;
  out.ok = true;
  return out;
}

}  // namespace gnet

// ---- R interface ----------------------------------------------------------------------------------------------

namespace {
gnet::Params params_from(const Rcpp::List& L) {
  gnet::Params P;
  P.family = Rcpp::as<int>(L["family"]); P.alpha = Rcpp::as<double>(L["alpha"]); P.nlambda = Rcpp::as<int>(L["nlambda"]);
  P.lmr = Rcpp::as<double>(L["lmr"]); P.lambda = Rcpp::as<std::vector<double>>(L["lambda"]);
  P.standardize = Rcpp::as<bool>(L["standardize"]); P.intercept = Rcpp::as<bool>(L["intercept"]); P.thresh = Rcpp::as<double>(L["thresh"]);
  P.dfmax = Rcpp::as<int>(L["dfmax"]); P.pmax = Rcpp::as<int>(L["pmax"]); P.pf = Rcpp::as<std::vector<double>>(L["pf"]);
  P.exclude = Rcpp::as<std::vector<int>>(L["exclude"]); P.maxit = Rcpp::as<int>(L["maxit"]); P.type_gaussian = Rcpp::as<int>(L["type_gaussian"]);
  P.kopt = Rcpp::as<int>(L["kopt"]); P.type_measure = Rcpp::as<int>(L["type_measure"]); P.nfolds = Rcpp::as<int>(L["nfolds"]);
  P.grouped = Rcpp::as<bool>(L["grouped"]); P.s_kind = Rcpp::as<int>(L["s_kind"]); P.s_value = Rcpp::as<double>(L["s_value"]);
  if (L.containsElementNamed("stop_after")) P.stop_after = Rcpp::as<int>(L["stop_after"]);
  return P;
}
Rcpp::List path_list(const gnet::Path& f) {
  Rcpp::NumericMatrix B(f.p, f.lmu); std::copy(f.beta.begin(), f.beta.end(), B.begin());
  return Rcpp::List::create(Rcpp::Named("ok") = f.ok, Rcpp::Named("a0") = f.a0, Rcpp::Named("beta") = B, Rcpp::Named("lambda") = f.lambda, Rcpp::Named("n_warn") = f.n_warn);
}
gnet::Path path_from(const Rcpp::List& L) {
  gnet::Path f; Rcpp::NumericMatrix B = L["beta"]; f.p = B.nrow(); f.lmu = B.ncol(); f.beta.assign(B.begin(), B.end());
  f.a0 = Rcpp::as<std::vector<double>>(L["a0"]); f.lambda = Rcpp::as<std::vector<double>>(L["lambda"]); f.ok = true; return f;
}
}  // namespace

// One glmnet() fit (for checking against glmnet).
// [[Rcpp::export(.gnet_fit_cpp)]]
Rcpp::List gnet_fit_cpp(const Rcpp::NumericMatrix& X, const Rcpp::NumericVector& y, const Rcpp::List& params) {
  return path_list(gnet::fit(X.begin(), X.nrow(), X.ncol(), y.begin(), params_from(params)));
}

// One cv.glmnet() fit with the inner folds drawn after set.seed(seed) (or given in foldid when seed is NA).
// [[Rcpp::export(.gnet_cv_cpp)]]
Rcpp::List gnet_cv_cpp(const Rcpp::NumericMatrix& X, const Rcpp::NumericVector& y, const Rcpp::List& params, int seed, const Rcpp::IntegerVector& foldid) {
  gnet::Params P = params_from(params);
  std::vector<int> f = seed == NA_INTEGER ? Rcpp::as<std::vector<int>>(foldid) : gnet::draw_foldid(seed, X.nrow(), P.nfolds);
  gnet::CV r = gnet::cv(X.begin(), X.nrow(), X.ncol(), y.begin(), P, f);
  Rcpp::List out = path_list(r.full);
  out["ok"] = r.ok; out["s"] = r.s; out["lambda_min"] = r.lambda_min; out["lambda_1se"] = r.lambda_1se; out["n_warn"] = r.n_warn; out["n_curve"] = r.n_curve; out["foldid"] = f;
  return out;
}

// Predictions on the response scale at s from a fitted path (list from .gnet_cv_cpp or .gnet_fit_cpp).
// [[Rcpp::export(.gnet_predict_cpp)]]
Rcpp::NumericVector gnet_predict_cpp(const Rcpp::List& fit, double s, int family, const Rcpp::NumericMatrix& Xnew) {
  gnet::Path f = path_from(fit); Rcpp::NumericVector out(Xnew.nrow());
  gnet::predict(f, s, family, Xnew.begin(), Xnew.nrow(), Xnew.nrow(), out.begin());
  return out;
}

// A whole K-fold run of cv.glmnet() (cv_model's run hook): each training set's inner folds drawn after
// set.seed(seed), as .fit_predict() does before every fit.
// [[Rcpp::export(.gnet_run_cpp)]]
Rcpp::List gnet_run_cpp(const Rcpp::NumericMatrix& X, const Rcpp::NumericVector& y, const Rcpp::IntegerVector& folds, int K, const Rcpp::List& params, int seed) {
  gnet::Params P = params_from(params); const int n = X.nrow(), p = X.ncol();
  Rcpp::NumericVector pred(n, NA_REAL); int no_pred = 0, n_warn = 0;
  for (int k = 1; k <= K; ++k) {
    std::vector<int> tr, te; for (int i = 0; i < n; ++i) { if (folds[i] == k) te.push_back(i); else tr.push_back(i); }
    if (te.empty()) continue;
    std::vector<double> Xt((std::size_t) tr.size() * p), yt(tr.size()), Xe((std::size_t) te.size() * p);
    for (int j = 0; j < p; ++j) { for (std::size_t r = 0; r < tr.size(); ++r) Xt[r + tr.size() * j] = X(tr[r], j); for (std::size_t r = 0; r < te.size(); ++r) Xe[r + te.size() * j] = X(te[r], j); }
    for (std::size_t r = 0; r < tr.size(); ++r) yt[r] = y[tr[r]];
    gnet::CV fit = gnet::cv(Xt.data(), tr.size(), p, yt.data(), P, gnet::draw_foldid(seed, tr.size(), P.nfolds)); n_warn += fit.n_warn;
    if (!fit.ok) { ++no_pred; continue; }
    std::vector<double> pr(te.size());
    if (!gnet::predict(fit.full, fit.s, P.family, Xe.data(), te.size(), te.size(), pr.data())) { ++no_pred; continue; }
    for (std::size_t r = 0; r < te.size(); ++r) pred[te[r]] = pr[r];
  }
  return Rcpp::List::create(Rcpp::Named("p") = pred, Rcpp::Named("n_no_pred") = no_pred, Rcpp::Named("n_rank_deficient") = 0,
                            Rcpp::Named("n_not_converged") = 0, Rcpp::Named("n_warn") = n_warn);
}
