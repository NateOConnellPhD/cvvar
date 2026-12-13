// cv.glmnet() in C++: glmnet's solver (glmnetpp, from glmnet 4.1-8 by Friedman, Hastie, Tibshirani, Narasimhan, Tay,
// Simon and Yang, GPL-2; headers in src/glmnetpp/include, unchanged) called directly, with glmnet's R code around it
// done step for step (see gnet.h). Sums follow R's sum() (long double), interpolation R's approx().

#include <RcppEigen.h>
// [[Rcpp::depends(RcppEigen)]]
#include <glmnetpp>
#include <cmath>
#include <algorithm>
#include <cfloat>
#include "gnet.h"
#include "rrng.h"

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

Path fit(const double* X, int n, int p, const double* y, const Params& P) {
  Path out; out.p = p;
  if (p <= 1) return out;                                                  // "x should be a matrix with 2 or more columns"
  for (std::size_t t = 0; t < (std::size_t) n * p; ++t) if (std::isnan(X[t])) return out;
  std::vector<double> pf = P.pf.empty() ? std::vector<double>(p, 1.0) : P.pf;
  if ((int) pf.size() != p) return out;
  double alpha = P.alpha;
  if (alpha > 1) { out.n_warn++; alpha = 1; }
  if (alpha < 0) { out.n_warn++; alpha = 0; }
  int nlam = P.nlambda;
  const int dfmax = P.dfmax >= 0 ? P.dfmax : p + 1, pmx = P.pmax >= 0 ? P.pmax : std::min(dfmax * 2 + 20, p);
  std::vector<int> ex = P.exclude; for (int j = 0; j < p; ++j) if (std::isinf(pf[j]) && pf[j] > 0) ex.push_back(j + 1);
  std::sort(ex.begin(), ex.end()); ex.erase(std::unique(ex.begin(), ex.end()), ex.end());
  Eigen::VectorXi jd;
  if (!ex.empty()) {
    for (int e : ex) if (e < 1 || e > p) return out;                       // "Some excluded variables out of range"
    for (int e : ex) pf[e - 1] = 1.0;
    jd.resize(ex.size() + 1); jd[0] = ex.size(); for (std::size_t t = 0; t < ex.size(); ++t) jd[t + 1] = ex[t];
  } else { jd.resize(1); jd[0] = 0; }
  Eigen::VectorXd vp = Eigen::Map<const Eigen::VectorXd>(pf.data(), p);
  Eigen::MatrixXd cl(2, p); cl.row(0).setConstant(-InternalParams::big); cl.row(1).setConstant(InternalParams::big);
  double flmin; Eigen::VectorXd ulam;
  if (P.lambda.empty()) {
    double lmr = P.lmr >= 0 ? P.lmr : (n < p ? 1e-2 : 1e-4);
    if (lmr >= 1) return out;
    flmin = lmr; ulam = Eigen::VectorXd::Zero(1);
  } else {
    for (double l : P.lambda) if (l < 0) return out;
    flmin = 1.0; std::vector<double> u = P.lambda; std::sort(u.begin(), u.end(), std::greater<double>());
    ulam = Eigen::Map<Eigen::VectorXd>(u.data(), u.size()); nlam = u.size();
  }
  const int isd = P.standardize ? 1 : 0, intr = P.intercept ? 1 : 0, ne = dfmax, nx = pmx, maxit = P.maxit;
  Eigen::MatrixXd x = Eigen::Map<const Eigen::MatrixXd>(X, n, p);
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

CV cv(const double* X, int n, int p, const double* y, const Params& P, const std::vector<int>& foldid) {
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
  out["ok"] = r.ok; out["s"] = r.s; out["lambda_min"] = r.lambda_min; out["lambda_1se"] = r.lambda_1se; out["n_warn"] = r.n_warn; out["foldid"] = f;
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
