## Scoring: every statistic from the stored runs, no fits ----------------------
##
## The definitions are those of O'Connell and Speiser, 2026: the half-sample statistic, the working model's ratio and
## its jackknife, the variance of the reported estimate, the degrees of freedom, the scale and the interval.
##
## The CV procedure is whatever was run: R runs of K-fold CV, reported as their mean. Its variance at any size is the
## variance over datasets of a dataset's mean run plus the split noise over R. haven_runs() makes L = aux_runs runs
## with independent partitions on every half of a split and on every synthetic dataset and its halves. On one block
## the mean x of its L runs and their sample variance d give
##     E(x^2 - c d | block) = (mean run)^2 + (split noise) / R,    c = 1 / L - 1 / R,
## the second moment of the mean of R runs, so every square in the half-sample statistic and in the working model's
## ratio is corrected by c d and the half-sample statistic W is unbiased for the variance of the procedure at size h.
## With L = R nothing is corrected: every block ran the whole procedure. W kappa-hat is the variance of the reported
## estimate. A null fit (constant held-out predictions) enters the squares like any other value.
##
## The interval's critical value. With L = R (direct HAVEN) it is the t quantile at the working degrees of freedom.
## With L < R (Cross-run HAVEN) the half-sample statistic is W = P - C, with P the mean over sweeps of half the squared
## difference of the two halves' means and C the mean correction, and the squared radius is
##     kappa-hat * P * psi(u) * {1 + c1 (s2_K + s2_W)},    u = C / P,
## (.derived_critical()): psi and c1 are closed forms in the number of sweeps and of runs on each half, s2_K is the
## Monte Carlo term of the ratio and s2_W the sampling term of the working degrees of freedom. On sqrt(W kappa-hat) the
## critical value is sqrt[psi(u) {1 + c1 (s2_K + s2_W)} / (1 - u)]. At u = 0 it agrees with the t quantile to first
## order in the two terms.

#' Compute HAVEN from stored runs
#'
#' @param runs The output of [haven_runs()].
#' @param B,RQ Number of half-sample splits and of synthetic datasets to use
#'   (the first so many). All stored by default.
#' @param alpha One minus the level of the interval.
#' @param depth 2 for the half-sample estimator; 4 for the depth-4
#'   extrapolation (needs two stored lower layers), from the same number of
#'   runs on each block as depth 2. A line with null runs is scored like any
#'   other; its details give the null rate at each layer on the data and under
#'   the working model (`depth$null_rate`).
#' @param check Score the check of depth two from a second layer (lines
#'   without null runs).
#' @param S Sweeps to use at each lower layer (the first so many).
#' @param aux_runs Number of the stored runs on each half and synthetic dataset
#'   to use (the first so many); all of them by default. Runs made with
#'   `aux_runs = R` can be scored at 2 as well, which gives the two-run estimate
#'   from the same fits; that needs each run's contributions, kept for the first
#'   two runs of the first `keep_first` sweeps.
#' @param critical `"derived"` (the default) gives every line the derived
#'   critical value: the squared radius is
#'   `kappa * P * psi(u) * (1 + c1 * (s2_K + s2_W))`, with `P` the mean over
#'   splits of half the squared difference of the two halves' means, `u` the
#'   share of `P` that the run correction removes, `s2_K` the Monte Carlo term
#'   of the working model's ratio and `s2_W` the sampling term; `psi` and `c1`
#'   are closed forms in the number of splits and of runs on each half. A line
#'   scored from all `R` runs (direct HAVEN) has no run correction: `u` is 0
#'   and its critical value is the t quantile at the number of splits times
#'   `sqrt(1 + c1 * (s2_K + s2_W))`. `"t"` gives every line the t quantile at
#'   the working degrees of freedom.
#' @param null_fit What to do with a line whose reported cross-validation had a
#'   null fit: a fold whose held-out predictions are all equal, as when a lasso
#'   selects no predictor or a tree makes no split. Every line is marked
#'   (`null_fit`). With `"withhold"` (the default) no interval is issued for R
#'   squared on such a line. R squared measures the improvement of the fits
#'   over predicting each fold's training mean, and a null fit has none, so
#'   the variance of the report across datasets is not identified from a
#'   dataset in which null fits occur. Other metrics keep their interval. With
#'   `"flag"` the line is marked and every interval is issued.
#' @return An object of class `haven_score`: `lines`, one row per model and
#'   metric, and `details`, every piece of every line. In `lines`, `crit` is
#'   the critical value applied to the standard error and `interval` names it
#'   (`"derived"` or `"t"`); `df` is the working degrees of freedom;
#'   `lower_t` and `upper_t` are the interval at the t quantile, equal to
#'   `lower` and `upper` when `interval` is `"t"`; `run_share` is `u`, 0 for
#'   direct HAVEN. `null_fit` marks a line whose reported cross-validation had
#'   a null fit; where its interval is withheld, `interval` is `"withheld"`,
#'   `lower`, `upper`, `lower_t` and `upper_t` are `NA`, and `lower_flagged` and
#'   `upper_flagged` hold the interval that was not issued.
#' @export
haven_score <- function(runs, B = NULL, RQ = NULL, alpha = 0.05, depth = 2L, check = FALSE, S = NULL, aux_runs = NULL,
                        critical = c("derived", "t"), null_fit = c("withhold", "flag")) {
  if (!inherits(runs, "haven_runs")) stop("`runs` must come from haven_runs().", call. = FALSE)
  critical <- match.arg(critical); null_fit <- match.arg(null_fit)
  Lg <- .aux_of(runs)
  Lr <- if (is.null(aux_runs)) Lg else as.integer(aux_runs)
  if (Lr != Lg && (length(Lr) != 1L || is.na(Lr) || Lr < 2L || Lr > Lg))
    stop("`aux_runs` must be between 2 and the ", Lg, " run", if (Lg > 1L) "s" else "", " stored on each half.", call. = FALSE)
  if (check && Lr > 1L && Lr < runs$R)
    stop("The check of depth two is scored from runs made with `aux_runs = R` in this version.", call. = FALSE)
  if (depth >= 4L && Lr > 1L && Lr < runs$R && length(runs$sweeps) > 1L && is.null(runs$synthetic$layers[[1]]$est_runs))
    stop("Depth beyond 2 from fewer runs than R on each block needs each run's estimate on the lower-layer blocks of the synthetic datasets, ",
         "which haven_runs() keeps from version 0.0.0.9016.", call. = FALSE)
  Lk <- if (is.null(runs$layer_runs)) Lg else as.integer(runs$layer_runs)   # runs stored on each lower-layer block
  if ((depth >= 4L || check) && length(runs$sweeps) > 1L && Lr > Lk)
    stop("Depth beyond 2 and the check of depth two at `aux_runs` = ", Lr, " need that many runs on each lower-layer block; these runs hold ", Lk,
         " (`layer_runs`). Score them with `aux_runs` = ", Lk, " or fewer.", call. = FALSE)
  B <- if (is.null(B)) runs$B else min(as.integer(B), runs$sweeps[[1]]$sweeps)
  RQ <- if (is.null(RQ)) runs$RQ else min(as.integer(RQ), runs$RQ)
  ## the half-sample permutations are not stored with the runs (B x n integers, most of a stored run at large B);
  ## they are drawn again from the seed, the same draws haven_runs() made
  if (is.null(runs$perms)) runs$perms <- list(.rrng_perms(task_seed(runs$seed, "split_perm"), runs$n, runs$B))
  det <- list()
  for (l in runs$models) for (m in runs$metrics) {
    d <- .score_line(runs, l, m, B, RQ, alpha, Lr, critical == "derived")
    if (depth >= 4L || check) d <- .score_depth(runs, l, m, d, B, RQ, S, depth, check, alpha)
    d$wm_check <- .wm_check(d$estimate, .line_inputs(runs, l, m, 1L, RQ, Lr, synthetic_only = TRUE)$Rs)
    d$wm_z <- d$wm_check$z
    det[[paste(l, m, sep = "_")]] <- .null_fit_line(runs, l, m, d, null_fit)
  }
  structure(list(lines = .lines_frame(det), details = det, budget = list(B = B, RQ = RQ, S = S), alpha = alpha, depth = depth, aux_runs = Lr,
                 critical = critical, null_fit = null_fit),
            class = "haven_score")
}

## A null fit: a fold of the reported cross-validation (its R runs on the full data) whose held-out predictions are all
## equal, as when a lasso selects no predictor or a tree makes no split. Every line carries null_fit. For the metrics in
## .NULL_FIT_WITHHELD no interval is issued for a flagged line. R squared is the improvement of the fits over predicting
## each fold's training mean, plus the R squared of that benchmark; the benchmark's averages, over fold assignments, to
## -(1 + sum_k b_k / (n - b_k)) / (n - 1) whatever the data (b_k the fold sizes; -(2K - 1) / ((K - 1)(n - 1)) for equal
## folds). A fold with a null fit therefore adds nothing to the sampling variation of the report, and the variance of the
## report across datasets is not identified from a dataset in which such fits occur. The interval that would have been
## issued is kept as lower_flagged and upper_flagged, for study. `null_fit = "flag"` marks the line and issues it.
.NULL_FIT_WITHHELD <- "r2"
.null_fit_line <- function(runs, l, m, d, null_fit) {
  nf <- runs$full$null
  d$null_fit <- if (is.null(nf)) NA else any(nf[, l, m] %in% TRUE)
  d$lower_flagged <- NA_real_; d$upper_flagged <- NA_real_
  if (isTRUE(d$exists) && isTRUE(d$null_fit) && null_fit == "withhold" && m %in% .NULL_FIT_WITHHELD) {
    d$lower_flagged <- d$lower; d$upper_flagged <- d$upper
    d$lower <- NA_real_; d$upper <- NA_real_; d$lower_t <- NA_real_; d$upper_t <- NA_real_; d$interval <- "withheld"
  }
  d
}

## The number of runs stored on each half and synthetic dataset. Runs made by cvvar 0.0.0.9003 hold all R; runs made
## before it hold a single K-fold whatever R was, and with R > 1 cannot be scored: one run gives no sample variance
## for the correction.
.aux_of <- function(runs) {
  if (!is.null(runs$aux_runs)) return(as.integer(runs$aux_runs))
  if (runs$R == 1L) return(1L)
  if (identical(as.integer(runs$procedure_runs), as.integer(runs$R))) return(as.integer(runs$R))
  stop("These runs were made by cvvar ", if (is.null(runs$version$version)) "before 0.0.0.9003" else runs$version$version,
       ", which ran a single K-fold on each half-sample and synthetic dataset whatever `R` was. ",
       "The variance of the R = ", runs$R, " procedure cannot be scored from them: run haven_runs() again.", call. = FALSE)
}

## One row per line: the column, and the field of the line's details it holds. split_noise is the sample variance of
## the R runs on the full data, the split noise of one run; it is reported and enters nothing. null_runs: some run on
## the full data or on a half had a fold with constant held-out predictions. crit: the critical value applied to the
## standard error, and interval which one it is ("derived": .derived_critical(); "t": the t quantile at df);
## lower_t, upper_t: the interval at the t quantile; run_share: u = C / P, the share of the mean squared half
## difference that the run correction removes (0 with no correction). null_fit: some fold of the reported
## cross-validation had constant held-out predictions; lower_flagged, upper_flagged: the interval not issued for a
## flagged line whose interval is withheld (interval "withheld"), see .null_fit_line().
.LINE_COLS <- c(model = "model", metric = "metric", estimate = "estimate", variance = "V_haven", lower = "lower", upper = "upper",
                df = "df", scale = "scale", theta = "theta", exists = "exists", reason = "reason", null_runs = "null_runs",
                W = "W", kappa = "kappa_hat", split_noise = "N_hat", R = "R0", aux_runs = "aux_runs", coef_ratio = "coef_ratio", wm_z = "wm_z",
                crit = "crit", interval = "interval", lower_t = "lower_t", upper_t = "upper_t", run_share = "run_share",
                null_fit = "null_fit", lower_flagged = "lower_flagged", upper_flagged = "upper_flagged")
.lines_frame <- function(det) {
  cols <- lapply(.LINE_COLS, function(f) unlist(lapply(det, function(d) unname(d[[f]])), use.names = FALSE))
  structure(cols, names = names(.LINE_COLS), class = "data.frame", row.names = .set_row_names(length(det)))
}

## Working-model check: how far the observed estimate is from the full-run estimates of the working model's synthetic
## datasets, in units of their own standard deviation. If the working model describes the data, the observed estimate
## is nearly one more draw from that distribution (the mean of R runs against means of aux_runs runs, which vary a
## little more), and |z| > 3 happens about 0.3% of the time or less. NA with fewer than two synthetic estimates; Inf
## when they are all equal and the observed estimate is not.
.WM_CHECK_Z <- 3
.wm_check <- function(estimate, syn) {
  syn <- syn[is.finite(syn)]; mu <- if (length(syn)) mean(syn) else NA_real_; s <- if (length(syn) >= 2L) stats::sd(syn) else NA_real_
  z <- if (!is.finite(estimate) || !is.finite(s)) NA_real_ else if (s > 0) (estimate - mu) / s else if (estimate != mu) sign(estimate - mu) * Inf else 0
  list(z = z, synthetic_mean = mu, synthetic_sd = s, synthetic_n = length(syn), fired = isTRUE(abs(z) > .WM_CHECK_Z))
}
.wm_check_message <- function(det) {
  hit <- Filter(function(d) isTRUE(d$wm_check$fired), det)
  if (!length(hit)) return(NULL)
  one <- vapply(hit, function(d) sprintf("%s, %s: estimate %.4g, %s SDs from the synthetic datasets' runs (mean %.4g, SD %.3g)",
                                         d$model, d$metric, d$estimate, if (is.finite(d$wm_z)) sprintf("%.1f", d$wm_z) else "infinitely many", d$wm_check$synthetic_mean,
                                         d$wm_check$synthetic_sd), "")
  paste0("The working model does not reproduce these data, so the variance of ", if (length(hit) == 1L) "this line" else "these lines",
         " may be off:\n  ", paste(one, collapse = "\n  "))
}

## The paired ratio from complete triplets: full estimates Rs, half estimates H1, H2, and the corrections of the squares
## (cF for the full-size estimates, cB for the halves; none by default). It is the layer ratio with two blocks:
## src/score.cpp .ratio_jack(), with its jackknife and each dataset's contribution to log kappa-tilde.
.paired_ratio <- function(Rs, H1, H2, cF = numeric(0), cB = numeric(0)) .ratio_jack(Rs, cbind(H1, H2), cF, cB)

## The stored runs of one line (model l, metric m) as the scorer takes them, from the first Lr runs on each half and
## synthetic dataset, the first B sweeps and the first RQ synthetic datasets:
##   H, null, s2   B x 2: each half's estimate (the mean of its Lr runs), whether one of those runs was null, and the
##                 sample variance over the half's observations of their contributions averaged over those runs
##   Rs, S         each synthetic dataset's full-size estimate and its two halves' (RQ x 2), means of Lr runs
##   cc            the correction factor 1 / Lr - 1 / R (0 with one run, or when Lr = R)
##   cw, cF, cB    the corrections: cc times the sample variance of the Lr runs, averaged over the two halves of a sweep
##                 (cw), for a synthetic dataset's full-size runs (cF) and averaged over its two halves (cB); empty
##                 when cc = 0
##   C             B x 2 x h: each observation's contributions averaged over the Lr runs, when they are stored for the
##                 first B sweeps; else NULL, and the per-observation sums over all stored sweeps are used
.line_inputs <- function(runs, l, m, B, RQ, Lr, synthetic_only = FALSE) {
  sw <- runs$sweeps[[1]]; sy <- runs$synthetic; b <- seq_len(B); idx <- seq_len(RQ); Lg <- .aux_of(runs); R0 <- runs$R; h <- runs$h
  all_runs <- Lr == Lg; q <- seq_len(Lr)
  out <- list(cc = 0, cw = numeric(0), cF = numeric(0), cB = numeric(0), C = NULL)
  if (Lg == 1L) { out$Rs <- sy$full_est[idx, l, m]; out$S <- matrix(sy$half_est[idx, , l, m], RQ, 2L) }
  else {
    out$cc <- cc <- 1 / Lr - 1 / R0
    Fr <- matrix(sy$full_est_runs[idx, l, m, q], RQ, Lr); Hr <- array(sy$half_est_runs[idx, , l, m, q], c(RQ, 2L, Lr))
    out$Rs <- if (all_runs) sy$full_est[idx, l, m] else rowMeans(Fr)
    out$S <- if (all_runs) matrix(sy$half_est[idx, , l, m], RQ, 2L) else rowMeans(Hr, dims = 2L)
    if (cc != 0) { dS <- matrix(.row_var_cpp(matrix(Hr, 2L * RQ, Lr)), RQ, 2L); out$cF <- cc * .row_var_cpp(Fr); out$cB <- cc * (dS[, 1] + dS[, 2]) / 2 }
  }
  if (synthetic_only) return(out)
  if (Lg == 1L) {
    out$H <- matrix(sw$est[b, , l, m], B, 2L); out$null <- matrix(sw$null[b, , l, m], B, 2L); out$s2 <- matrix(sw$s2[b, , l, m], B, 2L)
    Ca <- sw[["contrib"]]; if (!is.null(Ca) && B <= dim(Ca)[1]) out$C <- array(Ca[b, , , l, m], c(B, 2L, h))
    return(out)
  }
  Er <- array(sw$est_runs[b, , l, m, q], c(B, 2L, Lr))
  out$H <- if (all_runs) matrix(sw$est[b, , l, m], B, 2L) else rowMeans(Er, dims = 2L)
  out$null <- rowSums(array(sw$n_null_runs[b, , l, m, q], c(B, 2L, Lr)) > 0L, dims = 2L) > 0L
  if (cc != 0) { dH <- matrix(.row_var_cpp(matrix(Er, 2L * B, Lr)), B, 2L); out$cw <- cc * (dH[, 1] + dH[, 2]) / 2 }
  ## contributions averaged over the runs used: the stored average over all the runs, or the average of the runs kept
  ## one by one
  Cr <- sw[["run_contrib"]]; Ca <- sw[["contrib"]]                    # exact names
  if (all_runs && !is.null(Ca)) { if (B <= dim(Ca)[1]) out$C <- array(Ca[b, , , l, m], c(B, 2L, h)) }
  else if (!is.null(Cr) && Lr <= dim(Cr)[1] && B <= dim(Cr)[2]) {
    A <- array(Cr[q, b, , , l, m], c(Lr, B, 2L, h)); S <- A[1, , , ]
    if (Lr > 1L) for (k in 2:Lr) S <- S + A[k, , , ]
    out$C <- array(S / Lr, c(B, 2L, h))
  }
  if (all_runs) out$s2 <- matrix(sw$s2[b, , l, m], B, 2L)
  else {
    if (is.null(out$C)) stop("Scoring at aux_runs = ", Lr, " of the ", Lg, " stored runs needs each run's contributions for the first ", B,
                             " sweeps; they are kept for the first ", .KEEP_RUNS, " runs of the first `keep_first` sweeps.", call. = FALSE)
    out$s2 <- matrix(.row_vfin(matrix(out$C, 2L * B, h)), B, 2L)
  }
  out
}

## One line at depth 2: src/score_line.cpp, from the line's stored runs, then the critical value (.critical_line()).
.score_line <- function(runs, l, m, B, RQ, alpha, Lr = .aux_of(runs), rule = TRUE) {
  des <- runs$design; sw <- runs$sweeps[[1]]; x <- .line_inputs(runs, l, m, B, RQ, Lr); useC <- !is.null(x$C)
  base <- list(model = l, metric = m, n = runs$n, h = runs$h, R0 = runs$R, aux_runs = Lr, B = B, RQ = RQ)
  sc <- .metric_scale(m, runs)
  d <- .score_line_cpp(base, runs$full$est[, l, m], runs$full$null[, l, m], as.numeric(runs$n_coef[[l]]), des$type == "loo",
                       as.integer(if (is.null(des$K)) 0L else des$K), x$H[, 1], x$H[, 2], x$null[, 1], x$null[, 2], x$s2[, 1], x$s2[, 2],
                       x$Rs, x$S[, 1], x$S[, 2], if (useC) as.numeric(x$C) else NULL, if (useC) runs$perms[[1]] else NULL,
                       if (useC) integer(0) else sw$obs_count[, l, m], if (useC) numeric(0) else sw$obs_sum[, l, m],
                       sc[[1]], sc[[2]], .metric_range(m, runs), alpha, x$cw, x$cF, x$cB)
  d$correction <- x$cc
  .critical_line(runs, m, d, x, alpha, rule, .interval_line)
}
## the R code of .score_line(), kept for checking
.score_line_r <- function(runs, l, m, B, RQ, alpha, Lr = .aux_of(runs), rule = TRUE) {
  if (is.null(runs$perms)) runs$perms <- list(.rrng_perms(task_seed(runs$seed, "split_perm"), runs$n, runs$B))
  n <- runs$n; h <- runs$h; R0 <- runs$R; des <- runs$design; x <- .line_inputs(runs, l, m, B, RQ, Lr)
  d <- list(model = l, metric = m, n = n, h = h, R0 = R0, aux_runs = Lr, B = B, RQ = RQ, exists = FALSE, reason = "", null_runs = NA,
            estimate = NA_real_, V_haven = NA_real_, lower = NA_real_, upper = NA_real_, df = NA_real_, scale = NA_character_,
            theta = NA_real_, W = NA_real_, kappa_hat = NA_real_, N_hat = NA_real_, coef_ratio = NA_real_)
  fail <- function(why) { d$reason <- why; d$correction <- x$cc; .critical_line(runs, m, d, x, alpha, rule, .interval_line_r) }
  corr <- x$cc != 0

  ## the procedure on the full data: the mean of its R0 runs. N_hat, their sample variance, estimates the split noise of
  ## one run; it is reported and enters nothing below.
  fe <- runs$full$est[, l, m]; fnull <- runs$full$null[, l, m]
  if (any(!is.finite(fe))) return(fail("the estimate is undefined on the full data"))
  d$estimate <- mean(fe); d$full_estimates <- fe
  d$N_hat <- if (R0 >= 2L) stats::var(fe) else 0
  d$null_runs <- any(fnull %in% TRUE) || any(x$null %in% TRUE)

  ## the ratio of coefficients to a half's training size, for an unpenalized regression
  nc <- runs$n_coef[[l]]; mh <- if (des$type == "loo") h - 1L else (des$K - 1L) * h / des$K
  if (is.finite(nc)) d$coef_ratio <- nc / mh

  ## half-sample statistic: per sweep half the squared difference of the halves' estimates less the correction of the
  ## two squares; the signed values are averaged as they are
  H1 <- x$H[, 1]; H2 <- x$H[, 2]
  if (is.finite(nc) && nc > mh) return(fail("the number of coefficients exceeds the training size of a half"))
  if (any(!is.finite(H1)) || any(!is.finite(H2))) return(fail("the estimate is undefined on some half"))
  w <- (H1 - H2)^2 / 2; if (corr) w <- w - x$cw
  W <- mean(w); d$W <- W; d$w <- w
  if (!(W > 0)) return(fail(if (corr) "the half-sample statistic W is not positive" else "W = 0: every half gives the same estimate"))

  ## the working model's ratio and its jackknife over whole synthetic datasets
  Rs <- x$Rs; S1 <- x$S[, 1]; S2 <- x$S[, 2]
  ok <- is.finite(Rs) & is.finite(S1) & is.finite(S2); if (corr) ok <- ok & is.finite(x$cF) & is.finite(x$cB)
  d$RQ_used <- sum(ok)
  if (sum(ok) < 3L) return(fail("fewer than three synthetic datasets have all three runs defined"))
  pr <- .paired_ratio(Rs[ok], S1[ok], S2[ok], if (corr) x$cF[ok] else numeric(0), if (corr) x$cB[ok] else numeric(0))
  khat <- pr$khat_raw
  d$kappa_tilde <- pr$kt; d$kappa_jack <- khat; d$rho <- pr$rho; d$zeta <- pr$zeta; d$A <- pr$A; d$D <- pr$D
  if (!(pr$A > 0) || !(pr$D > 0) || !is.finite(pr$kt) || pr$kt <= 0)
    return(fail(if (corr) "the working model's variance is not positive at some size" else "the working model's variance is zero at some size"))
  jack <- is.finite(khat) && khat > 0
  d$kappa_hat <- if (jack) khat else pr$kt; d$kappa_jackknifed <- jack
  d$sigma2_kappa <- stats::var(pr$e)

  ## the variance of the reported estimate: the half-sample statistic and the ratio are those of the procedure as run
  d$V_haven <- W * d$kappa_hat
  d$hs <- W * h / n                                                # the fixed h/n scaling, for comparison
  d$exists <- TRUE

  d <- .df_line(runs, l, m, d, B, w, W, x)
  d <- .interval_line_r(runs, m, d, x$H, x$s2, W, FALSE, alpha)
  d$correction <- x$cc
  .critical_line(runs, m, d, x, alpha, rule, .interval_line_r)
}

## The derived critical value (O'Connell and Speiser, 2026), one rule for direct and Cross-run HAVEN. B sweeps, L runs on
## each half, so the mean squared half difference P has B terms and the run correction C has m = 2 B (L - 1) degrees
## of freedom. With a = t_{B, 1 - alpha/2}^2,
##     psi(u) = a + b u + c u^2,   b = -a (B - 1) / (B + a),   c = a (B - 1) (m + B - 1) {B + a (B - 2)} / {2 (m + 2) (B + a)^3},
##     c1 = 1/4 + a (B + 1) / {4 (B + a)},
## and the squared radius is kappa-hat P psi(u) {1 + c1 s2}, u = C / P, s2 the sum of the Monte Carlo term of the ratio
## and the sampling term. psi makes the coverage free of the split-noise share to second order in it. The factor
## 1 + c1 s2 answers for the errors of the ratio and of the all-sweep statistic. For an independent multiplier error
## of mean one and relative variance v, the exact squared critical value at u = 0 is a {1 + c1 v + c2 v^2 + ...}: c1 is
## the same whatever the law of the error; c2 depends on the law (at B = 100 and 95%, about 0.01 for a lognormal error
## and about 1.08 for a gamma error), and is not carried here. The sweep uncertainty is in a = t_B^2 and so is not part
## of s2. Returned: the pieces, and `crit`, the critical value on sqrt(W kappa-hat), W = P - C:
## sqrt[psi(u) (1 + c1 s2) / (1 - u)]. With all R runs on each half (direct HAVEN) nothing is corrected: u = 0,
## psi = a, and crit = t_B sqrt(1 + c1 s2). At u = 0 and s2 = 0 it is the t quantile at B.
.derived_critical <- function(B, L, u, s2, alpha = 0.05) {
  m <- 2 * B * (L - 1); a <- stats::qt(1 - alpha / 2, B)^2
  b <- -a * (B - 1) / (B + a)
  c2 <- a * (B - 1) * (m + B - 1) * (B + a * (B - 2)) / (2 * (m + 2) * (B + a)^3)
  c1 <- 1 / 4 + a * (B + 1) / (4 * (B + a))
  psi <- a + b * u + c2 * u^2; fac <- 1 + c1 * s2
  list(a = a, b = b, c = c2, c1 = c1, psi = psi, factor = fac, crit = sqrt(psi * fac / (1 - u)))
}

## The critical value of a scored line and the interval it gives. Every line gets crit, interval, lower_t, upper_t
## and run_share (NA when the line has no variance). The line arrives with the interval at the t quantile of its
## working degrees of freedom, which is kept as lower_t and upper_t. With `rule`, the interval is formed again at the
## derived critical value, on the same scale, by `interval_fun` (.interval_line() or its R code): with corrected
## squares (fewer runs on each half than R) at the share u = C / P that the correction removes, and with all R runs
## on each half (nothing corrected) at u = 0.
.critical_line <- function(runs, m, d, x, alpha, rule, interval_fun) {
  d$crit <- NA_real_; d$interval <- NA_character_; d$lower_t <- NA_real_; d$upper_t <- NA_real_; d$run_share <- NA_real_
  if (!isTRUE(d$exists)) return(d)
  d$crit <- d$t; d$interval <- "t"; d$lower_t <- d$lower; d$upper_t <- d$upper
  C <- if (x$cc == 0) 0 else mean(x$cw); P <- d$W + C; u <- C / P; tt <- d$df_terms
  cr <- .derived_critical(d$B, d$aux_runs, u, tt[["monte_carlo_kappa"]] + tt[["sampling_W"]], alpha)
  d$run_share <- u
  d$critical <- c(list(P = P, C = C, u = u, s2_K = tt[["monte_carlo_kappa"]], s2_W = tt[["sampling_W"]]), cr)
  if (!rule || !is.finite(cr$crit)) return(d)
  e <- interval_fun(runs, m, d, x$H, x$s2, d$W, FALSE, alpha, crit = cr$crit)
  d$lower <- e$lower; d$upper <- e$upper; d$crit <- cr$crit; d$interval <- "derived"
  d
}

## Degrees of freedom: 2 / s2, with s2 the relative variance of the variance estimate: the Monte Carlo error of W (from
## the signed sweep values) and of the ratio, and the sampling term.
.df_line <- function(runs, l, m, d, B, w, W, x) {
  n <- runs$n; sw <- runs$sweeps[[1]]
  ## each observation's held-out contribution averaged over the runs used and over the halves that contained it
  lbar <- if (!is.null(x$C)) { d$lbar_from <- "first B sweeps"; .lbar_cpp(as.numeric(x$C), runs$perms[[1]], as.integer(B), as.integer(runs$h), as.integer(n)) }
          else { cnt <- sw$obs_count[, l, m]; d$lbar_from <- "all stored sweeps"; ifelse(cnt > 0, sw$obs_sum[, l, m] / cnt, NA_real_) }
  kurtH <- .kurt5(lbar)
  t_w <- stats::var(w) / (B * W^2)
  t_k <- d$sigma2_kappa / d$RQ_used
  t_s <- max((kurtH - (n - 3) / (n - 1)) / n, 2 / n, na.rm = TRUE)
  s2 <- t_w + t_k + t_s
  d$df_terms <- c(monte_carlo_W = t_w, monte_carlo_kappa = t_k, sampling_W = t_s, s2 = s2, kurt_H = kurtH)
  d$lbar <- lbar
  d$df <- max(1, 2 / s2)
  d
}

## HS, the half-sample comparator of the paper: (h / n) W in place of W kappa-hat, with HAVEN's degrees of freedom
## and interval. Its degrees of freedom keep the split variance of W and the sampling term and drop the
## synthetic-ratio term, which HS does not use. From a line HAVEN scored (`d`, one element of `details`) and the runs
## it was scored from. NULL for a line HAVEN could not score.
.hs_line <- function(runs, d, alpha = 0.05) {
  if (is.null(d$df_terms) || !isTRUE(d$exists)) return(NULL)
  l <- d$model; m <- d$metric; n <- d$n; B <- d$B; W <- d$W; tt <- d$df_terms
  V <- W * d$h / n
  s2 <- stats::var(d$w) / (B * W^2) + tt[["sampling_W"]]
  e <- list(estimate = d$estimate, V_haven = V, df = max(1, 2 / s2))
  x <- .line_inputs(runs, l, m, B, 1L, d$aux_runs)
  e <- .interval_line(runs, m, e, x$H, x$s2, W, FALSE, alpha)
  list(variance = V, df = e$df, lower = e$lower, upper = e$upper, scale = e$scale, theta = e$theta)
}

## sample kurtosis with divisor n, NA with fewer than five values
.kurt5 <- function(x) { x <- x[is.finite(x)]; if (length(x) < 5L) return(NA_real_); m <- mean(x); s2 <- mean((x - m)^2); if (s2 <= 0) NA_real_ else mean((x - m)^4) / s2^2 }

## metric ranges for the ends of the interval on the transformed scale
.metric_range <- function(m, runs = NULL) {
  if (!is.null(runs$metric_range[[m]])) return(runs$metric_range[[m]])
  d <- .METRIC_TABLE[[m]]; if (!is.null(d)) d$range else c(-Inf, Inf)
}
## where the power scale of the interval measures from: u = sign * (value - at)
.metric_scale <- function(m, runs = NULL) {
  if (!is.null(runs$metric_scale[[m]])) return(runs$metric_scale[[m]])
  d <- .METRIC_TABLE[[m]]; if (!is.null(d)) d$scale else c(at = 0, sign = 1)
}
## The ends of an interval are clipped to the metric's range (Nate, December 8): the true value lies in the range,
## so coverage cannot change.
.clip_interval <- function(d, rng) { d$lower <- max(d$lower, rng[1]); d$upper <- min(d$upper, rng[2]); d }

## Interval: the power scale at theta-hat, raw Wald when the scale is undefined (src/score_line.cpp). H, s2h: B x 2,
## each half's estimate and the sample variance of its observations' contributions (.line_inputs()). The critical
## value is the t quantile at the line's degrees of freedom, or `crit` when it is given.
.interval_line <- function(runs, m, d, H, s2h, W, any_null, alpha, crit = NA_real_) {
  sc <- .metric_scale(m, runs)
  iv <- .interval_cpp(d$estimate, d$V_haven, d$df, H[, 1], H[, 2], s2h[, 1], s2h[, 2], as.integer(runs$h), W, sc[[1]], sc[[2]],
                      .metric_range(m, runs), any_null, alpha, crit)
  for (f in names(iv)) d[[f]] <- iv[[f]]
  d
}
## the R code of .interval_line(), kept for checking
.interval_line_r <- function(runs, m, d, H, s2h, W, any_null, alpha, crit = NA_real_) {
  nu <- d$df; tq <- if (is.na(crit)) stats::qt(1 - alpha / 2, nu) else crit; V <- d$V_haven; Rh <- d$estimate; h <- runs$h
  d$t <- tq
  H1 <- H[, 1]; H2 <- H[, 2]; s1 <- s2h[, 1]; s2 <- s2h[, 2]
  Chat <- mean((H1 - H2) / 2 * (s1 - s2) / h); sbar <- mean(c(s1, s2))
  sc <- .metric_scale(m, runs); at <- sc[[1]]; sg <- sc[[2]]       # R^2: the scale applies to 1 - R^2
  u <- sg * (Rh - at); Cu <- sg * Chat
  th <- u * Cu / (2 * W * sbar / h)
  d$C_hat <- Chat; d$theta_hat <- th
  rng <- .metric_range(m, runs); urng <- sort(sg * (rng - at))
  if (any_null || !is.finite(th) || !(u > 0) || !is.finite(V)) {
    d$scale <- if (any_null) "raw (null run)" else "raw (scale undefined)"; d$theta <- 0
    d$lower <- Rh - tq * sqrt(V); d$upper <- Rh + tq * sqrt(V)
    return(.clip_interval(d, rng))
  }
  g <- function(x) if (abs(1 - th) < 1e-12) log(x) else (x^(1 - th) - 1) / (1 - th)
  ## inverse; an end outside the range of g_theta goes to the edge of the metric's range:
  ## below the range when theta < 1 (lower edge), above it when theta > 1 (upper edge)
  ginv <- function(v) {
    if (abs(1 - th) < 1e-12) return(exp(v))
    z <- 1 + (1 - th) * v
    if (z <= 0) return(if (th < 1) urng[1] else urng[2])
    z^(1 / (1 - th))
  }
  half <- tq * u^(-th) * sqrt(V)
  lo <- ginv(g(u) - half); hi <- ginv(g(u) + half)
  d$scale <- "theta"; d$theta <- th
  ends <- sort(at + sg * c(lo, hi)); d$lower <- ends[1]; d$upper <- ends[2]
  .clip_interval(d, rng)
}

#' @export
print.haven_score <- function(x, ...) {
  L <- x$lines
  for (i in seq_len(nrow(L))) {
    r <- L[i, ]
    if (!r$exists) { cat(sprintf("%s, %s: %sno interval (%s)\n", r$model, r$metric, if (is.finite(r$estimate)) sprintf("%.5g, ", r$estimate) else "", r$reason)); next }
    if (identical(r$interval, "withheld")) { cat(sprintf("%s, %s: %.5g, SE %.4g, no interval: null fit in the reported cross-validation\n", r$model, r$metric, r$estimate, sqrt(r$variance))); next }
    cat(sprintf("%s, %s: %.5g, SE %.4g, %g%% interval [%.5g, %.5g], %s, scale %s%s\n", r$model, r$metric, r$estimate, sqrt(r$variance),
                100 * (1 - x$alpha), r$lower, r$upper,
                if (identical(r$interval, "derived")) sprintf("critical value %.3f", r$crit) else sprintf("t quantile at df %.1f", r$df),
                r$scale, if (isTRUE(r$null_fit)) ", null fit" else if (isTRUE(r$null_runs)) ", null runs" else ""))
  }
  invisible(x)
}
