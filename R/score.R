## Scoring: every statistic from the stored runs, no fits ----------------------
##
## The definitions are those of O'Connell and Speiser, 2026: the half-sample statistic and its
## split types, the paired ratio and its jackknife, the split noise and the
## variance of the reported estimate, the two-regime variance with its null-rate
## step, the degrees of freedom, the scale and the interval.

#' Compute HAVEN from stored runs
#'
#' @param runs The output of [haven_runs()].
#' @param B,RQ Number of half-sample splits and of synthetic datasets to use
#'   (the first so many). All stored by default.
#' @param alpha One minus the level of the interval.
#' @param depth 2 for the half-sample estimator; 4 for the depth-4
#'   extrapolation (needs two stored lower layers). A line
#'   with a null run, on the full data or on a half, is scored at depth 2 with
#'   the regime treatment and degrees of freedom depth 2 gives it, and its
#'   details say "line has null runs: scored at depth 2".
#' @param check Score the check of depth two from a second layer (lines
#'   without null runs).
#' @param S Sweeps to use at each lower layer (the first so many).
#' @return An object of class `haven_score`: `lines`, one row per model and
#'   metric, and `details`, every piece of every line.
#' @export
haven_score <- function(runs, B = NULL, RQ = NULL, alpha = 0.05, depth = 2L, check = FALSE, S = NULL) {
  if (!inherits(runs, "haven_runs")) stop("`runs` must come from haven_runs().", call. = FALSE)
  B <- if (is.null(B)) runs$B else min(as.integer(B), runs$sweeps[[1]]$sweeps)
  RQ <- if (is.null(RQ)) runs$RQ else min(as.integer(RQ), runs$RQ)
  ## the half-sample permutations are not stored with the runs (B x n integers, most of a stored run at large B);
  ## they are drawn again from the seed, the same draws haven_runs() made
  if (is.null(runs$perms)) runs$perms <- list(.rrng_perms(task_seed(runs$seed, "split_perm"), runs$n, runs$B))
  det <- list()
  for (l in runs$models) for (m in runs$metrics) {
    d <- .score_line(runs, l, m, B, RQ, alpha)
    if (depth >= 4L || check) d <- .score_depth(runs, l, m, d, B, RQ, S, depth, check, alpha)
    d$wm_check <- .wm_check(d$estimate, runs$synthetic$full_est[seq_len(RQ), l, m])
    d$wm_z <- d$wm_check$z
    det[[paste(l, m, sep = "_")]] <- d
  }
  structure(list(lines = .lines_frame(det), details = det, budget = list(B = B, RQ = RQ, S = S), alpha = alpha, depth = depth),
            class = "haven_score")
}

## One row per line: the column, and the field of the line's details it holds.
.LINE_COLS <- c(model = "model", metric = "metric", estimate = "estimate", variance = "V_haven", lower = "lower", upper = "upper",
                df = "df", scale = "scale", theta = "theta", regimes = "regimes", exists = "exists", withheld = "withheld", reason = "reason",
                W = "W", kappa = "kappa_hat", V_one = "V_one", split_noise = "N_hat", R = "R0", coef_ratio = "coef_ratio", wm_z = "wm_z")
.lines_frame <- function(det) {
  cols <- lapply(.LINE_COLS, function(f) unlist(lapply(det, function(d) unname(d[[f]])), use.names = FALSE))
  structure(cols, names = names(.LINE_COLS), class = "data.frame", row.names = .set_row_names(length(det)))
}

## Working-model check: how far the observed estimate is from the full-run estimates of the working model's synthetic
## datasets, in units of their own standard deviation. If the working model describes the data, the observed estimate
## is one more draw from that distribution (a mean of R0 runs, so a little less variable than one synthetic run), and
## |z| > 3 happens about 0.3% of the time or less. NA with fewer than two synthetic estimates; Inf when they are all
## equal and the observed estimate is not.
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

.kurt_moment <- function(x) { x <- x[is.finite(x)]; if (length(x) < 2L) return(NA_real_); mu <- mean(x); m2 <- mean((x - mu)^2); if (m2 <= 0) NA_real_ else mean((x - mu)^4) / m2^2 }

## The paired ratio (3.1) from complete triplets: full estimates Rs, half estimates H1, H2.
## The paired ratio (3.1) is the layer ratio with two blocks: src/score.cpp .ratio_jack(), with its jackknife
## and each dataset's contribution to log kappa-tilde over the common denominator.
.paired_ratio <- function(Rs, H1, H2) .ratio_jack(Rs, cbind(H1, H2))

## One line at depth 2: src/score_line.cpp, from the line's stored runs.
.score_line <- function(runs, l, m, B, RQ, alpha) {
  des <- runs$design; sw <- runs$sweeps[[1]]; sy <- runs$synthetic; idx <- seq_len(RQ); b <- seq_len(B)
  base <- list(model = l, metric = m, n = runs$n, h = runs$h, R0 = runs$R, B = B, RQ = RQ)
  H <- sw$est[b, , l, m, drop = FALSE]; om <- sw$null[b, , l, m, drop = FALSE]; s2h <- sw$s2[b, , l, m, drop = FALSE]
  useC <- !is.null(sw$contrib) && B <= dim(sw$contrib)[1]
  sc <- .metric_scale(m, runs)
  .withhold_line(.score_line_cpp(base, runs$full$est[, l, m], runs$full$null[, l, m], as.numeric(runs$n_coef[[l]]), des$type == "loo",
                  as.integer(if (is.null(des$K)) 0L else des$K), H[, 1, 1, 1], H[, 2, 1, 1], om[, 1, 1, 1], om[, 2, 1, 1],
                  s2h[, 1, 1, 1], s2h[, 2, 1, 1], sy$full_est[idx, l, m], sy$half_est[idx, 1, l, m], sy$half_est[idx, 2, l, m],
                  sy$full_null[idx, l, m], sy$half_null[idx, 1, l, m], sy$half_null[idx, 2, l, m],
                  if (useC) as.numeric(sw$contrib[b, , , l, m, drop = FALSE]) else NULL, if (useC) runs$perms[[1]] else NULL,
                  if (useC) integer(0) else sw$obs_count[, l, m], if (useC) numeric(0) else sw$obs_sum[, l, m],
                  as.numeric(runs$full$contrib[, , l, m, drop = FALSE]), sc[[1]], sc[[2]], .metric_range(m, runs), alpha))
}
## the R code of .score_line(), kept for checking
.score_line_r <- function(runs, l, m, B, RQ, alpha) {
  n <- runs$n; h <- runs$h; R0 <- runs$R; des <- runs$design
  d <- list(model = l, metric = m, n = n, h = h, R0 = R0, B = B, RQ = RQ, exists = FALSE, withheld = FALSE, reason = "", regimes = NA_character_,
            estimate = NA_real_, V_haven = NA_real_, V_one = NA_real_, lower = NA_real_, upper = NA_real_, df = NA_real_, scale = NA_character_,
            theta = NA_real_, W = NA_real_, kappa_hat = NA_real_, N_hat = NA_real_, coef_ratio = NA_real_)
  fail <- function(why) { d$reason <- why; d }

  ## full runs (Algorithm 1, step 1)
  fe <- runs$full$est[, l, m]; fnull <- runs$full$null[, l, m]
  if (any(!is.finite(fe))) return(fail("the estimate is undefined on the full data"))
  d$estimate <- mean(fe); d$full_estimates <- fe
  d$N_hat <- if (R0 >= 2L) stats::var(fe) else 0

  ## the ratio of coefficients to a half's training size, for an unpenalized regression
  nc <- runs$n_coef[[l]]; mh <- if (des$type == "loo") h - 1L else (des$K - 1L) * h / des$K
  if (is.finite(nc)) d$coef_ratio <- nc / mh

  ## half-sample statistic (2.2) and split types (5.1)
  sw <- runs$sweeps[[1]]
  H <- sw$est[seq_len(B), , l, m, drop = FALSE]; H1 <- H[, 1, 1, 1]; H2 <- H[, 2, 1, 1]
  om <- sw$null[seq_len(B), , l, m, drop = FALSE]; o1 <- om[, 1, 1, 1]; o2 <- om[, 2, 1, 1]
  if (is.finite(nc) && nc > mh) return(fail("the number of coefficients exceeds the training size of a half"))
  if (any(!is.finite(H1)) || any(!is.finite(H2))) return(fail("the estimate is undefined on some half"))
  w <- (H1 - H2)^2 / 2; W <- mean(w); d$W <- W; d$w <- w
  if (!(W > 0)) return(fail("W = 0: every half gives the same estimate"))

  ## paired ratio and its jackknife over whole triplets (3.1)
  sy <- runs$synthetic; idx <- seq_len(RQ)
  Rs <- sy$full_est[idx, l, m]; S1 <- sy$half_est[idx, 1, l, m]; S2 <- sy$half_est[idx, 2, l, m]
  ok <- is.finite(Rs) & is.finite(S1) & is.finite(S2)
  d$RQ_used <- sum(ok)
  if (sum(ok) < 3L) return(fail("fewer than three synthetic datasets have all three runs defined"))
  Rs <- Rs[ok]; S1 <- S1[ok]; S2 <- S2[ok]; nq <- length(Rs)
  pr <- .paired_ratio(Rs, S1, S2)
  if (!is.finite(pr$kt) || pr$kt <= 0) return(fail("the working model's variance is zero at some size"))
  khat <- pr$khat_raw
  d$kappa_tilde <- pr$kt; d$kappa_jack <- khat; d$rho <- pr$rho; d$zeta <- pr$zeta
  d$kappa_hat <- if (is.finite(khat) && khat > 0) khat else pr$kt
  d$sigma2_kappa <- stats::var(pr$e)

  ## two regimes (5.2, with the null-rate step of Section 5a), or one
  two <- .two_regime(runs, l, m, B, RQ, H1, H2, o1, o2, w, ok)
  d$two_regime <- two
  if (isTRUE(two$applies)) { d$regimes <- "two"; d$V_one <- two$V } else { d$regimes <- "one"; d$V_one <- W * d$kappa_hat }

  ## the variance of the reported estimate (3.1)
  Nh <- d$N_hat; Vh <- max(d$V_one - Nh, 0) + Nh / R0; d$V_haven <- Vh
  d$hs <- max(W * h / n - Nh, 0) + Nh / R0                         # the fixed h/n scaling, for comparison
  d$exists <- TRUE

  ## degrees of freedom (6.3)
  d <- .df_line(runs, l, m, d, B, w, W)
  ## interval (6.4, 6.5)
  any_null <- any(fnull %in% TRUE) || any(c(o1, o2) %in% TRUE)
  d <- .interval_line_r(runs, l, m, d, B, H1, H2, W, any_null, alpha)
  .withhold_line(d)
}

## A line whose variance needs a regime with too few runs in the working model is withheld; a line whose variance is
## still undefined (NaN) is a computational failure. Both keep the estimate and their details; neither has a variance,
## interval or degrees of freedom. The withheld one keeps df_terms, so HS can still be scored.
.withhold_line <- function(d) {
  if (is.null(d$withheld)) d$withheld <- FALSE
  if (!isTRUE(d$exists)) return(d)
  wh <- isTRUE(d$two_regime$applies) && isTRUE(d$two_regime$insufficient)
  bad <- !wh && (is.na(d$V_haven) || is.na(d$lower) || is.na(d$upper) || is.na(d$df))
  if (!wh && !bad) return(d)
  d[c("V_haven", "lower", "upper", "df")] <- list(NA_real_, NA_real_, NA_real_, NA_real_)
  d$exists <- FALSE; d$withheld <- wh; d$reason <- if (wh) .WITHHELD_REASON else .FAILED_REASON
  d
}

## A regime's ratio kappa_j divides by the variance of the working model's half-sample runs of that regime. From M runs
## that variance is a chi-square with M - 1 degrees of freedom over M - 1 (normal runs), whose reciprocal has a finite
## variance only when M - 1 > 4. A line whose variance needs a regime with fewer than .MIN_REGIME_RUNS such runs is
## withheld: the estimate is reported, its variance, interval and degrees of freedom are not.
.MIN_REGIME_RUNS <- 6L
.WITHHELD_REASON <- paste0("Insufficient information to estimate the variance reliably: a regime that contributes to the full-sample variance ",
                           "has fewer than 6 half-sample runs in the working model's synthetic datasets, too few to estimate its ratio")
.FAILED_REASON <- "undefined: a regime's variance is not identified and its ratio is 0/0 (computational failure)"

## The two-regime variance (5.2) with the step of Section 5a.
.two_regime <- function(runs, l, m, B, RQ, H1, H2, o1, o2, w, ok) {
  out <- list(applies = FALSE, why = "")
  if (anyNA(o1) || anyNA(o2)) { out$why <- "null flags missing"; return(out) }
  lam_h <- mean(c(o1, o2))
  t00 <- !o1 & !o2; t11 <- o1 & o2; t01 <- xor(o1, o2)
  p00 <- mean(t00); p11 <- mean(t11); p01 <- mean(t01)
  out[c("p00", "p11", "p01", "lambda_h")] <- list(p00, p11, p01, lam_h)
  if (lam_h == 0) { out$why <- "no null half run"; return(out) }
  if (p01 == 0) { out$why <- "no mixed split"; return(out) }
  sy <- runs$synthetic; idx <- seq_len(RQ)[ok]
  fn <- sy$full_null[seq_len(RQ), l, m][ok]; hn1 <- sy$half_null[seq_len(RQ), 1, l, m][ok]; hn2 <- sy$half_null[seq_len(RQ), 2, l, m][ok]
  Rs <- sy$full_est[seq_len(RQ), l, m][ok]; S1 <- sy$half_est[seq_len(RQ), 1, l, m][ok]; S2 <- sy$half_est[seq_len(RQ), 2, l, m][ok]
  hn <- c(hn1, hn2); hs <- c(S1, S2)
  cnt <- c(full_null = sum(fn), full_fit = sum(!fn), half_null = sum(hn), half_fit = sum(!hn))
  out$synthetic_counts <- cnt
  if (any(cnt < 2L)) { out$why <- "the working model has fewer than two runs of a regime at some size"; return(out) }
  He <- c(H1, H2); Ho <- c(o1, o2)
  Rb0 <- mean(He[!Ho]); Rb1 <- mean(He[Ho])
  if (!(Rb0 != Rb1)) { out$why <- "fitted and null half estimates have the same mean"; return(out) }
  W00 <- mean(w * t00); W11 <- mean(w * t11); W01 <- mean(w * t01)
  V0 <- if (p00 > 0) W00 / p00 else NA_real_; V1 <- if (p11 > 0) W11 / p11 else NA_real_; Sh <- 2 * W01 / p01
  sg <- sign(Rb0 - Rb1)
  ## within-regime ratios, jackknifed over triplets when each size has three runs of the regime
  kap <- function(j) .regime_kappa_cpp(Rs, hs, if (j == 0) !fn else fn, if (j == 0) !hn else hn)
  k0 <- kap(0); k1 <- kap(1)
  gQn <- mean(Rs[!fn]) - mean(Rs[fn]); gQh <- mean(hs[!hn]) - mean(hs[hn])
  lQn <- mean(fn); lQh <- mean(hn); sQ <- stats::qnorm(lQn) - stats::qnorm(lQh)
  st <- .null_rate_step(p01, p11, sQ, split_two_fitted = p00 > 0)
  ## a regime whose observed variance is identified and zero, and whose runs in the working model have no variance at
  ## either size, contributes nothing (its ratio would be 0/0)
  syn_var <- c(n0 = stats::var(Rs[!fn]), n1 = stats::var(Rs[fn]), h0 = stats::var(hs[!hn]), h1 = stats::var(hs[hn]))
  z0 <- isTRUE(p00 > 0) && isTRUE(V0 == 0) && isTRUE(syn_var[["n0"]] == 0) && isTRUE(syn_var[["h0"]] == 0)
  z1 <- isTRUE(p11 > 0) && isTRUE(V1 == 0) && isTRUE(syn_var[["n1"]] == 0) && isTRUE(syn_var[["h1"]] == 0)
  ## the regimes the variance needs, and whether each has enough half-sample runs in the working model
  need <- c(fitted = (1 - st$lambda_n) > 0, null = st$lambda_n > 0)
  short <- need & !c(fitted = z0, null = z1) & c(fitted = cnt[["half_fit"]], null = cnt[["half_null"]]) < .MIN_REGIME_RUNS
  out$regime_counts <- c(B_00 = round(p00 * B), B_11 = round(p11 * B), B_01 = round(p01 * B), M_h0 = cnt[["half_fit"]], M_h1 = cnt[["half_null"]],
                         M_n0 = cnt[["full_fit"]], M_n1 = cnt[["full_null"]])
  out$synthetic_regime_variance <- syn_var; out$structurally_zero <- c(fitted = z0, null = z1); out$short_regimes <- short
  out$insufficient <- any(short)
  Vfun <- function(v0, v1, g2) {                                  # the variance at n for pieces at h
    gn <- sg * sqrt(max(g2, 0)) + gQn - gQh
    A <- c(if (z0) 0 else k0[1] * v0, if (z1) 0 else k1[1] * v1, gn^2)
    list(V = (1 - st$lambda_n) * A[1] + st$lambda_n * A[2] + st$w_n * A[3], A = A, gamma_n = gn)
  }
  ## pieces identified only through their sum: largest value over the identified set
  ident <- if (p00 > 0 && p11 > 0) "all" else if (p00 == 0 && p11 > 0) "V0+gamma2" else if (p11 == 0 && p00 > 0) "V1+gamma2" else "S only"
  best <- switch(ident,
    all = { g2 <- max(Sh - V0 - V1, 0); c(V0, V1, g2) },
    `V0+gamma2` = { T <- Sh - V1; .argmax_split(function(g) Vfun(max(T - g, 0), V1, g)$V, max(T, 0), function(g) c(max(T - g, 0), V1, g)) },
    `V1+gamma2` = { T <- Sh - V0; .argmax_split(function(g) Vfun(V0, max(T - g, 0), g)$V, max(T, 0), function(g) c(V0, max(T - g, 0), g)) },
    `S only` = { T <- max(Sh, 0)
      a <- .argmax_split(function(g) Vfun(T - g, 0, g)$V, T, function(g) c(T - g, 0, g))
      b <- .argmax_split(function(g) Vfun(0, T - g, g)$V, T, function(g) c(0, T - g, g))
      if (Vfun(a[1], a[2], a[3])$V >= Vfun(b[1], b[2], b[3])$V) a else b })
  fin <- Vfun(best[1], best[2], best[3])
  utils::modifyList(out, list(applies = TRUE, identified = ident, V0 = V0, V1 = V1, S = Sh, gamma_h = sg * sqrt(max(best[3], 0)), pieces_used = best,
              Rbar_fit = Rb0, Rbar_null = Rb1, kappa0 = k0[1], kappa0_plain = k0[2], kappa0_jackknifed = k0[3] == 1,
              kappa1 = k1[1], kappa1_plain = k1[2], kappa1_jackknifed = k1[3] == 1,
              gamma_Q_n = gQn, gamma_Q_h = gQh, lambda_Q_n = lQn, lambda_Q_h = lQh, step = st, A = fin$A, gamma_n = fin$gamma_n, V = fin$V))
}

## Maximize f over g in [0, T]: f is the sum of a linear function and a term in
## sqrt(g), so it has at most one interior stationary point.
.argmax_split <- function(f, T, pieces) {
  if (!(T > 0)) return(pieces(0))
  cand <- c(0, T, stats::optimize(f, c(0, T), maximum = TRUE, tol = 1e-12 * max(T, 1e-300))$maximum)
  v <- vapply(cand, f, 0)
  pieces(cand[which.max(v)])
}

## Degrees of freedom (6.3): ŝ², the two-regime terms, and ŝ²_HAVEN.
.df_line <- function(runs, l, m, d, B, w, W) {
  n <- runs$n; R0 <- runs$R; sw <- runs$sweeps[[1]]
  ## each observation's held-out contribution averaged over the half runs that contained it
  lbar <- if (!is.null(sw$contrib) && B <= dim(sw$contrib)[1]) {
    C <- sw$contrib[seq_len(B), , , l, m, drop = FALSE]
    d$lbar_from <- "first B sweeps"; .lbar_cpp(as.numeric(C), runs$perms[[1]], as.integer(B), as.integer(runs$h), as.integer(n))
  } else {
    cnt <- sw$obs_count[, l, m]; d$lbar_from <- "all stored sweeps"; ifelse(cnt > 0, sw$obs_sum[, l, m] / cnt, NA_real_)
  }
  kurtH <- .kurt5(lbar)
  t_w <- stats::var(w) / (B * W^2)
  t_k <- d$sigma2_kappa / d$RQ_used
  t_s <- max((kurtH - (n - 3) / (n - 1)) / n, 2 / n, na.rm = TRUE)
  s2 <- t_w + t_k + t_s
  nr <- c(sampling = 0, monte_carlo = 0)
  if (identical(d$regimes, "two")) { tw <- d$two_regime; nr <- .null_rate_df_terms(tw$step, tw$A, tw$V, tw$p01, tw$p11, B); s2 <- s2 + sum(nr) }
  ## split noise (6.3, eq. df_haven)
  Vh <- d$V_haven; Nh <- d$N_hat; a <- d$V_one / Vh; bb <- (1 - 1 / R0) * Nh / Vh
  vN <- 0; c_hat <- 0; v_g <- 0
  if (R0 >= 2L && Nh > 0) {
    fe <- runs$full$est[, l, m]; C <- runs$full$contrib[, , l, m, drop = FALSE]
    Cs <- matrix(C, R0, n); Cs <- Cs - rowMeans(Cs) + fe                 # contributions shifted to average to the run's estimate
    gfun <- function(rr) .gfun_cpp(Cs, fe, as.integer(rr))
    g <- gfun(seq_len(R0))
    vN <- Nh^2 / R0 * (.kurt_moment(fe) - (R0 - 3) / (R0 - 1))
    u <- (lbar - mean(lbar, na.rm = TRUE))^2; u <- u / mean(u, na.rm = TRUE) - 1
    c_hat <- mean(u * g / Nh, na.rm = TRUE)
    hA <- seq_len(R0 %/% 2L); hB <- setdiff(seq_len(R0), hA)
    if (length(hA) >= 2L && length(hB) >= 2L) {
      gA <- gfun(hA); gB <- gfun(hB); NA_ <- stats::var(fe[hA]); NB_ <- stats::var(fe[hB])
      v_g <- mean((gA - NA_) * (gB - NB_)) / Nh^2
    } else v_g <- NA_real_
    d$g <- g
  }
  s2W <- t_s
  s2H <- if (R0 >= 2L && Nh > 0) a^2 * (s2 - s2W) + bb^2 * vN / Nh^2 + max(a^2 * s2W + (bb^2 * (if (is.finite(v_g)) v_g else 0) - 2 * a * bb * c_hat) / n, 0) else s2
  d$df_terms <- c(monte_carlo_W = t_w, monte_carlo_kappa = t_k, sampling_W = t_s, null_rate_sampling = nr[["sampling"]], null_rate_monte_carlo = nr[["monte_carlo"]],
                  s2 = s2, a = a, b = bb, v_N = vN, c_hat = c_hat, v_g = v_g, s2_haven = s2H, kurt_H = kurtH)
  d$lbar <- lbar
  d$df <- max(1, 2 / s2H)
  d
}

## HS, the half-sample comparator of the paper: (h / n) W in place of W kappa-hat, through HAVEN's split-noise step,
## degrees of freedom and interval. Its degrees of freedom keep the split variance of W and the sampling term and drop
## the synthetic-ratio and null-rate terms, which HS does not use; a line with null runs is still (h / n) W. From a line
## HAVEN scored (`d`, one element of `details`) and the runs it was scored from. NULL for a line HAVEN could not score.
.hs_line <- function(runs, d, alpha = 0.05) {
  if (is.null(d$df_terms) || !(isTRUE(d$exists) || isTRUE(d$withheld) || identical(d$reason, .FAILED_REASON))) return(NULL)
  l <- d$model; m <- d$metric; n <- d$n; R0 <- d$R0; B <- d$B; W <- d$W; Nh <- d$N_hat; tt <- d$df_terms
  V1 <- W * d$h / n; V <- max(V1 - Nh, 0) + Nh / R0
  s2 <- stats::var(d$w) / (B * W^2) + tt[["sampling_W"]]
  e <- list(estimate = d$estimate, V_haven = V, df = .split_noise_df(V1, V, s2, tt, Nh, R0, n))
  sw <- runs$sweeps[[1]]; H <- sw$est[seq_len(B), , l, m, drop = FALSE]; om <- sw$null[seq_len(B), , l, m, drop = FALSE]
  any_null <- any(runs$full$null[, l, m] %in% TRUE) || any(om %in% TRUE)
  e <- .interval_line(runs, l, m, e, B, H[, 1, 1, 1], H[, 2, 1, 1], W, any_null, alpha)
  list(variance = V, V_one = V1, df = e$df, lower = e$lower, upper = e$upper, scale = e$scale, theta = e$theta)
}
## The degrees of freedom of a variance V = (V1 - N)_+ + N / R0 whose one-run part V1 has relative variance s2, of which
## the sampling term is df_terms[["sampling_W"]] (.df_line, eq. df_haven), from the split-noise pieces .df_line stored.
.split_noise_df <- function(V1, V, s2, tt, Nh, R0, n) {
  s2W <- tt[["sampling_W"]]
  s2H <- if (R0 >= 2L && Nh > 0) {
    a <- V1 / V; bb <- (1 - 1 / R0) * Nh / V; vg <- tt[["v_g"]]
    a^2 * (s2 - s2W) + bb^2 * tt[["v_N"]] / Nh^2 + max(a^2 * s2W + (bb^2 * (if (is.finite(vg)) vg else 0) - 2 * a * bb * tt[["c_hat"]]) / n, 0)
  } else s2
  max(1, 2 / s2H)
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

## Interval (6.5): raw Wald when the model has a null run, else the scale of 6.4 at theta-hat (src/score_line.cpp).
.interval_line <- function(runs, l, m, d, B, H1, H2, W, any_null, alpha) {
  s2h <- runs$sweeps[[1]]$s2[seq_len(B), , l, m, drop = FALSE]; sc <- .metric_scale(m, runs)
  iv <- .interval_cpp(d$estimate, d$V_haven, d$df, H1, H2, s2h[, 1, 1, 1], s2h[, 2, 1, 1], as.integer(runs$h), W, sc[[1]], sc[[2]],
                      .metric_range(m, runs), any_null, alpha)
  for (f in names(iv)) d[[f]] <- iv[[f]]
  d
}
## the R code of .interval_line(), kept for checking
.interval_line_r <- function(runs, l, m, d, B, H1, H2, W, any_null, alpha) {
  nu <- d$df; tq <- stats::qt(1 - alpha / 2, nu); V <- d$V_haven; Rh <- d$estimate; h <- runs$h
  d$t <- tq
  s2h <- runs$sweeps[[1]]$s2[seq_len(B), , l, m, drop = FALSE]; s1 <- s2h[, 1, 1, 1]; s2 <- s2h[, 2, 1, 1]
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
    if (!r$exists) { cat(sprintf("%s, %s: %sno interval (%s)\n", r$model, r$metric, if (isTRUE(r$withheld)) sprintf("%.5g, ", r$estimate) else "", r$reason)); next }
    cat(sprintf("%s, %s: %.5g, SE %.4g, %g%% interval [%.5g, %.5g], df %.1f, %s regime%s, scale %s\n", r$model, r$metric, r$estimate, sqrt(r$variance),
                100 * (1 - x$alpha), r$lower, r$upper, r$df, r$regimes, if (r$regimes == "two") "s" else "", r$scale))
  }
  invisible(x)
}
