## Working models ----------------------------------------------------------------
##
## A working model is a distribution of (X, Y) fitted to the data, from which
## synthetic datasets of any size are drawn. HAVEN uses it only for the ratio
## of the variance at n to the variance at the half (O'Connell and Speiser, 2026).
## One working model is fitted per dataset and serves every model evaluated on
## it. Both working models here share the covariate distribution of R/xgen.R
## and the ridge fits of R/ridge.R; they differ in the outcome distribution.

#' Working models
#'
#' `wm_haven()` is HAVEN's working model (O'Connell and Speiser, 2026).
#' For a binary outcome the ridge logistic slopes are multiplied by a factor
#' chosen so that the working model's cross-validated Brier score of ridge
#' matches the observed one, with the intercept re-solved to keep the
#' prevalence. For a continuous outcome the ridge mean is combined with a
#' fitted variance function and resampled standardized residuals; for a
#' positive outcome that working model is fitted to the log of the outcome and
#' its draws exponentiated. For a count outcome the working model is ridge
#' Poisson regression with its slopes multiplied by a factor and a negative
#' binomial dispersion: the dispersion keeps the variance of the outcome, and
#' the factor is chosen so that the working model's cross-validated Poisson
#' deviance of ridge matches the observed one. With
#' `smooth = TRUE` the continuous covariates and the error draw are smoothed
#' with bandwidth `n^(-1/3)`, keeping their means, variances and correlations.
#'
#' With `expand = TRUE` (experimental) the working mean of a continuous or
#' positive outcome may also hold products and squares of the covariates. They
#' are chosen by a forward search over the products and squares of the
#' centered covariates, after the main effects are removed from the outcome and
#' from every candidate: the candidate with the largest share `delta` of the
#' remaining residual sum of squares enters while
#' `-d * log(1 - delta) > log(n) + 2 * log(D)`, with `d` the residual degrees
#' of freedom at that step and `D` the number of candidates. The ridge mean is
#' then fitted to the covariates and the chosen terms with the same penalty
#' search; the variance function stays on the original covariates and the
#' residuals are those of the new mean. Nothing is searched when the covariate
#' columns number at least the observations less one, or when no residual
#' degree of freedom is left. For a binary outcome one product or square of
#' two standardized covariates may be added to the calibrated log odds of the
#' working model, chosen by penalized likelihood with the fitted log odds as
#' an offset. Count outcomes are not changed.
#'
#' With `refit = TRUE` as well (experimental, binary outcomes only) a term
#' that was chosen is not added to the calibrated fit as it stands, and the
#' search goes forward as it does for a continuous outcome. The ridge
#' logistic model is fitted again to the covariates and the terms chosen so
#' far, with its penalty chosen again on the same folds, and the slope factor
#' of that whole index, terms included, is calibrated by the procedure that
#' calibrated the slope factor of the covariates, with the expanded model in
#' the place of the first one: on the same calibration datasets, the
#' cross-validated Brier score of the ridge fit to the covariates and the
#' terms is matched to its value on the data. The search is then run again
#' with that calibrated fit as its baseline, over the candidates not yet
#' chosen and with the same rule; a candidate that passes is the next term,
#' and the steps repeat until none does. The first fit's slopes and the
#' coefficients from the offset fits are dropped. Nothing changes when the
#' first search chose nothing.
#'
#' With `lava = TRUE` as well (experimental) the working model's fit on its
#' columns, the covariates and the terms chosen, is the LAVA fit of
#' Chernozhukov, Hansen and Liao (2017) where that has the smaller
#' cross-validated error. The slope is a dense part plus a sparse part, the
#' dense part with the ridge penalty of the ridge fit and the sparse part
#' with an absolute-value penalty, so that a few large slopes are not shrunk
#' as the many small ones are. The sparse part's penalty is a fraction of the
#' smallest one at which the fit is the ridge fit; the fraction is chosen
#' among `10^(-j/10)`, `j = 0, ..., 20`, on the ridge fit's folds by its
#' criterion, tried from 1 downward until the error has stopped improving,
#' and fraction 1 leaves the ridge fit and everything after it unchanged. For
#' a continuous outcome the mean, the residual scale (with the degrees of
#' freedom of the fit at fixed penalties) and what is fitted to the residuals
#' are then the LAVA fit's. For a binary outcome the slope factor of the
#' LAVA index is calibrated as the ridge index's is, with the LAVA fit at the
#' working model's two penalties in the ridge fit's place on the data and on
#' the calibration datasets.
#'
#' With `mixture = TRUE` (experimental) the covariates of a continuous,
#' positive or binary outcome's working model are drawn from a mixture: the latent
#' normal residuals of the continuous covariates have covariance `C + D` or
#' `C - D`, each for half of the rows, with `C` the fitted covariance and `D`
#' found by a forward search over pairs of covariates and scaled by an
#' estimated amplitude. The marginal distributions and the covariance are
#' those of the fitted generator; pairs of covariates may now be extreme
#' together without being correlated. Where the search enters no pair the
#' covariates are drawn as before.
#'
#' `wm_ridge()` is a simpler working model: the ridge
#' probability for a binary outcome, and the ridge mean with normal errors of
#' constant variance for a continuous one.
#'
#' @param smooth Apply the smoothing step.
#' @param Rc Number of synthetic datasets used to calibrate the slope factor.
#' @param s_grid Grid on which the slope factor's equation is solved.
#' @param floor Squared residuals are floored at `floor` times their mean
#'   before the logarithm of the variance function, only so that it exists.
#' @param ridge_rep,ridge_folds Repetitions and folds of the CV that chooses
#'   the ridge penalty (5 repetitions of 5-fold by default).
#' @param expand Search for products and squares of the covariates to add to
#'   the working mean of a continuous or positive outcome, or for one to add
#'   to the log odds of a binary outcome's working model (see Details).
#' @param mixture Search for a covariance mixture for the covariates of a
#'   continuous, positive or binary outcome's working model (see Details).
#' @param refit With `expand = TRUE`, binary outcomes: fit the ridge model
#'   again with the chosen terms among its covariates, calibrate the slope
#'   of the whole index, and search on until no term passes (see Details).
#' @param lava With `expand = TRUE` and `refit = TRUE` (experimental): on
#'   the columns of the working model, replace the ridge fit by the LAVA fit,
#'   a dense ridge part plus a sparse part, where its cross-validated error is
#'   smaller (see Details).
#' @return An object of class `cv_working_model`.
#' @export
wm_haven <- function(smooth = TRUE, Rc = 40L, s_grid = c(0.5, 0.7, 0.85, 1, 1.2, 1.5, 2, 2.5, 3, 4),
                     floor = 1e-8, ridge_rep = 5L, ridge_folds = 5L, expand = FALSE, mixture = FALSE, refit = FALSE, lava = FALSE) {
  if (isTRUE(refit) && !isTRUE(expand)) stop("`refit = TRUE` needs `expand = TRUE`.", call. = FALSE)
  if (isTRUE(lava) && !(isTRUE(expand) && isTRUE(refit))) stop("`lava = TRUE` needs `expand = TRUE` and `refit = TRUE`.", call. = FALSE)
  ## `refit` is an element of the object only when it is on, so that every other working model is the object it was
  structure(c(list(name = paste0(if (smooth) "haven" else "haven (no smoothing)", if (isTRUE(expand)) ", expanded mean" else "", if (isTRUE(refit)) ", joint refit" else "", if (isTRUE(lava)) ", LAVA" else "",
                                 if (isTRUE(mixture)) ", covariance mixture" else ""),
                   type = "haven", smooth = isTRUE(smooth),
                   Rc = as.integer(Rc), s_grid = s_grid, floor = floor, ridge_rep = as.integer(ridge_rep), ridge_folds = as.integer(ridge_folds),
                   expand = isTRUE(expand), mixture = isTRUE(mixture)), if (isTRUE(refit)) list(refit = TRUE), if (isTRUE(lava)) list(lava = TRUE)),
            class = "cv_working_model")
}

#' @rdname wm_haven
#' @export
wm_ridge <- function(ridge_rep = 5L, ridge_folds = 10L) {
  structure(list(name = "ridge", type = "ridge", smooth = FALSE, ridge_rep = as.integer(ridge_rep), ridge_folds = as.integer(ridge_folds)),
            class = "cv_working_model")
}

#' @export
print.cv_working_model <- function(x, ...) { cat("Working model:", x$name, "\n"); invisible(x) }

.MIN_CASES <- 2L

## Bernoulli outcomes from uniforms, redrawn until each class has min_cases
## observations; NULL after max_tries.
.draw_y_binary <- function(p, min_cases = .MIN_CASES, max_tries = 200L) {
  n <- length(p)
  for (t in seq_len(max_tries)) { y <- as.integer(stats::runif(n) < p); s <- sum(y); if (s >= min_cases && n - s >= min_cases) return(y) }
  NULL
}

.kurt <- function(x) { x <- x[is.finite(x)]; if (length(x) < 5L) return(NA_real_); m <- mean(x); s2 <- mean((x - m)^2); if (s2 <= 0) NA_real_ else mean((x - m)^4) / s2^2 }

## The smoothing step's covariate part, fitted at size n.
.smooth_fit <- function(X, cont_idx) .smooth_fit_cpp(X, cont_idx)
## the R code of .smooth_fit(), kept for checking
.smooth_fit_r <- function(X, cont_idx) {
  n <- nrow(X); Xc <- X[, cont_idx, drop = FALSE]; S <- stats::cov(Xc); Spd <- .make_pd(S)
  ev <- eigen((S + t(S)) / 2, symmetric = TRUE, only.values = TRUE)$values
  list(b = n^(-1 / 3), xbar = colMeans(Xc), L = t(chol(Spd)), cont_idx = cont_idx, make_pd_changed = any(ev < 1e-5))
}

## Replace the continuous block of a draw (the smoothing step, part 1). The
## normal draws come from their own stream.
.smooth_x <- function(Xs, sm, seed) {
  m <- nrow(Xs); q <- length(sm$cont_idx)
  E <- .on_stream(seed, matrix(stats::rnorm(m * q), m, q))
  Xc <- Xs[, sm$cont_idx, drop = FALSE]
  Xs[, sm$cont_idx] <- sweep((sweep(Xc, 2, sm$xbar) + sm$b * E %*% t(sm$L)) / sqrt(1 + sm$b^2), 2, sm$xbar, "+")
  Xs
}

## Fit the working model to the encoded covariates X (numeric matrix) and the
## outcome y. `base` is the dataset's seed.
## kind: "binary", "real", "positive" (the continuous working model on log y; draws exponentiated) or "count".
.wm_fit <- function(wm, X, y, binary, base, calibrate = TRUE, kind = if (binary) "binary" else "real") {
  t0 <- proc.time()[["elapsed"]]
  xg <- .xgen_fit(X, seed = task_seed(base, "xgen"))
  ## mixture = TRUE: a covariance mixture for the latent residuals of the continuous covariates (R/xgen_mix.R)
  ## (the binary working model's calibration draws its covariates without the mixture: the signs are set at a draw only)
  if (isTRUE(wm$mixture) && wm$type == "haven" && kind %in% c("real", "positive", "binary")) xg$mix <- .xgen_mix_fit(xg, X)
  out <- list(wm = wm, binary = binary, kind = kind, xgen = xg, n = nrow(X))
  if (kind == "positive") y <- log(y)
  if (kind == "count") {
    out$ridge <- .ridge_count(X, y, wm$ridge_rep, wm$ridge_folds, task_seed(base, "wm_ridge"))
    t_ridge <- proc.time()[["elapsed"]] - t0
    if (wm$smooth) out$smooth <- .smooth_fit(X, xg$cont_idx)
    t1 <- proc.time()[["elapsed"]]
    out <- if (calibrate) .wm_haven_count(out, X, y, base) else { out$cal_setup <- .wm_count_setup(out, X, y, base); out }
    out$seconds <- c(ridge_and_covariates = t_ridge, calibration = proc.time()[["elapsed"]] - t1)
    return(out)
  }
  if (binary) {
    rg <- .ridge_binary(X, y, wm$ridge_rep, wm$ridge_folds, task_seed(base, "wm_ridge"))
    out$ridge <- rg; out$theta <- rg$theta
  } else {
    ## expand = TRUE: the ridge mean is fitted to the covariates and the products the search chose (.wm_mean_terms()).
    ## The slopes of the covariates stay in ridge$beta and the slopes of the products go to expand$gamma, so that
    ## every use of ridge$beta with the covariates alone is unchanged and the products are added where the mean is used.
    ex <- if (isTRUE(wm$expand) && wm$type == "haven") .wm_mean_terms(X, y) else NULL
    Dd <- if (length(ex$pairs)) cbind(X, .wm_products(ex, X)) else X
    rg <- .ridge_continuous(Dd, y, wm$ridge_rep, wm$ridge_folds, task_seed(base, "wm_ridge"))
    ## lava = TRUE: on the same columns the LAVA fit takes the ridge fit's place where its CV error is smaller (R/lava.R);
    ## the mean, the residual scale and everything fitted to the residuals after this are then the LAVA fit's.
    if (isTRUE(wm$lava) && wm$type == "haven") {
      lv <- .lava_continuous(Dd, y, rg, task_seed(base, "wm_ridge"), wm$ridge_rep, wm$ridge_folds)
      if (isTRUE(lv$active)) { rg$beta0 <- lv$beta0; rg$beta <- lv$beta; rg$sigma_ridge <- rg$sigma; rg$df_ridge <- rg$df; rg$sigma <- lv$sigma; rg$df <- lv$df }
      out$lava <- lv[setdiff(names(lv), c("beta0", "beta"))]
    }
    if (!is.null(ex)) {
      p <- ncol(X); b <- as.numeric(rg$beta); ex$gamma <- b[-seq_len(p)]
      if (length(ex$gamma)) rg$beta <- if (is.matrix(rg$beta)) rg$beta[seq_len(p), , drop = FALSE] else b[seq_len(p)]
      out$expand <- ex
    }
    out$ridge <- rg
  }
  t_ridge <- proc.time()[["elapsed"]] - t0
  if (wm$smooth) out$smooth <- .smooth_fit(X, xg$cont_idx)
  t1 <- proc.time()[["elapsed"]]
  if (wm$type == "haven") {
    if (binary) { if (calibrate) out <- .wm_haven_binary(out, X, y, base) else out$cal_setup <- .wm_cal_setup(out, X, y, base) }
    else out <- .wm_haven_continuous(out, X, y, base)
  }
  out$seconds <- c(ridge_and_covariates = t_ridge, calibration = proc.time()[["elapsed"]] - t1)
  out
}

## wm_haven(), binary outcome.
## The calibration is cut into independent pieces so that the Rc synthetic datasets can be run as parallel tasks:
## .wm_cal_setup() (the observed data's CV Brier score and the intercepts), .wm_cal_r() (one synthetic dataset's CV
## Brier score at several slope factors) and .wm_cal_finish() (the root and the working model). Run in sequence they
## are the whole calibration.
.wm_haven_binary <- function(out, X, y, base) {
  st <- .wm_cal_setup(out, X, y, base)
  if (st$ok) {
    G <- t(vapply(seq_len(out$wm$Rc), function(r) .wm_cal_r(st, out, r, out$wm$s_grid), numeric(length(out$wm$s_grid))))
    st <- .wm_cal_root(st, out, G)
    if (is.finite(st$cal$s) && st$need_hat) st$hat <- vapply(seq_len(out$wm$Rc), function(r) .wm_cal_r(st, out, r, st$cal$s), 0)
  }
  .wm_cal_finish(out, st)
}

.wm_cal_setup <- function(out, X, y, base) {
  wm <- out$wm; rg <- out$ridge; th <- rg$theta; b <- th[-1]; xb <- drop(X %*% b); ybar <- mean(y); lam <- rg$lambda; n <- nrow(X)
  a_of <- function(s) { f <- function(a) mean(stats::plogis(a + s * xb)) - ybar; tryCatch(stats::uniroot(f, c(-40, 40), tol = 1e-10)$root, error = function(e) NA_real_) }
  cal <- list(s = 1, flag = "", B_obs = NA_real_, B_M_s = NA_real_, grid = stats::setNames(rep(NA_real_, length(wm$s_grid)), wm$s_grid),
              sign_changes = NA_integer_, monotone = NA, sd_before = stats::sd(xb), sd_after = stats::sd(xb), lambda = lam)
  st <- list(ok = FALSE, cal = cal, b = b, th = th, lam = lam, n = n, X = X, y = y, base = base, a_of = a_of, need_hat = FALSE)
  if (!(isTRUE(rg$ok) && is.finite(lam) && lam > 0 && any(b != 0))) { st$cal$flag <- "ridge_not_usable"; return(st) }
  fo <- .wm_sfold(y, task_seed(base, "wm_obs_cv")); B_obs <- if (is.null(fo)) NA_real_ else .wm_cvb(X, y, fo, lam)
  st$a1 <- a_of(1); st$a_grid <- vapply(wm$s_grid, a_of, 0)      # intercepts solved once, over the observed rows
  if (!(is.finite(B_obs) && is.finite(st$a1))) { st$cal$flag <- "observed_cv_failed"; return(st) }
  st$cal$B_obs <- B_obs; st$ok <- TRUE
  st
}
.wm_sfold <- function(yy, seed) {
  n1 <- sum(yy == 1L); n0 <- sum(yy == 0L); nf <- min(10L, n1, n0); if (nf < 2L) return(NULL)
  .ridge_folds_cpp(as.integer(seed), length(yy), as.integer(nf), 1L, as.integer(yy))[, 1]
}
.wm_cvb <- function(Xd, yd, fid, lam) .ridge_logit_cv_path(Xd, as.numeric(yd), lam, matrix(as.integer(fid), length(yd)))[1, 1]

## Calibration dataset r (common random numbers across s: covariates, uniforms and folds fixed, folds stratified on the
## outcome at s = 1): its CV Brier score at each slope factor in `s_values`; NA where a class has fewer than 3.
.wm_cal_r <- function(st, out, r, s_values) {
  a <- if (identical(s_values, out$wm$s_grid)) st$a_grid else vapply(s_values, st$a_of, 0)
  .wm_cal_r_cpp(out$xgen, if (out$wm$smooth) out$smooth else NULL, as.numeric(st$b), st$a1, as.numeric(a), as.numeric(s_values), st$lam,
                as.integer(st$n), as.double(st$base), as.integer(r), st$ex)
}
## the R code of .wm_cal_r(), kept for checking
.wm_cal_r_r <- function(st, out, r, s_values) {
  n <- st$n; b <- st$b
  .set_task_seed(task_seed(st$base, "wm_cal_data", r)); Xs <- .xgen_draw(out$xgen, n)
  if (out$wm$smooth) Xs <- .smooth_x(Xs, out$smooth, task_seed(st$base, "smooth_x", r, 2))
  U <- stats::runif(n); xbs <- drop(Xs %*% b)
  tm <- if (is.null(st$ex)) NULL else if (!is.null(st$ex$terms)) st$ex$terms else list(st$ex)   # refit = TRUE: the terms are part of the index
  Zs <- if (length(tm)) do.call(cbind, lapply(tm, function(t) .wm_binary_feature(t, Xs))) else NULL
  for (k in seq_along(tm)) xbs <- xbs + tm[[k]]$a + tm[[k]]$b * Zs[, k]
  y1 <- as.integer(U < stats::plogis(st$a1 + xbs)); fid <- .wm_sfold(y1, task_seed(st$base, "wm_cal_folds", r))
  if (is.null(fid)) return(rep(NA_real_, length(s_values)))
  a <- if (identical(s_values, out$wm$s_grid)) st$a_grid else vapply(s_values, st$a_of, 0)
  .ridge_cal_brier(if (isTRUE(st$ex$fit)) cbind(Xs, Zs) else Xs, U, xbs, a, s_values, as.integer(fid), st$lam, 3L, if (is.null(st$ex$lava)) 0 else st$ex$lava)
}
## B_M on the grid from the Rc x grid matrix G, and the root.
.wm_cal_root <- function(st, out, G) {
  wm <- out$wm; Rc <- wm$Rc
  BM <- function(v) if (sum(is.finite(v)) < Rc / 2) NA_real_ else mean(v, na.rm = TRUE)
  g <- apply(G, 2, BM); f <- g - st$cal$B_obs; st$cal$grid <- stats::setNames(g, wm$s_grid)
  okg <- which(is.finite(f)); st$cal$monotone <- if (length(okg) > 2L) all(diff(g[okg]) <= 0) || all(diff(g[okg]) >= 0) else NA
  if (length(okg) >= 2L) {
    pr <- cbind(okg[-length(okg)], okg[-1]); sc <- which(sign(f[pr[, 1]]) * sign(f[pr[, 2]]) <= 0); st$cal$sign_changes <- length(sc)
    root_in <- function(i) { s1 <- wm$s_grid[pr[i, 1]]; s2 <- wm$s_grid[pr[i, 2]]; f1 <- f[pr[i, 1]]; f2 <- f[pr[i, 2]]; if (f1 == f2) (s1 + s2) / 2 else s1 - f1 * (s2 - s1) / (f2 - f1) }
    if (length(sc) == 0L) st$cal$flag <- "no_sign_change" else {
      rts <- vapply(sc, root_in, 0); st$cal$s <- if (length(sc) == 1L) rts else rts[which.min(abs(rts - 1))]
      if (length(sc) > 1L) st$cal$flag <- "several_sign_changes" }
  } else st$cal$flag <- "grid_undefined"
  st$need_hat <- TRUE
  st
}
## map: lapply, or .par_lapply where the calibration datasets are run as parallel tasks (refit = TRUE calibrates again)
.wm_cal_finish <- function(out, st, map = lapply) {
  cal <- st$cal
  if (!is.null(st$hat)) cal$B_M_s <- if (sum(is.finite(st$hat)) < out$wm$Rc / 2) NA_real_ else mean(st$hat, na.rm = TRUE)
  a_s <- st$a_of(cal$s); if (!is.finite(a_s)) { a_s <- st$th[1]; cal$s <- 1; cal$flag <- paste(cal$flag, "intercept_failed") }
  cal$a <- a_s; cal$sd_after <- cal$s * cal$sd_before
  out$theta <- c(a_s, cal$s * st$b); out$calibration <- cal
  ## expand = TRUE: one product or square may be added to the calibrated log odds (R/wm_binary.R)
  if (isTRUE(out$wm$expand) && identical(out$wm$type, "haven")) {
    out$expand_binary <- .wm_binary_update(out$theta, st$X, st$y)
    ## refit = TRUE: with a term chosen, the ridge fit and the calibration are done again with the term in the index
    if (isTRUE(out$wm$refit)) out <- .wm_binary_joint(out, st, map)
    ## lava = TRUE: on the columns now settled, the LAVA fit takes the ridge fit's place where its CV Brier score is smaller
    if (isTRUE(out$wm$lava)) out <- .wm_binary_lava(out, st, map)
  }
  out
}

## wm_haven(), continuous outcome.
.wm_haven_continuous <- function(out, X, y, base) {
  wm <- out$wm; rg <- out$ridge
  e <- y - rg$beta0 - drop(X %*% rg$beta) - .wm_extra_mean(out[["expand"]], X); e2 <- e^2; fl <- wm$floor * mean(e2); le <- log(pmax(e2, fl))
  vm <- .ridge_continuous(X, le, wm$ridge_rep, wm$ridge_folds, task_seed(base, "wm_obs_cv"))
  gi <- vm$beta0 + drop(X %*% vm$beta); c2 <- rg$sigma^2 / mean(exp(gi)); sig_i <- sqrt(c2 * exp(gi))
  u <- e / sig_i; u <- (u - mean(u)) / stats::sd(u)
  out$varfun <- list(beta0 = vm$beta0, beta = vm$beta, c2 = c2); out$u <- u; out$sigma_i <- sig_i
  out$calibration <- list(r2 = 1 - vm$cv_mse / mean((le - mean(le))^2), kurt_u = .kurt(u), kurt_e = .kurt(e), lambda_v = vm$lambda, df_v = vm$df, vm_ok = vm$ok,
                          n_floored = sum(e2 < fl), sigma_const = rg$sigma, sig_sd_over_mean = stats::sd(sig_i) / mean(sig_i))
  out
}

## wm_haven(expand = TRUE): products and squares of the covariates for the working mean of a continuous outcome.
## X: the encoded covariates (numeric matrix, no intercept); y: the outcome the working model is fitted to (the log of
## a positive outcome). The covariates are centered and scaled by their SD (divisor n); the candidates are the products
## of two of them and their squares, the square of a two-valued column left out, each centered. The main effects are
## removed from the outcome and from every candidate, and the candidate with the largest share of the remaining
## residual sum of squares enters while  -d log(1 - share) > log(n) + 2 log(D),  d the residual degrees of freedom at
## that step and D the number of candidates; the entered term is then removed from the outcome and the candidates.
## The candidates are formed one covariate at a time, so no n x p(p + 1)/2 matrix is held.
## Returns list(mu, pairs, status): the covariates' means, the chosen pairs of columns (k x 2, in the order chosen) and
## "selected", "none", "wide" (p + 1 >= n: not searched), "no residual df" or "no candidate".
.wm_mean_terms <- function(X, y) {
  n <- nrow(X); p <- ncol(X); mu <- colMeans(X)
  ij <- matrix(integer(0), 0L, 2L, dimnames = list(NULL, c("first", "second")))
  out <- function(status) list(mu = mu, pairs = ij, status = status)
  if (p == 0L) return(out("no candidate"))
  if (p + 1L >= n) return(out("wide"))
  z <- sweep(X, 2L, mu); sc <- sqrt(colMeans(z^2)); sc[sc == 0] <- 1; z <- sweep(z, 2L, sc, "/")
  sv <- svd(z, nv = 0L); U <- sv$u[, sv$d > max(sv$d) * max(n, p) * .Machine$double.eps, drop = FALSE]
  d <- n - 1L - ncol(U); if (d <= 1L) return(out("no residual df"))
  e <- as.numeric(y) - mean(y); if (ncol(U)) e <- e - drop(U %*% crossprod(U, e))
  two <- apply(X, 2L, function(v) all(v == min(v) | v == max(v)))
  D <- p * (p + 1) / 2 - sum(two); if (!D) return(out("no candidate"))
  penalty <- log(n) + 2 * log(D)
  while (d > 1L) {
    rss <- sum(e^2); if (rss <= 0) break
    best <- 0; pair <- NULL; v <- NULL
    for (a in seq_len(p)) {
      start <- a + as.integer(two[a]); if (start > p) next
      b <- seq.int(start, p)
      h <- z[, a] * z[, b, drop = FALSE]; h <- sweep(h, 2L, colMeans(h)); if (ncol(U)) h <- h - U %*% crossprod(U, h)
      ss <- colSums(h^2); ss[ss <= 1e-18] <- Inf
      gain <- as.numeric(crossprod(e, h))^2 / ss; j <- which.max(gain)
      if (gain[j] > best) { best <- gain[j]; pair <- c(a, b[j]); v <- h[, j] / sqrt(ss[j]) }
    }
    if (is.null(pair) || best <= rss * (-expm1(-penalty / d))) break
    ij <- rbind(ij, pair, deparse.level = 0L); U <- cbind(U, v); e <- e - v * sum(v * e); d <- d - 1L
  }
  out(if (nrow(ij)) "selected" else "none")
}
## the chosen products at the rows of X (centered at the fitted means), and their part of the working mean
.wm_products <- function(ex, X) { z <- sweep(X, 2L, ex$mu); z[, ex$pairs[, 1L], drop = FALSE] * z[, ex$pairs[, 2L], drop = FALSE] }
.wm_extra_mean <- function(ex, X) if (is.null(ex) || !length(ex$gamma)) 0 else drop(.wm_products(ex, X) %*% ex$gamma)
## A draw of src/wmdraw.cpp holds the ridge mean of the covariates; the products' part is added here (to the log of a
## positive outcome).
.wm_add_extra <- function(fw, d) {
  ex <- fw[["expand"]]; if (is.null(ex) || !length(ex$gamma) || is.null(d$y)) return(d)    # the exact name: `$expand` would also find a binary outcome's expand_binary
  a <- .wm_extra_mean(ex, d$X)
  d$y <- if (identical(fw$kind, "positive")) d$y * exp(a) else d$y + a
  d
}

## Draw one synthetic dataset of size m from the fitted working model, starting
## from the current state of the generator. Returns list(X, y), y NULL when a
## binary outcome could not be drawn with min_cases of each class.
## seeds: c(x = <smoothing seed, covariates>, e = <smoothing seed, errors>).
.wm_draw <- function(fw, m, seeds) {
  ## the smoothing step's normal draws, each on its own stream (they do not touch the task's stream); the rest of
  ## the draw is src/wmdraw.cpp, which makes the task stream's draws in the order of the R code it replaces
  sm <- fw$smooth
  Esm <- if (!is.null(sm)) .on_stream(seeds[["x"]], matrix(stats::rnorm(m * length(sm$cont_idx)), m, length(sm$cont_idx))) else matrix(0, 0, 0)
  kind <- if (is.null(fw$kind)) if (fw$binary) "binary" else "real" else fw$kind
  e0 <- if (!is.null(sm) && kind %in% c("real", "positive") && fw$wm$type != "ridge") .on_stream(seeds[["e"]], stats::rnorm(m)) else numeric(0)
  if (isTRUE(fw$xgen$mix$active)) fw$xgen$mix$u <- .mix_signs(seeds[["s"]], m)                   # the rows' signs in the covariance mixture
  .wm_add_extra(fw, .wm_draw_cpp(fw, as.integer(m), Esm, e0, .MIN_CASES, 200L))
}

## Synthetic dataset i of a dataset with seed `base`. With a covariance mixture each row's sign is a uniform drawn on
## a stream of its own, so every other draw is the same as without the mixture.
.wm_synthetic <- function(fw, m, base, i) {
  if (isTRUE(fw$xgen$mix$active)) fw$xgen$mix$u <- .mix_signs(task_seed(base, "mix_sign", i), m)
  .wm_add_extra(fw, .wm_synthetic_cpp(fw, as.integer(m), task_seed(base, "syn_data", i), task_seed(base, "smooth_x", i, 1), task_seed(base, "smooth_e", i, 1), .MIN_CASES, 200L))
}
## the R code of .wm_synthetic(), kept for checking
.wm_synthetic_r <- function(fw, m, base, i) {
  .set_task_seed(task_seed(base, "syn_data", i))
  .wm_draw(fw, m, c(x = task_seed(base, "smooth_x", i, 1), e = task_seed(base, "smooth_e", i, 1), s = task_seed(base, "mix_sign", i)))
}


## wm_haven(), count outcome (theory chat, December 8).
## Step 1: ridge Poisson (glmnet's objective, its long default path, solved in C++), penalty by mean Poisson deviance
## over `nrep` repetitions of `nfold`-fold CV, folds not stratified; the fit at that penalty on all rows.
.ridge_count <- function(X, y, nrep, nfold, seed) {
  n <- length(y); p <- ncol(X)
  out0 <- list(theta = c(log(mean(y)), numeric(p)), lambda = Inf, ok = FALSE, edge = NA_character_, cv_dev = NA_real_)
  path <- .ridge_pois_path(X, as.numeric(y))
  if (!isTRUE(path$ok) || n < 2L * nfold) return(out0)
  fid <- .ridge_folds_cpp(as.integer(seed), n, as.integer(nfold), as.integer(nrep))
  cvm <- .ridge_pois_cv(X, as.numeric(y), path$lambda, fid)
  mc <- colMeans(cvm, na.rm = TRUE); if (!any(is.finite(mc))) return(out0)
  j <- which.min(mc); lam <- path$lambda
  list(theta = path$coef[, j], lambda = lam[j], ok = TRUE, edge = if (j == 1L) "null" else if (j == length(lam)) "small" else "interior", cv_dev = mc[j])
}

## Steps 2 to 6: D_obs (10-fold CV mean deviance of ridge at the fixed penalty, one repetition, folds drawn apart
## from step 1's), and the grid of slope factors with their intercepts and dispersions.
.wm_count_setup <- function(out, X, y, base) {
  wm <- out$wm; rg <- out$ridge; b <- rg$theta[-1]; l <- drop(X %*% b); n <- nrow(X)
  gr <- .count_grid(l, as.numeric(y), wm$s_grid, 4)
  cal <- list(s_hat = 1, s_max = gr$s_max, capped = gr$capped, D_obs = NA_real_, grid = NULL, phi_hat = gr$phi1, flag = character(0),
              sd_before = stats::sd(l), sd_after = stats::sd(l), lambda = rg$lambda, e1 = gr$e1)
  st <- list(kind = "count", ok = FALSE, cal = cal, b = b, l = l, y = as.numeric(y), lam = rg$lambda, n = n, base = base, grid = gr)
  if (!(gr$e1 > 0)) { st$cal$phi_hat <- 0; st$cal$flag <- "no excess variance"; return(st) }
  if (!(isTRUE(rg$ok) && any(b != 0))) { st$cal$flag <- "ridge not usable"; return(st) }
  fo <- .ridge_folds_cpp(task_seed(base, "wm_obs_cv"), n, 10L, 1L)[, 1]
  D_obs <- .ridge_cal_pois(X, as.numeric(y), l, 0, 1, 0, as.integer(fo), rg$lambda, TRUE)
  if (!is.finite(D_obs)) { st$cal$flag <- "observed CV failed"; return(st) }
  st$cal$D_obs <- D_obs; st$ok <- TRUE
  st
}

## Step 7 for calibration dataset r: covariates as for the synthetic datasets (smoothing step included), uniforms and
## 10 folds fixed across slope factors; ridge's CV deviance at every grid value.
.wm_count_r <- function(st, out, r) {
  gr <- st$grid
  .wm_count_r_cpp(out$xgen, if (out$wm$smooth) out$smooth else NULL, as.numeric(st$b), as.numeric(gr$a), as.numeric(gr$s), as.numeric(gr$phi), st$lam,
                  as.integer(st$n), as.double(st$base), as.integer(r))
}
.wm_count_r_r <- function(st, out, r) {
  n <- st$n; gr <- st$grid
  .set_task_seed(task_seed(st$base, "wm_cal_data", r)); Xs <- .xgen_draw(out$xgen, n)
  if (out$wm$smooth) Xs <- .smooth_x(Xs, out$smooth, task_seed(st$base, "smooth_x", r, 2))
  U <- stats::runif(n)
  .set_task_seed(task_seed(st$base, "wm_cal_folds", r)); fid <- sample(rep(seq_len(10L), length.out = n))
  .ridge_cal_pois(Xs, U, drop(Xs %*% st$b), gr$a, gr$s, gr$phi, as.integer(fid), st$lam)
}

## Step 8 and the working model: s_hat, its intercept and dispersion.
.wm_count_root <- function(st, out, G) {
  gr <- st$grid; rt <- .count_root(G, st$cal$D_obs, gr$s)
  st$cal$grid <- data.frame(s = gr$s, D_M = rt$D_M, phi = gr$phi)
  st$cal$s_hat <- rt$s_hat; st$cal$sign_changes <- rt$sign_changes
  st$cal$flag <- c(st$cal$flag, switch(rt$code + 1L, character(0), if (gr$capped) "s_max at the cap" else "Poisson end",
                                       "D_obs at or above D_M at the smallest grid value", "several sign changes", "no sign change"))
  st
}
.wm_count_finish <- function(out, st) {
  cal <- st$cal; at <- .count_at(st$l, st$y, cal$s_hat)
  if (identical(cal$flag, "no excess variance")) at[["phi"]] <- 0
  cal$a <- at[["a"]]; cal$phi_hat <- at[["phi"]]; cal$sd_after <- cal$s_hat * cal$sd_before
  out$count <- list(a = at[["a"]], b = cal$s_hat * st$b, phi = at[["phi"]]); out$calibration <- cal
  out
}
.wm_haven_count <- function(out, X, y, base) {
  st <- .wm_count_setup(out, X, y, base)
  if (st$ok) st <- .wm_count_root(st, out, t(vapply(seq_len(out$wm$Rc), function(r) .wm_count_r(st, out, r), numeric(length(st$grid$s)))))
  .wm_count_finish(out, st)
}
