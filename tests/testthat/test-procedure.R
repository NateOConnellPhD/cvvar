## The CV procedure is whatever was run: R runs of K-fold CV, reported as their mean. HAVEN makes aux_runs runs (2 by
## default) on every half of a split and on every synthetic dataset and its halves, and corrects the squares of their
## means so that the half-sample statistic and the working model's ratio are those of the mean of R runs. With
## aux_runs = R every block runs the whole procedure and nothing is corrected.

proc_data <- function() {
  set.seed(31); n <- 100
  df <- data.frame(x1 = rnorm(n), x2 = rnorm(n), x3 = rnorm(n)); df$y <- factor(rbinom(n, 1, plogis(0.9 * df$x1 - 0.4 * df$x2)), levels = 0:1); df
}
proc_models <- function(df) list(glm = as_cv_model(glm(y ~ ., binomial, data = df), df),
                                 cart = as_cv_model(rpart::rpart(y ~ ., data = df, method = "class", control = rpart::rpart.control(minsplit = 8, cp = 0.01)), df))

## The estimator written from its definition, in plain R, for one model and metric: the report runs, the runs on the
## halves of each sweep (B x 2 x L), on each synthetic dataset (q x L) and on its halves (q x 2 x L).
reference_haven <- function(report, obs, full, half) {
  R0 <- length(report); L <- dim(obs)[3]; cc <- 1 / L - 1 / R0; q <- nrow(full)
  rv <- function(M) apply(M, 1, stats::var)
  xo <- apply(obs, 1:2, mean); do <- apply(obs, 1:2, stats::var)
  w <- (xo[, 1] - xo[, 2])^2 / 2 - cc * (do[, 1] + do[, 2]) / 2
  ratio <- function(i) {
    Fm <- rowMeans(full[i, , drop = FALSE]); dF <- rv(full[i, , drop = FALSE])
    xh <- apply(half[i, , , drop = FALSE], 1:2, mean); dh <- rowMeans(apply(half[i, , , drop = FALSE], 1:2, stats::var))
    M <- rowMeans(xh); U <- (xh[, 1] - xh[, 2])^2 / 2
    z <- (1 + stats::cor(Fm, M)^2) / 2
    A <- stats::var(Fm) - cc * mean(dF); D <- z * 2 * stats::var(M) + (1 - z) * mean(U) - cc * mean(dh)
    list(z = z, A = A, D = D, k = A / D, H = ((Fm - mean(Fm))^2 - cc * dF) / A - (z * 2 * (M - mean(M))^2 + (1 - z) * U - cc * dh) / D)
  }
  f <- ratio(seq_len(q)); del <- vapply(seq_len(q), function(j) ratio(seq_len(q)[-j])$k, 0)
  jk <- q * f$k - (q - 1) * mean(del)
  list(w = w, W = mean(w), zeta = f$z, A = f$A, D = f$D, plain = f$k, jackknife = jk, V = mean(w) * jk,
       mc_sweep = stats::var(w) / (length(w) * mean(w)^2), mc_synthetic = stats::var(f$H) / q)
}

test_that("the corrected moments reproduce the worked example", {
  ## R0 = 20 report runs, two runs on each half: four sweeps (A1, A2, B1, B2) and six synthetic datasets
  ## (full1, full2, A1, A2, B1, B2), in hundredths
  X <- rbind(c(80, 60, 40, 30), c(50, 70, 50, 70), c(45, 50, 80, 75), c(40, 30, 55, 55)) / 100
  Y <- rbind(c(55, 61, 52, 60, 60, 62), c(70, 74, 85, 81, 59, 67), c(40, 44, 50, 40, 38, 40),
             c(61, 59, 41, 49, 80, 74), c(46, 51, 66, 62, 26, 33), c(50, 48, 47, 51, 74, 78)) / 100
  obs <- aperm(array(X, c(4, 2, 2)), c(1, 3, 2)); half <- aperm(array(Y[, 3:6], c(6, 2, 2)), c(1, 3, 2))
  g <- reference_haven(rep(c(0.55, 0.65), 10), obs, Y[, 1:2], half)
  expect_equal(g$w, c(0.055625, -0.009, 0.0444375, 0.018875), tolerance = 1e-12)
  expect_equal(c(g$W, g$zeta, g$A, g$D, g$plain, g$jackknife, g$V, g$mc_sweep, g$mc_synthetic),
               c(0.027484375, 0.881573392521238, 0.011025416666667, 0.024876277666486, 0.443210066010814, 0.513584535155102,
                 0.014115549958404, 0.274089247609656, 0.039695208621164), tolerance = 1e-11)
  ## the package's ratio, with the corrections of the squares
  cc <- 1 / 2 - 1 / 20; v2 <- function(a, b) (a - b)^2 / 2
  pr <- cvvar:::.paired_ratio(rowMeans(Y[, 1:2]), rowMeans(Y[, 3:4]), rowMeans(Y[, 5:6]), cc * v2(Y[, 1], Y[, 2]), cc * (v2(Y[, 3], Y[, 4]) + v2(Y[, 5], Y[, 6])) / 2)
  expect_equal(c(pr$zeta, pr$A, pr$D, pr$kt, pr$khat_raw, stats::var(pr$e) / 6), c(g$zeta, g$A, g$D, g$plain, g$jackknife, g$mc_synthetic), tolerance = 1e-12)
  expect_true(pr$jack_ok)
  ## over every pair of runs kept from each of two blocks' 20 runs, the corrected contrast averages to the contrast of
  ## the 20-run means
  x <- (1:20)^2 / 400; y <- (1:20) / 25; ii <- utils::combn(20, 2)
  xm <- colMeans(matrix(x[ii], 2)); ym <- colMeans(matrix(y[ii], 2)); xs <- v2(x[ii[1, ]], x[ii[2, ]]); ys <- v2(y[ii[1, ]], y[ii[2, ]])
  expect_equal(mean((outer(xm, ym, "-")^2 - cc * outer(xs, ys, "+")) / 2), (mean(x) - mean(y))^2 / 2, tolerance = 1e-12)
})

test_that("two runs on every half and synthetic dataset by default, kept run by run", {
  skip_if_not_installed("rpart")
  df <- proc_data(); ms <- proc_models(df); X <- df[, 1:3]
  go <- function(R, ...) haven_runs(ms, X, df$y, design = cv_design(5L), metric = c("brier", "auc"), R = R, B = 6L, RQ = 5L, layers = 10L, S = 3L, seed = 9L, ...)
  r2 <- go(6L); r1 <- go(1L); r6 <- go(6L, aux_runs = 6L)
  expect_identical(r2$aux_runs, 2L); expect_identical(r6$aux_runs, 6L); expect_identical(r1$aux_runs, 1L)
  expect_identical(dim(r2$full$est)[1], 6L)                                    # the report keeps its R runs
  for (k in 1:2) {
    sw <- r2$sweeps[[k]]
    expect_identical(dim(sw$est_runs), c(dim(sw$est), 2L))
    expect_equal(sw$est, apply(sw$est_runs, 1:4, mean), tolerance = 1e-14)
    ## run 1 on a block is the run a one-run procedure makes on it; run 2 has its own partition; and the two are the
    ## first two of the runs made with aux_runs = 6
    expect_identical(unname(sw$est_runs[, , , , 1]), unname(r1$sweeps[[k]]$est))
    expect_false(isTRUE(all.equal(sw$est_runs[, , , , 2], sw$est_runs[, , , , 1])))
    expect_identical(unname(sw$est_runs), unname(r6$sweeps[[k]]$est_runs[, , , , 1:2]))
    expect_identical(unname(sw$n_null), unname(apply(sw$n_null_runs, 1:4, sum)))
  }
  sy <- r2$synthetic
  expect_equal(sy$full_est, apply(sy$full_est_runs, 1:3, mean), tolerance = 1e-14)
  expect_equal(sy$half_est, apply(sy$half_est_runs, 1:4, mean), tolerance = 1e-14)
  expect_identical(unname(sy$full_est_runs[, , , 1]), unname(r1$synthetic$full_est))
  expect_identical(unname(sy$half_est_runs), unname(r6$synthetic$half_est_runs[, , , , 1:2]))
  ## each run's contributions on the halves, and a half's s2 from their average over the runs
  sw <- r2$sweeps[[1]]
  expect_identical(dim(sw$run_contrib)[1:2], c(2L, 6L)); expect_null(sw[["contrib"]])
  avg <- (sw$run_contrib[1, , , , "glm", "brier"] + sw$run_contrib[2, , , , "glm", "brier"]) / 2
  expect_equal(unname(sw$s2[, , "glm", "brier"]), unname(apply(avg, 1:2, stats::var)), tolerance = 1e-12)
  expect_identical(unname(sw$run_contrib), unname(r6$sweeps[[1]]$run_contrib))
  ## with more than two runs: the average over all of them, and the later runs' sums per observation
  s6 <- r6$sweeps[[1]]
  expect_equal(unname(s6$s2[, , "glm", "brier"]), unname(apply(s6$contrib[, , , "glm", "brier"], 1:2, stats::var)), tolerance = 1e-12)
  expect_identical(unname(s6$obs_rest$count_fit[, "glm", "brier"] + s6$obs_rest$count_null[, "glm", "brier"]), unname(4L * s6$obs_count[, "glm", "brier"]))
  expect_null(r1$sweeps[[1]]$est_runs); expect_null(r1$synthetic$full_est_runs)
  expect_error(go(6L, aux_runs = 1L), "between 2 and R"); expect_error(go(6L, aux_runs = 7L), "between 2 and R"); expect_error(go(1L, aux_runs = 2L), "must be 1")
})

test_that("one model in the R path keeps what the engine keeps", {
  skip_if_not_installed("rpart")
  df <- proc_data(); ms <- proc_models(df)["cart"]; X <- df[, 1:3]
  go <- function() haven_runs(ms, X, df$y, design = cv_design(5L), metric = c("brier", "auc"), R = 4L, aux_runs = 4L, B = 5L, RQ = 5L, seed = 9L, keep_first = 5L)
  a <- go(); op <- options(cvvar.engine = FALSE); on.exit(options(op)); b <- go()
  for (f in c("est_runs", "s2_runs", "run_contrib", "contrib", "obs_sum", "obs_rest")) expect_equal(b$sweeps[[1]][[f]], a$sweeps[[1]][[f]], tolerance = 1e-12, label = f)
  expect_equal(haven_score(b, aux_runs = 2L)$lines, haven_score(a, aux_runs = 2L)$lines, tolerance = 1e-10)
})

test_that("the lines are the estimator of the definition, at two runs and at all R, from the same fits", {
  skip_if_not_installed("rpart")
  df <- proc_data(); ms <- proc_models(df); X <- df[, 1:3]
  r <- haven_runs(ms, X, df$y, design = cv_design(5L), metric = c("brier", "auc"), R = 5L, aux_runs = 5L, B = 8L, RQ = 9L, seed = 4L, keep_first = 8L)
  r2 <- haven_runs(ms, X, df$y, design = cv_design(5L), metric = c("brier", "auc"), R = 5L, B = 8L, RQ = 9L, seed = 4L, keep_first = 8L)
  s5 <- haven_score(r); s2 <- haven_score(r, aux_runs = 2L)
  expect_equal(haven_score(r2)$lines, s2$lines, tolerance = 1e-12)             # two runs fitted alone, or the first two of five
  sw <- r$sweeps[[1]]; sy <- r$synthetic
  for (L in c(2L, 5L)) for (d in (if (L == 2L) s2 else s5)$details) {
    if (!d$exists) next
    l <- d$model; m <- d$metric; q <- seq_len(L)
    g <- reference_haven(r$full$est[, l, m], array(sw$est_runs[, , l, m, q], c(8, 2, L)), matrix(sy$full_est_runs[, l, m, q], 9, L), array(sy$half_est_runs[, , l, m, q], c(9, 2, L)))
    expect_identical(d$aux_runs, L); expect_equal(d$correction, 1 / L - 1 / 5)
    expect_equal(d$w, g$w, tolerance = 1e-10); expect_equal(c(d$W, d$zeta, d$A, d$D, d$kappa_tilde, d$kappa_jack), c(g$W, g$zeta, g$A, g$D, g$plain, g$jackknife), tolerance = 1e-10)
    expect_equal(d$V_haven, d$W * d$kappa_hat, tolerance = 1e-14)
    expect_equal(unname(d$df_terms[c("monte_carlo_W", "monte_carlo_kappa")]), c(g$mc_sweep, g$mc_synthetic), tolerance = 1e-10)
    expect_equal(d$df, max(1, 2 / sum(d$df_terms[c("monte_carlo_W", "monte_carlo_kappa", "sampling_W")])), tolerance = 1e-14)
    ## the C++ scorer against the R code
    rr <- cvvar:::.score_line_r(r, l, m, 8L, 9L, 0.05, L)
    for (f in c("V_haven", "df", "lower", "upper", "theta", "W", "kappa_hat")) expect_equal(rr[[f]], d[[f]], tolerance = 1e-12, label = f)
  }
  ## at two runs of five the squares are corrected, so sweeps can be negative and are kept; at five of five they are
  ## half squared differences
  expect_true(all(unlist(lapply(s5$details, `[[`, "w")) >= 0))
  expect_error(haven_score(r, aux_runs = 3L), "needs each run's contributions")
  expect_error(haven_score(r, aux_runs = 6L), "between 2 and the 5 runs")
})

test_that("every line takes the derived critical value: with all R runs at no run share, with two runs at the share removed", {
  ## the closed forms at 100 splits and two runs on each half
  cr <- cvvar:::.derived_critical(100, 2, 0.15, 0.084118)
  expect_equal(c(cr$a, cr$b, cr$c, cr$c1), c(3.93614299, -3.74920739, 0.12476758, 1.20623724), tolerance = 1e-7)
  expect_equal(cr$crit, sqrt((cr$a + cr$b * 0.15 + cr$c * 0.15^2) * (1 + cr$c1 * 0.084118) / 0.85), tolerance = 1e-14)
  expect_equal(cr$crit, 2.09177, tolerance = 1e-5)
  ## with nothing removed by the run correction and exact pieces it is the t quantile at the number of splits
  expect_equal(cvvar:::.derived_critical(50, 2, 0, 0)$crit, stats::qt(0.975, 50), tolerance = 1e-14)
  expect_equal(cvvar:::.derived_critical(50, 3, 0, 0, alpha = 0.1)$crit, stats::qt(0.95, 50), tolerance = 1e-14)
  ## the third coefficient depends on the runs on each half through the degrees of freedom of the correction, 2 B (L - 1)
  expect_gt(cvvar:::.derived_critical(100, 2, 0.3, 0)$c, cvvar:::.derived_critical(100, 4, 0.3, 0)$c)
  ## with no run share the runs on each half do not enter, and the value is t_B sqrt(1 + c1 s2)
  expect_equal(cvvar:::.derived_critical(100, 20, 0, 0.3)$crit, cvvar:::.derived_critical(100, 2, 0, 0.3)$crit, tolerance = 1e-14)
  expect_equal(cvvar:::.derived_critical(100, 20, 0, 0.3)$crit, stats::qt(0.975, 100) * sqrt(1 + 1.20623724 * 0.3), tolerance = 1e-8)
  expect_equal(cvvar:::.derived_critical(100, 20, 0, 0.3)$crit, 2.3153, tolerance = 1e-4)

  skip_if_not_installed("rpart")
  df <- proc_data(); ms <- proc_models(df); X <- df[, 1:3]
  r <- haven_runs(ms, X, df$y, design = cv_design(5L), metric = c("brier", "auc"), R = 5L, aux_runs = 5L, B = 8L, RQ = 9L, seed = 4L, keep_first = 8L)
  s5 <- haven_score(r); s2 <- haven_score(r, aux_runs = 2L); s2t <- haven_score(r, aux_runs = 2L, critical = "t"); s5t <- haven_score(r, critical = "t")
  expect_error(haven_score(r, critical = "z"), "should be one of")
  ## all five runs on each half: nothing is corrected, the run share is 0 and the critical value is the t quantile at
  ## the 8 splits times sqrt(1 + c1 s2); the interval is formed by the interval code at that value, and the t interval
  ## is kept beside it
  L5 <- s5$lines[s5$lines$exists, ]; a8 <- stats::qt(0.975, 8)^2; c8 <- 1 / 4 + a8 * 9 / (4 * (8 + a8)); n5 <- 0L
  expect_true(nrow(L5) > 0 && all(L5$interval == "derived")); expect_identical(L5$run_share, rep(0, nrow(L5)))
  for (d in s5$details) {
    if (!d$exists) next
    n5 <- n5 + 1L; s2d <- sum(d$df_terms[c("monte_carlo_kappa", "sampling_W")])
    expect_equal(d$crit, sqrt(a8 * (1 + c8 * s2d)), tolerance = 1e-10); expect_equal(d$t, stats::qt(0.975, d$df), tolerance = 1e-12)
    x <- cvvar:::.line_inputs(r, d$model, d$metric, 8L, 9L, 5L)
    e <- cvvar:::.interval_line_r(r, d$metric, d, x$H, x$s2, d$W, FALSE, 0.05, crit = d$crit)
    expect_equal(c(d$lower, d$upper), c(e$lower, e$upper), tolerance = 1e-12)
  }
  expect_gt(n5, 0L)
  expect_equal(s5t$lines$lower, s5$lines$lower_t); expect_equal(s5t$lines$upper, s5$lines$upper_t)
  expect_true(all(s5t$lines$interval[s5t$lines$exists] == "t")); expect_equal(s5t$lines$crit[s5t$lines$exists], stats::qt(0.975, s5t$lines$df[s5t$lines$exists]), tolerance = 1e-12)
  same5 <- setdiff(names(s5$lines), c("lower", "upper", "crit", "interval")); expect_equal(s5t$lines[same5], s5$lines[same5])
  ## two of the five runs: P, C and u from the stored runs, the critical value from the closed forms, and the interval
  ## formed by the interval code at that critical value
  sw <- r$sweeps[[1]]; n2 <- 0L
  for (d in s2$details) {
    if (!d$exists) next
    n2 <- n2 + 1L; l <- d$model; m <- d$metric
    Er <- array(sw$est_runs[, , l, m, 1:2], c(8, 2, 2)); H <- rowMeans(Er, dims = 2L); dv <- apply(Er, c(1, 2), stats::var)
    P <- mean((H[, 1] - H[, 2])^2 / 2); C <- (1 / 2 - 1 / 5) * mean((dv[, 1] + dv[, 2]) / 2)
    expect_equal(d$W, P - C, tolerance = 1e-10); expect_equal(d$run_share, C / P, tolerance = 1e-10)
    cr <- cvvar:::.derived_critical(8, 2, C / P, sum(d$df_terms[c("monte_carlo_kappa", "sampling_W")]))
    expect_identical(d$interval, "derived"); expect_equal(d$crit, cr$crit, tolerance = 1e-10)
    expect_equal(d$t, stats::qt(0.975, d$df), tolerance = 1e-12)                       # the t quantile is kept beside it
    x <- cvvar:::.line_inputs(r, l, m, 8L, 9L, 2L)
    e <- cvvar:::.interval_line_r(r, m, d, x$H, x$s2, d$W, FALSE, 0.05, crit = cr$crit)
    expect_equal(c(d$lower, d$upper), c(e$lower, e$upper), tolerance = 1e-12)
    et <- cvvar:::.interval_line_r(r, m, d, x$H, x$s2, d$W, FALSE, 0.05)
    expect_equal(c(d$lower_t, d$upper_t), c(et$lower, et$upper), tolerance = 1e-12)
    if (identical(d$scale, "raw (scale undefined)")) expect_equal((d$upper - d$lower) / 2, cr$crit * sqrt(d$V_haven), tolerance = 1e-10)
  }
  expect_gt(n2, 0L)
  ## the rule switched off gives every line its t interval, and changes nothing else
  expect_equal(s2t$lines$lower, s2$lines$lower_t); expect_equal(s2t$lines$upper, s2$lines$upper_t)
  expect_true(all(s2t$lines$interval[s2t$lines$exists] == "t"))
  same <- setdiff(names(s2$lines), c("lower", "upper", "crit", "interval"))
  expect_equal(s2t$lines[same], s2$lines[same])
})

test_that("the report runs' spread enters nothing, and a null fit enters like any other value", {
  df <- proc_data()
  h <- haven(list(glm = glm(y ~ ., binomial, data = df)), df, K = 5L, R = 4L, B = 10L, RQ = 12L, metric = c("brier", "auc"), seed = 2L, keep_runs = TRUE)
  for (d in h$details) expect_true(d$N_hat > 0)                                # the split noise of one run is reported
  r2 <- h$runs; fe <- r2$full$est; mu <- apply(fe, 2:3, mean); r2$full$est[] <- sweep(3 * sweep(fe, 2:3, mu), 2:3, mu, "+")
  s2 <- haven_score(r2)
  expect_false(isTRUE(all.equal(s2$lines$split_noise, h$lines$split_noise)))
  expect_equal(s2$lines$variance, h$lines$variance, tolerance = 1e-13); expect_equal(s2$lines$df, h$lines$df, tolerance = 1e-13)
  ## null flags are reported and change nothing
  r3 <- h$runs; r3$sweeps[[1]]$n_null_runs[1:3, 1, , , 1] <- 1L; s3 <- haven_score(r3)
  expect_true(all(s3$lines$null_runs)); expect_false(any(h$lines$null_runs))
  expect_identical(s3$lines[, c("variance", "lower", "upper", "df", "scale")], h$lines[, c("variance", "lower", "upper", "df", "scale")])
})

test_that("runs that hold one K-fold per half are not scored as an R-run procedure", {
  df <- proc_data()
  r <- haven_runs(proc_models(df)["glm"], df[, 1:3], df$y, design = cv_design(5L), metric = "brier", R = 2L, B = 5L, RQ = 5L, seed = 1L)
  old <- r; old$aux_runs <- NULL                                               # as made before 0.0.0.9003
  expect_error(haven_score(old), "single K-fold on each half-sample")
  v3 <- r; v3$aux_runs <- NULL; v3$procedure_runs <- 2L                        # as made by 0.0.0.9003: all R runs on every block
  expect_identical(haven_score(v3)$lines, haven_score(r)$lines)
  r1 <- haven_runs(proc_models(df)["glm"], df[, 1:3], df$y, design = cv_design(5L), metric = "brier", R = 1L, B = 5L, RQ = 5L, seed = 1L)
  r1$aux_runs <- NULL; expect_silent(haven_score(r1))                          # one run is one run in every version
})

test_that("a working model fitted by an earlier call is used again", {
  df <- proc_data(); ms <- proc_models(df); X <- df[, 1:3]
  go <- function(m, ...) haven_runs(m, X, df$y, design = cv_design(5L), metric = "brier", R = 2L, B = 4L, RQ = 5L, seed = 9L, ...)
  a <- go(ms["glm"]); b <- go(ms["cart"], working_model = a$working_model); b0 <- go(ms["cart"])
  expect_identical(b$synthetic$full_est_runs, b0$synthetic$full_est_runs); expect_identical(b$sweeps[[1]]$est_runs, b0$sweeps[[1]]$est_runs)
  expect_error(haven_runs(ms["cart"], X, df$y, design = cv_design(5L), metric = "brier", R = 2L, B = 4L, RQ = 5L, seed = 10L, working_model = a$working_model), "was not fitted")
})

test_that("fold_seed speaks for the first run unless it takes the run", {
  df <- proc_data(); ms <- proc_models(df)["glm"]; X <- df[, 1:3]
  go <- function(fs) haven_runs(ms, X, df$y, design = cv_design(5L), metric = "brier", R = 2L, B = 4L, RQ = 4L, seed = 9L, fold_seed = fs)
  base <- go(NULL)
  f4 <- go(function(stage, N, i, j) if (stage == "half") 1000L + 2L * i + j else NULL)
  expect_false(isTRUE(all.equal(f4$sweeps[[1]]$est_runs[, , , , 1], base$sweeps[[1]]$est_runs[, , , , 1])))     # run 1: the given seeds
  expect_identical(f4$sweeps[[1]]$est_runs[, , , , 2], base$sweeps[[1]]$est_runs[, , , , 2])                    # run 2: the defaults
  expect_identical(f4$synthetic$full_est_runs, base$synthetic$full_est_runs)
  f5 <- go(function(stage, N, i, j, r) if (stage == "half") 1000L * r + 2L * i + j else NULL)
  expect_identical(f5$sweeps[[1]]$est_runs[, , , , 1], f4$sweeps[[1]]$est_runs[, , , , 1])
  expect_false(isTRUE(all.equal(f5$sweeps[[1]]$est_runs[, , , , 2], base$sweeps[[1]]$est_runs[, , , , 2])))
})

test_that("a null fit in the reported cross-validation marks every line and withholds the R squared interval", {
  nul <- array(FALSE, c(3, 1, 2), dimnames = list(NULL, "m", c("mse", "r2"))); nul[2, 1, ] <- TRUE
  runs <- list(full = list(null = nul))
  d <- list(exists = TRUE, lower = 0.1, upper = 0.4, lower_t = 0.12, upper_t = 0.38, interval = "derived")
  a <- cvvar:::.null_fit_line(runs, "m", "r2", d, "withhold")
  expect_true(a$null_fit); expect_identical(a$interval, "withheld")
  expect_true(is.na(a$lower) && is.na(a$upper) && is.na(a$lower_t) && is.na(a$upper_t))
  expect_equal(c(a$lower_flagged, a$upper_flagged), c(0.1, 0.4))
  b <- cvvar:::.null_fit_line(runs, "m", "mse", d, "withhold")              # another metric is marked and keeps its interval
  expect_true(b$null_fit); expect_identical(b$interval, "derived"); expect_equal(c(b$lower, b$upper), c(0.1, 0.4)); expect_true(is.na(b$lower_flagged))
  f <- cvvar:::.null_fit_line(runs, "m", "r2", d, "flag")                   # marked, and the interval is issued
  expect_true(f$null_fit); expect_identical(f$interval, "derived"); expect_equal(c(f$lower, f$upper), c(0.1, 0.4))
  u <- cvvar:::.null_fit_line(runs, "m", "r2", modifyList(d, list(exists = FALSE)), "withhold")   # a line with no variance is left as it is
  expect_true(u$null_fit); expect_identical(u$interval, "derived")
  nul[] <- FALSE; runs$full$null <- nul
  g <- cvvar:::.null_fit_line(runs, "m", "r2", d, "withhold")
  expect_false(g$null_fit); expect_equal(c(g$lower, g$upper), c(0.1, 0.4)); expect_identical(g$interval, "derived")

  skip_if_not_installed("rpart")
  df <- proc_data(); ms <- proc_models(df); X <- df[, 1:3]
  r <- haven_runs(ms, X, df$y, design = cv_design(5L), metric = c("brier", "auc"), R = 5L, aux_runs = 5L, B = 8L, RQ = 9L, seed = 4L, keep_first = 8L)
  s <- haven_score(r); expect_error(haven_score(r, null_fit = "x"), "should be one of")
  expect_true(all(c("null_fit", "lower_flagged", "upper_flagged") %in% names(s$lines)))
  expect_identical(s$lines$null_fit, unname(mapply(function(l, m) any(r$full$null[, l, m] %in% TRUE), s$lines$model, s$lines$metric)))
  r1 <- r; r1$full$null[1, , ] <- TRUE; s1 <- haven_score(r1)               # a null fit in the first run of every model
  expect_true(all(s1$lines$null_fit)); expect_false(any(s1$lines$interval %in% "withheld"))    # no R squared here: every interval is issued
  expect_equal(s1$lines$lower, s$lines$lower); expect_equal(s1$lines$upper, s$lines$upper)
})

test_that("the synthetic cross-run products are kept on request and nothing else changes", {
  skip_if_not_installed("rpart")
  df <- proc_data(); ms <- proc_models(df); X <- df[, 1:3]
  go <- function(o = list()) { old <- options(o); on.exit(options(old)); haven_runs(ms, X, df$y, design = cv_design(5L), metric = c("brier", "auc"), R = 4L, aux_runs = 3L, B = 5L, RQ = 5L, seed = 9L, keep_first = 5L) }
  a <- go(); b <- go(list(cvvar.syn_cross = TRUE))
  new <- c("full_cross_all", "half_cross_all", "full_cross_first2", "half_cross_first2")
  expect_true(all(new %in% names(b$synthetic))); expect_false(any(new %in% names(a$synthetic)))
  strip <- function(z) { z$synthetic[new] <- NULL; z$seconds <- NULL; z$working_model$seconds <- NULL; z }
  expect_equal(strip(b), strip(a))
  expect_identical(dim(b$synthetic$full_cross_all), c(5L, length(ms), 2L)); expect_identical(dim(b$synthetic$half_cross_first2), c(5L, 2L, length(ms), 2L))
  expect_true(all(is.finite(b$synthetic$full_cross_all[b$synthetic$ok, , "brier"])))
  r <- go(list(cvvar.syn_cross = TRUE, cvvar.engine = FALSE))                # the R path gives the same products
  expect_equal(r$synthetic[new], b$synthetic[new])
})

test_that(".syn_cross() is the cross-run term of a block's proxy", {
  set.seed(5); N <- 30L; R <- 4L
  ctr <- lapply(seq_len(R), function(q) list(array(rnorm(N * 2), c(N, 1L, 2L)), array(rnorm(30), c(15L, 1L, 2L)), array(rnorm(30), c(15L, 1L, 2L))))
  z <- cvvar:::.syn_cross(ctr, "m", c("a", "b"))
  ref <- function(E) { U <- sweep(E, 2L, colMeans(E)); n <- nrow(E); L <- ncol(E); (if (L == 2L) sum(U[, 1] * U[, 2]) else (sum(rowSums(U)^2) - sum(U^2)) / (L * (L - 1))) / (n * (n - 1)) }
  E <- vapply(ctr, function(x) x[[1]][, 1, 2], numeric(N)); expect_equal(z$all[1, 1, 2], ref(E)); expect_equal(z$first2[1, 1, 2], ref(E[, 1:2]))
  E <- vapply(ctr, function(x) x[[3]][, 1, 1], numeric(15)); expect_equal(z$all[3, 1, 1], ref(E)); expect_equal(z$first2[3, 1, 1], ref(E[, 1:2]))
  ctr[[2]][[2]][3, 1, 1] <- NA; expect_true(is.na(cvvar:::.syn_cross(ctr, "m", c("a", "b"))$all[2, 1, 1]))
})
