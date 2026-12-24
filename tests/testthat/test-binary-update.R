## wm_haven(expand = TRUE), binary outcome: one product or square of two standardized covariates may be added to the
## calibrated log odds of the working model. The ridge fit and its calibration are not refitted.

.bin_data <- function(n, seed, product = TRUE) {
  set.seed(seed); X <- matrix(rnorm(n * 5L), n, 5L, dimnames = list(NULL, paste0("x", 1:5))); X <- cbind(X, b = rbinom(n, 1, 0.4))
  eta <- 0.6 * X[, 1] - 0.4 * X[, 4] + if (product) 1.6 * X[, 2] * X[, 3] else 0
  list(X = X, y = rbinom(n, 1, plogis(eta)))
}

test_that("the update is opt-in, finds a planted product on the logit scale and leaves the calibrated fit alone", {
  d <- .bin_data(500L, 41); f0 <- cvvar:::.wm_fit(wm_haven(), d$X, d$y, TRUE, 3); f1 <- cvvar:::.wm_fit(wm_haven(expand = TRUE), d$X, d$y, TRUE, 3)
  expect_null(f0$expand_binary); ex <- f1$expand_binary
  expect_true(ex$active); expect_identical(sort(as.integer(ex$pair)), 2:3); expect_gt(ex$gain, 0)
  expect_equal(f1$theta, f0$theta); expect_equal(f1$calibration, f0$calibration); expect_equal(f1$ridge, f0$ridge)
  eta <- f1$theta[1] + drop(d$X %*% f1$theta[-1])                             # the fitted event rate is still the observed one
  expect_lt(abs(mean(plogis(eta + cvvar:::.wm_binary_extra(ex, d$X))) - mean(d$y)), 1e-6)
  expect_equal(cvvar:::.wm_binary_extra(ex, d$X), cvvar:::haven_binary_eta(c(ex, list(p = ncol(d$X))), d$X, eta) - eta)
  ## additive log odds: nothing is added, and the draws are the draws without the option
  a <- .bin_data(500L, 42, product = FALSE); g0 <- cvvar:::.wm_fit(wm_haven(), a$X, a$y, TRUE, 3); g1 <- cvvar:::.wm_fit(wm_haven(expand = TRUE), a$X, a$y, TRUE, 3)
  expect_false(g1$expand_binary$active); expect_identical(g1$expand_binary$reason, "penalty")
  expect_identical(cvvar:::.wm_synthetic(g1, 100L, 3, 2L), cvvar:::.wm_synthetic(g0, 100L, 3, 2L))
})

test_that("a draw has the term in its log odds", {
  d <- .bin_data(500L, 41); f0 <- cvvar:::.wm_fit(wm_haven(), d$X, d$y, TRUE, 3); f1 <- cvvar:::.wm_fit(wm_haven(expand = TRUE), d$X, d$y, TRUE, 3); ex <- f1$expand_binary
  s1 <- cvvar:::.wm_synthetic(f1, 300L, 3, 1L); s0 <- cvvar:::.wm_synthetic(f0, 300L, 3, 1L)
  expect_identical(s1$X, s0$X); expect_false(identical(s1$y, s0$y))          # the same covariates, other outcomes
  expect_equal(cvvar:::.wm_synthetic_r(f1, 300L, 3, 1L), s1)
  ## an intercept shift alone is the draw of the shifted intercept
  fa <- f0; fa$expand_binary <- list(active = TRUE, pair = c(1L, 2L), mu = c(0, 0), sd = c(1, 1), center = 0, scale = 1, a = 0.7, b = 0)
  fb <- f0; fb$theta[1] <- fb$theta[1] + 0.7
  expect_identical(cvvar:::.wm_synthetic(fa, 200L, 3, 4L), cvvar:::.wm_synthetic(fb, 200L, 3, 4L))
  ## the term's two coefficients are recovered from a large draw
  big <- cvvar:::.wm_synthetic(f1, 40000L, 3, 5L); eta <- f1$theta[1] + drop(big$X %*% f1$theta[-1])
  H <- (((big$X[, ex$pair[1]] - ex$mu[1]) / ex$sd[1]) * ((big$X[, ex$pair[2]] - ex$mu[2]) / ex$sd[2]) - ex$center) / ex$scale
  cf <- unname(coef(glm(big$y ~ H, offset = eta, family = binomial())))
  expect_lt(abs(cf[1] - ex$a), 0.1); expect_lt(abs(cf[2] - ex$b), 0.12)
})

## wm_haven(expand = TRUE, refit = TRUE): with a term chosen, the ridge fit is done again with the term among its
## covariates and the slope of the whole index is calibrated; nothing changes when no term was chosen.

test_that("refit needs expand, and without a chosen term the working model is the one without refit", {
  expect_error(wm_haven(refit = TRUE), "expand")
  expect_identical(wm_haven(expand = TRUE, refit = FALSE), wm_haven(expand = TRUE)); expect_true(wm_haven(expand = TRUE, refit = TRUE)$refit)
  a <- .bin_data(500L, 42, product = FALSE)
  g1 <- cvvar:::.wm_fit(wm_haven(expand = TRUE), a$X, a$y, TRUE, 3); g2 <- cvvar:::.wm_fit(wm_haven(expand = TRUE, refit = TRUE), a$X, a$y, TRUE, 3)
  expect_false(g2$expand_binary$active); expect_identical(g2$calibration$joint$status, "inactive")
  expect_identical(g2$theta, g1$theta); expect_identical(g2$expand_binary, g1$expand_binary); expect_identical(g2$ridge, g1$ridge)
  c2 <- g2$calibration; c2$joint <- NULL; expect_identical(c2, g1$calibration)
  expect_identical(cvvar:::.wm_synthetic(g2, 100L, 3, 2L), cvvar:::.wm_synthetic(g1, 100L, 3, 2L))
})

test_that("with a chosen term the fit and the calibration are done again on the whole index", {
  d <- .bin_data(500L, 41); p <- ncol(d$X)
  f1 <- cvvar:::.wm_fit(wm_haven(expand = TRUE), d$X, d$y, TRUE, 3); f2 <- cvvar:::.wm_fit(wm_haven(expand = TRUE, refit = TRUE), d$X, d$y, TRUE, 3)
  ex1 <- f1$expand_binary; ex2 <- f2$expand_binary; cal <- f2$calibration; jn <- cal$joint
  expect_identical(jn$status, "joint"); expect_true(ex2$active)
  expect_identical(ex2[c("pair", "mu", "sd", "center", "scale")], ex1[c("pair", "mu", "sd", "center", "scale")])   # the same term, as it was chosen
  expect_identical(ex2$a, 0); expect_identical(f2$ridge, f1$ridge)
  expect_equal(jn$first$s, f1$calibration$s); expect_equal(unlist(jn$offset[c("a", "b")]), c(a = ex1$a, b = ex1$b))
  ## the law is a(t) + t (X b + c Z) with (b, c) the ridge fit to the covariates and the term, penalty chosen again
  z <- cvvar:::.wm_binary_feature(ex1, d$X)
  rg <- cvvar:::.ridge_binary(cbind(d$X, z), d$y, 5L, 5L, cvvar:::task_seed(3, "wm_ridge"))
  expect_equal(f2$ridge_joint, rg); t <- cal$s
  expect_equal(f2$theta[-1], t * rg$theta[1 + seq_len(p)]); expect_equal(ex2$b, t * rg$theta[p + 2])
  eta <- f2$theta[1] + drop(d$X %*% f2$theta[-1]) + cvvar:::.wm_binary_extra(ex2, d$X)
  expect_lt(abs(mean(plogis(eta)) - mean(d$y)), 1e-8)                        # the observed event rate
  expect_equal(eta - f2$theta[1], t * (drop(d$X %*% rg$theta[1 + seq_len(p)]) + rg$theta[p + 2] * z))
  expect_equal(cal$sd_after, sd(eta)); expect_equal(cal$lambda, rg$lambda)
  ## the target is the expanded model's CV Brier score on the data (covariates and the term, the new fit's penalty); the first calibration's was the covariates' alone
  fo <- cvvar:::.wm_sfold(d$y, cvvar:::task_seed(3, "wm_obs_cv")); expect_equal(cal$B_obs, cvvar:::.wm_cvb(cbind(d$X, z), d$y, fo, rg$lambda))
  expect_equal(jn$first$B_obs, f1$calibration$B_obs); expect_false(isTRUE(all.equal(cal$B_obs, f1$calibration$B_obs)))
  expect_false(isTRUE(all.equal(f2$theta[-1], f1$theta[-1])))                # the covariates' slopes moved
  ## the calibration equation holds at the returned factor: the Brier score of the ridge fit to the covariates and the term
  expect_true(any(abs(jn$crossings - t) < 1e-12)); expect_lt(abs(cal$B_M_s - cal$B_obs), 0.25 * diff(range(cal$grid)))
  expect_true(is.finite(jn$offset$B_M))
  ## a draw has these log odds: its covariates are the draw without the option, and a large draw gives the coefficients back
  s2 <- cvvar:::.wm_synthetic(f2, 300L, 3, 1L); s1 <- cvvar:::.wm_synthetic(f1, 300L, 3, 1L)
  expect_identical(s2$X, s1$X); expect_equal(cvvar:::.wm_synthetic_r(f2, 300L, 3, 1L), s2)
  big <- cvvar:::.wm_synthetic(f2, 40000L, 3, 5L); eb <- f2$theta[1] + drop(big$X %*% f2$theta[-1]); H <- cvvar:::.wm_binary_feature(ex2, big$X)
  cf <- unname(coef(glm(big$y ~ H, offset = eb, family = binomial()))); expect_lt(abs(cf[1]), 0.1); expect_lt(abs(cf[2] - ex2$b), 0.12)
})

test_that("the calibration task with a term in the index equals its R code, and without one is the task it was", {
  d <- .bin_data(300L, 43); f <- cvvar:::.wm_fit(wm_haven(expand = TRUE), d$X, d$y, TRUE, 5, calibrate = FALSE); st <- f$cal_setup
  ex <- list(pair = c(2L, 3L), mu = c(0.1, -0.2), sd = c(0.9, 1.1), center = 0.05, scale = 0.8, a = 0.3, b = 0.7)
  for (r in 1:3) {
    expect_equal(cvvar:::.wm_cal_r(st, f, r, f$wm$s_grid), cvvar:::.wm_cal_r_r(st, f, r, f$wm$s_grid))
    st2 <- st; st2$ex <- ex
    v <- cvvar:::.wm_cal_r(st2, f, r, f$wm$s_grid); expect_equal(v, cvvar:::.wm_cal_r_r(st2, f, r, f$wm$s_grid))
    expect_false(isTRUE(all.equal(v, cvvar:::.wm_cal_r(st, f, r, f$wm$s_grid))))
    st3 <- st2; st3$ex$fit <- TRUE                                             # the term also in the ridge fit that is scored
    w <- cvvar:::.wm_cal_r(st3, f, r, f$wm$s_grid); expect_equal(w, cvvar:::.wm_cal_r_r(st3, f, r, f$wm$s_grid)); expect_false(isTRUE(all.equal(w, v)))
  }
})

test_that("haven_runs() takes the refitted working model, records what was done, and leaves the observed part as it was", {
  d <- .bin_data(300L, 41); df <- data.frame(d$X, y = d$y); X <- df[, seq_len(ncol(d$X))]
  m <- list(glm = as_cv_model(glm(y ~ ., data = df, family = binomial()), df))
  call <- function(w, ...) haven_runs(m, X, df$y, design = cv_design(5L), metric = c("brier", "auc"), R = 4L, aux_runs = 2L, B = 8L, RQ = 9L, seed = 5L, keep_first = 8L, wm = w, ...)
  r1 <- call(wm_haven(expand = TRUE)); r2 <- call(wm_haven(expand = TRUE, refit = TRUE))
  expect_identical(r2$wm, "haven, expanded mean, joint refit"); expect_identical(r1$wm, "haven, expanded mean")
  expect_true(r1$working_model$expand_binary$active); expect_identical(r2$working_model$calibration$joint$status, "joint")
  expect_identical(r2$working_model$expand_binary$a, 0); expect_null(r1$working_model$calibration$joint)
  expect_equal(r2$full, r1$full); expect_equal(r2$obs, r1$obs)                 # the report and the half-sample sweeps do not depend on the working model
  s1 <- haven_score(r1)$lines; s2 <- haven_score(r2)$lines
  expect_equal(s2$estimate, s1$estimate); expect_equal(s2$W, s1$W)
  expect_false(isTRUE(all.equal(s2$kappa, s1$kappa))); expect_true(all(is.finite(s2$variance))); expect_gt(length(s2$variance), 0L)
  ## a working model fitted without the refit is not taken for it
  expect_error(call(wm_haven(expand = TRUE, refit = TRUE), working_model = r1$working_model), "working_model")
})
