## wm_haven(mixture = TRUE): the latent residuals of the continuous covariates are drawn with covariance C + D or
## C - D by a row sign, D found by a search over pairs. The default working model is unchanged.

.signmix_X <- function(n) {
  E <- matrix(rnorm(n * 6L), n, 6L); s <- 2 * rbinom(n, 1, 0.5) - 1
  X <- cbind(x1 = E[, 1], x2 = s * 0.8 * E[, 1] + 0.6 * E[, 2], x3 = E[, 3], x4 = s * 0.8 * E[, 3] + 0.6 * E[, 4], x5 = E[, 5], x6 = E[, 6], b = rbinom(n, 1, 0.4))
  X
}

test_that("the mixture is opt-in and the default working model is unchanged", {
  expect_false(wm_haven()$mixture); expect_identical(wm_haven()$name, "haven")
  expect_identical(wm_haven(mixture = TRUE)$name, "haven, covariance mixture")
  expect_identical(wm_haven(expand = TRUE, mixture = TRUE)$name, "haven, expanded mean, covariance mixture")
  set.seed(31); X <- .signmix_X(300L); y <- X[, 1] + X[, 1] * X[, 2] + rnorm(300L)
  f0 <- cvvar:::.wm_fit(wm_haven(), X, y, FALSE, 9)
  expect_null(f0$xgen$mix)
})

test_that("the mixture applies to a binary outcome's covariates and leaves the calibrated fit alone", {
  set.seed(43); X <- .signmix_X(400L); y <- rbinom(400L, 1, plogis(0.7 * X[, 1] - 0.5 * X[, 3]))
  f0 <- cvvar:::.wm_fit(wm_haven(), X, y, TRUE, 3); f1 <- cvvar:::.wm_fit(wm_haven(mixture = TRUE), X, y, TRUE, 3)
  expect_true(f1$xgen$mix$active); expect_equal(f1$theta, f0$theta); expect_equal(f1$calibration, f0$calibration)   # the calibration draws carry no mixture
  d1 <- cvvar:::.wm_synthetic(f1, 150L, 3, 2L); d0 <- cvvar:::.wm_synthetic(f0, 150L, 3, 2L); tc <- f1$xgen$cont_idx[f1$xgen$mix$j]
  expect_identical(d1$X[, -tc], d0$X[, -tc]); expect_false(isTRUE(all.equal(d1$X[, tc], d0$X[, tc])))
})

test_that("the search finds planted sign-mixture pairs and enters nothing for Gaussian covariates", {
  set.seed(32); X <- .signmix_X(300L); y <- X[, 1] + X[, 1] * X[, 2] + rnorm(300L)
  f1 <- cvvar:::.wm_fit(wm_haven(mixture = TRUE), X, y, FALSE, 9); mx <- f1$xgen$mix
  expect_true(mx$active)
  pr <- paste(pmin(mx$steps$first, mx$steps$second), pmax(mx$steps$first, mx$steps$second))
  expect_true(all(c("x1 x2", "x3 x4") %in% pr))
  expect_gt(mx$amplitude, 0); expect_lte(mx$amplitude, 1)
  expect_identical(dim(mx$Mpos), c(6L, length(mx$j))); expect_identical(dim(mx$Mneg), dim(mx$Mpos))
  ## everything else in the fit is the fit without the option
  f0 <- cvvar:::.wm_fit(wm_haven(), X, y, FALSE, 9)
  expect_equal(f1$ridge, f0$ridge); expect_equal(f1$u, f0$u); expect_equal(f1$xgen[setdiff(names(f1$xgen), "mix")], f0$xgen)
  ## Gaussian covariates: no pair is entered, and the draws are the draws without the option
  set.seed(33); n <- 200L; G <- matrix(rnorm(n * 6L), n, 6L, dimnames = list(NULL, paste0("x", 1:6))); G[, 2] <- 0.6 * G[, 1] + 0.8 * G[, 2]
  yg <- G[, 1] - G[, 3] + rnorm(n)
  g1 <- cvvar:::.wm_fit(wm_haven(mixture = TRUE), G, yg, FALSE, 5); g0 <- cvvar:::.wm_fit(wm_haven(), G, yg, FALSE, 5)
  expect_false(g1$xgen$mix$active)
  expect_identical(cvvar:::.wm_synthetic(g1, 80L, 5, 3L), cvvar:::.wm_synthetic(g0, 80L, 5, 3L))
  ## one continuous column: no search
  one <- cbind(x = rnorm(60L), b = rbinom(60L, 1, 0.5))
  expect_identical(cvvar:::.wm_fit(wm_haven(mixture = TRUE), one, rnorm(60L), FALSE, 5)$xgen$mix$status, "one continuous column")
})

test_that("a draw changes only the columns in the mixture, as the prototype's reference draw does, and has the mixture's moments", {
  set.seed(34); X <- .signmix_X(400L); y <- X[, 1] + X[, 1] * X[, 2] + rnorm(400L)
  f1 <- cvvar:::.wm_fit(wm_haven(mixture = TRUE), X, y, FALSE, 9); f0 <- cvvar:::.wm_fit(wm_haven(), X, y, FALSE, 9)
  mx <- f1$xgen$mix; expect_true(mx$active); ci <- f1$xgen$cont_idx; touched <- ci[mx$j]
  d1 <- cvvar:::.wm_synthetic(f1, 200L, 9, 4L); d0 <- cvvar:::.wm_synthetic(f0, 200L, 9, 4L)
  expect_identical(d1$X[, -touched], d0$X[, -touched])                       # binary and untouched continuous columns
  expect_false(isTRUE(all.equal(d1$X[, touched], d0$X[, touched])))
  expect_equal(cvvar:::.wm_synthetic_r(f1, 200L, 9, 4L), d1)                 # the R and the seeded C++ path agree
  ## the session's generator is where it was
  set.seed(1); a <- runif(1); set.seed(1); invisible(cvvar:::.wm_synthetic(f1, 50L, 9, 5L)); expect_identical(runif(1), a)
  ## against the prototype's reference: latent residuals U of the control, changed by haven_native_draw with the same signs
  m <- 4000L; xg <- f0$xgen; q <- length(ci); set.seed(35); U <- matrix(rnorm(m * q), m, q) %*% xg$chol_Sigma; u <- runif(m)
  Z <- cvvar:::.normal_score_fit(X[, ci, drop = FALSE])$Z; W <- cbind(1, X[, xg$bin_idx, drop = FALSE]); R <- Z - W %*% xg$B
  fit <- cvvar:::haven_joint_fit(residuals = R, C = xg$Sigma, B = W, divisor = nrow(X) - 1L)
  ref <- cvvar:::haven_native_draw(fit, U, u)$x
  mine <- U; sgn <- u < 0.5
  mine[sgn, mx$j] <- mine[sgn, mx$j] + U[sgn, , drop = FALSE] %*% mx$Mpos; mine[!sgn, mx$j] <- mine[!sgn, mx$j] + U[!sgn, , drop = FALSE] %*% mx$Mneg
  expect_equal(mine, ref, tolerance = 1e-10)
  ## moments on the latent scale: the covariance is C in each column pair on average, C + D and C - D by sign
  D <- fit$D; C <- xg$Sigma
  expect_equal(stats::cov(mine), C, tolerance = 0.12, ignore_attr = TRUE)
  expect_equal(stats::cov(mine[sgn, ]) - stats::cov(mine[!sgn, ]), 2 * D, tolerance = 0.25, ignore_attr = TRUE)
})
