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
