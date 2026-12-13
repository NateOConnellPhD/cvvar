test_that("the interval measures every metric from its value at a perfect prediction", {
  for (m in c("auc", "gini", "r2", "accuracy", "balanced_accuracy", "sensitivity", "specificity", "precision", "f1", "mcc", "pr_auc", "spherical"))
    expect_equal(unname(cv_metric(m)$scale), c(1, -1), label = m)
  for (m in c("brier", "logloss", "rank_loss", "misclass", "abs_error", "mse", "mae", "rmse", "huber", "poisson_deviance"))
    expect_equal(unname(cv_metric(m)$scale), c(0, 1), label = m)
  ## AUC, ranking loss and Gini are one metric on three scales, so they give one interval
  set.seed(3); n <- 120; df <- data.frame(a = rnorm(n), b = rnorm(n)); df$y <- factor(rbinom(n, 1, plogis(df$a)), levels = 0:1)
  h <- haven(glm(y ~ ., binomial, data = df), data = df, K = 5L, R = 4L, B = 20L, RQ = 20L, seed = 1L, metric = c("auc", "rank_loss", "gini"))
  L <- h$lines; a <- L[L$metric == "auc", ]; r <- L[L$metric == "rank_loss", ]; g <- L[L$metric == "gini", ]
  expect_equal(c(a$lower, a$upper), c(1 - r$upper, 1 - r$lower), tolerance = 1e-10)
  expect_equal(c(a$lower, a$upper), (c(g$lower, g$upper) + 1) / 2, tolerance = 1e-10)
})

test_that("outcome types come from the argument or the family, never from the values", {
  set.seed(4); n <- 100; d <- data.frame(x = rnorm(n)); d$k <- rpois(n, exp(0.5 + 0.3 * d$x)); d$g <- rgamma(n, 2, 2)
  expect_identical(as_cv_model(glm(k ~ x, poisson, data = d), d)$outcome_type, "count")
  expect_identical(as_cv_model(glm(k ~ x, quasipoisson, data = d), d)$outcome_type, "count")
  expect_identical(as_cv_model(glm(g ~ x, Gamma(link = "log"), data = d), d)$outcome_type, "positive")
  expect_identical(as_cv_model(glm(g ~ x, inverse.gaussian(link = "log"), data = d), d)$outcome_type, "positive")
  expect_null(as_cv_model(lm(k ~ x, data = d), d)$outcome_type)            # counts fitted by lm stay real
  expect_error(haven(lm(g ~ x, data = d), data = d, K = 5L, seed = 1L, metric = "gamma_deviance"), "outcome_type")
  expect_error(haven(lm(x ~ g, data = d), data = d, K = 5L, seed = 1L, outcome_type = "count"), "nonnegative whole numbers")
  expect_error(haven(lm(x ~ g, data = d), data = d, K = 5L, seed = 1L, outcome_type = "positive"), "greater than 0")
  expect_error(haven(glm(k ~ x + offset(log(g)), poisson, data = d), data = d, K = 5L, seed = 1L), "offset")
})

test_that("the count working model's draws invert the same uniforms as R, and a Poisson truth lands at the Poisson end", {
  set.seed(5); n <- 300; X <- matrix(rnorm(2 * n), n, 2); U <- runif(n); xb <- drop(X %*% c(0.4, -0.3)); f <- as.integer(sample(rep(1:10, length.out = n)))
  for (phi in c(0, 0.6)) {
    y <- if (phi > 0) qnbinom(U, size = 1 / phi, mu = exp(0.2 + xb)) else qpois(U, exp(0.2 + xb))
    expect_identical(cvvar:::.ridge_cal_pois(X, U, xb, 0.2, 1, phi, f, 0.05), cvvar:::.ridge_cal_pois(X, as.numeric(y), xb, 0, 1, 0, f, 0.05, TRUE))
  }
  RNGkind("Mersenne-Twister", "Inversion", "Rejection")
  set.seed(3); n <- 1000; X <- matrix(rnorm(n * 4), n, 4, dimnames = list(NULL, paste0("x", 1:4)))
  y <- rpois(n, exp(0.2 + drop(X %*% c(0.5, -0.5, 0.25, 0.1))))
  fw <- cvvar:::.wm_fit(wm_haven(), X, y, FALSE, base = 3, kind = "count")
  expect_true("Poisson end" %in% fw$calibration$flag); expect_identical(fw$count$phi, 0)
  ## a negative binomial truth: the dispersion is recovered and the synthetic CV deviance matches the observed one
  set.seed(1); n <- 500; X <- matrix(rnorm(n * 4), n, 4, dimnames = list(NULL, paste0("x", 1:4)))
  y <- rnbinom(n, size = 2, mu = exp(0.5 + drop(X %*% c(0.6, -0.4, 0.3, 0))))
  fw <- cvvar:::.wm_fit(wm_haven(), X, y, FALSE, base = 1, kind = "count")
  expect_lt(abs(fw$count$phi - 0.5), 0.1)
  g <- fw$calibration$grid; expect_true(fw$calibration$s_hat > min(g$s) && fw$calibration$s_hat < max(g$s))
  d <- cvvar:::.wm_synthetic(fw, n, 1, 1); expect_true(all(d$y >= 0 & d$y == round(d$y)))
})

test_that("the positive working model is the continuous one on log y, exponentiated", {
  RNGkind("Mersenne-Twister", "Inversion", "Rejection")
  set.seed(6); n <- 200; X <- matrix(rnorm(n * 3), n, 3, dimnames = list(NULL, c("a", "b", "c"))); y <- exp(0.3 + X[, 1] * 0.4 + rnorm(n, 0, 0.5))
  fp <- cvvar:::.wm_fit(wm_haven(), X, y, FALSE, base = 2, kind = "positive"); fr <- cvvar:::.wm_fit(wm_haven(), X, log(y), FALSE, base = 2)
  dp <- cvvar:::.wm_synthetic(fp, n, 2, 1); dr <- cvvar:::.wm_synthetic(fr, n, 2, 1)
  expect_identical(dp$X, dr$X); expect_equal(dp$y, exp(dr$y))
})
