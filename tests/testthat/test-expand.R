## wm_haven(expand = TRUE): the working mean of a continuous outcome may hold products and squares of the covariates,
## chosen by a forward search after the main effects are removed. The default working model is unchanged.

test_that("the search finds a planted product, nothing in an additive mean, and is not made in a wide design", {
  set.seed(11); n <- 200L; X <- matrix(rnorm(n * 5L), n, 5L, dimnames = list(NULL, paste0("x", 1:5)))
  y <- X[, 1] + 2 * X[, 2] * X[, 3] + rnorm(n)
  ex <- cvvar:::.wm_mean_terms(X, y)
  expect_identical(ex$status, "selected")
  expect_true(any(ex$pairs[, 1] == 2L & ex$pairs[, 2] == 3L))
  expect_equal(ex$mu, colMeans(X))
  ex0 <- cvvar:::.wm_mean_terms(X, X[, 1] - X[, 4] + rnorm(n))
  expect_identical(ex0$status, "none"); expect_identical(nrow(ex0$pairs), 0L)
  ## the square of a two-valued column is not a candidate
  Xb <- cbind(X, b = rep(0:1, n / 2)); exb <- cvvar:::.wm_mean_terms(Xb, y + 3 * Xb[, "b"])
  expect_false(any(exb$pairs[, 1] == 6L & exb$pairs[, 2] == 6L))
  ## as many columns as observations less one, or more: no search
  Xw <- matrix(rnorm(20 * 30), 20, 30); expect_identical(cvvar:::.wm_mean_terms(Xw, rnorm(20))$status, "wide")
  expect_identical(cvvar:::.wm_mean_terms(Xw[, 1:19], rnorm(20))$status, "wide")
})

test_that("the expanded working mean holds the chosen products in its fit and in its draws", {
  set.seed(12); n <- 150L; X <- matrix(rnorm(n * 4L), n, 4L, dimnames = list(NULL, paste0("x", 1:4))); y <- 0.5 * X[, 1] + 1.5 * X[, 2] * X[, 3] + rnorm(n)
  f0 <- cvvar:::.wm_fit(wm_haven(), X, y, FALSE, 7)
  f1 <- cvvar:::.wm_fit(wm_haven(expand = TRUE), X, y, FALSE, 7)
  expect_identical(wm_haven()$name, "haven"); expect_false(wm_haven()$expand); expect_null(f0$expand)
  expect_identical(wm_haven(expand = TRUE)$name, "haven, expanded mean")
  expect_identical(f1$expand$status, "selected"); expect_length(f1$ridge$beta, 4L); expect_length(f1$expand$gamma, nrow(f1$expand$pairs))
  expect_lt(f1$ridge$sigma, f0$ridge$sigma)                                   # the product is out of the residuals
  ## a draw is the draw of the ridge part plus the products' part, on the same covariates
  d0 <- cvvar:::.wm_synthetic_cpp(f1, 60L, cvvar:::task_seed(7, "syn_data", 1L), cvvar:::task_seed(7, "smooth_x", 1L, 1), cvvar:::task_seed(7, "smooth_e", 1L, 1), 2L, 200L)
  d1 <- cvvar:::.wm_synthetic(f1, 60L, 7, 1L)
  expect_equal(d1$X, d0$X)
  expect_equal(d1$y - d0$y, drop(cvvar:::.wm_products(f1$expand, d0$X) %*% f1$expand$gamma))
  expect_equal(cvvar:::.wm_synthetic_r(f1, 60L, 7, 1L)$y, d1$y)
  ## an additive mean: nothing is chosen and the working model is the ridge one
  ya <- X[, 1] - X[, 2] + rnorm(n)
  g0 <- cvvar:::.wm_fit(wm_haven(), X, ya, FALSE, 7); g1 <- cvvar:::.wm_fit(wm_haven(expand = TRUE), X, ya, FALSE, 7)
  expect_identical(g1$expand$status, "none"); expect_length(g1$expand$gamma, 0L)
  expect_equal(g1$ridge, g0$ridge); expect_equal(g1$u, g0$u); expect_equal(g1$varfun, g0$varfun)
  expect_equal(cvvar:::.wm_synthetic(g1, 40L, 7, 2L)$y, cvvar:::.wm_synthetic(g0, 40L, 7, 2L)$y)
  ## a positive outcome: the working model is fitted to its log, and the products' part multiplies the draw
  p1 <- cvvar:::.wm_fit(wm_haven(expand = TRUE), X, exp(y / 3), FALSE, 7, kind = "positive")
  expect_identical(p1$expand$status, "selected")
  e0 <- cvvar:::.wm_synthetic_cpp(p1, 50L, cvvar:::task_seed(7, "syn_data", 3L), cvvar:::task_seed(7, "smooth_x", 3L, 1), cvvar:::task_seed(7, "smooth_e", 3L, 1), 2L, 200L)
  expect_equal(cvvar:::.wm_synthetic(p1, 50L, 7, 3L)$y, e0$y * exp(drop(cvvar:::.wm_products(p1$expand, e0$X) %*% p1$expand$gamma)))
})

test_that("haven() takes the expanded working mean, keeps what the search chose, and leaves the observed part as it was", {
  set.seed(13); n <- 120L
  df <- data.frame(x1 = rnorm(n), x2 = rnorm(n), x3 = rnorm(n)); df$y <- 0.6 * df$x1 + 1.4 * df$x2 * df$x3 + rnorm(n)
  m <- list(lm = as_cv_model(lm(y ~ ., data = df), df)); X <- df[, 1:3]
  call <- function(w) haven_runs(m, X, df$y, design = cv_design(5L), metric = c("mse", "r2"), R = 4L, aux_runs = 2L, B = 8L, RQ = 9L, seed = 5L, keep_first = 8L, wm = w)
  r0 <- call(wm_haven()); r1 <- call(wm_haven(expand = TRUE))
  expect_identical(r1$wm, "haven, expanded mean"); expect_identical(r0$wm, "haven")
  expect_identical(r1$working_model$expand$status, "selected"); expect_null(r0$working_model$expand)
  expect_equal(r1$full, r0$full); expect_equal(r1$obs, r0$obs)                 # the report and the half-sample sweeps do not depend on the working model
  s0 <- haven_score(r0)$lines; s1 <- haven_score(r1)$lines
  expect_equal(s1$estimate, s0$estimate); expect_equal(s1$W, s0$W)
  expect_false(isTRUE(all.equal(s1$kappa, s0$kappa)))                          # the multiplier is the working model's
  expect_true(all(is.finite(s1$variance)))
  ## a working model fitted with one setting is not taken for the other
  expect_error(haven_runs(m, X, df$y, design = cv_design(5L), metric = "mse", R = 4L, aux_runs = 2L, B = 8L, RQ = 9L, seed = 5L, keep_first = 8L,
                          wm = wm_haven(), working_model = r1$working_model), "was not fitted")
})
