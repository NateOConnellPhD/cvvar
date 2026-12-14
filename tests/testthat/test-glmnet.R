test_that("glmnet() and cv.glmnet() in C++ are glmnet's: fits bit for bit, predictions to the last digits", {
  skip_if_not_installed("glmnet")
  RNGkind("Mersenne-Twister", "Inversion", "Rejection")
  P0 <- list(family = 0L, alpha = 1, nlambda = 100L, lmr = -1, lambda = numeric(0), standardize = TRUE, intercept = TRUE, thresh = 1e-7, dfmax = -1L, pmax = -1L,
             pf = numeric(0), exclude = integer(0), maxit = 100000L, type_gaussian = 0L, kopt = 0L, type_measure = 0L, nfolds = 10L, grouped = TRUE, s_kind = 0L, s_value = 0)
  fams <- c("gaussian", "binomial", "poisson")
  for (fam in fams) for (n in c(40, 150)) {
    set.seed(n + match(fam, fams)); X <- matrix(rnorm(n * 8), n, 8); eta <- X[, 1] - 0.5 * X[, 2]
    y <- switch(fam, gaussian = eta + rnorm(n), binomial = rbinom(n, 1, plogis(eta)), poisson = rpois(n, exp(0.3 * eta)))
    P <- P0; P$family <- match(fam, fams) - 1L; P$alpha <- 0.7
    g <- suppressWarnings(glmnet::glmnet(X, y, family = fam, alpha = 0.7)); f <- cvvar:::.gnet_fit_cpp(X, as.numeric(y), P)
    expect_identical(f$lambda, g$lambda); expect_identical(f$a0, unname(g$a0)); expect_identical(unname(f$beta), unname(as.matrix(g$beta)))
    for (tm in c("default", "mse", "mae")) {
      P$type_measure <- match(tm, c("default", "mse", "deviance", "class", "auc", "mae")) - 1L; P$nfolds <- 5L
      set.seed(9); cg <- suppressWarnings(glmnet::cv.glmnet(X, y, family = fam, alpha = 0.7, nfolds = 5, type.measure = tm))
      r <- cvvar:::.gnet_cv_cpp(X, as.numeric(y), P, 9L, integer(0))
      expect_identical(r$lambda_min, cg$lambda.min); expect_identical(r$lambda_1se, cg$lambda.1se)
      # predict.glmnet() multiplies through R's matrix product, whose last digits depend on how R was built
      expect_equal(cvvar:::.gnet_predict_cpp(r, r$s, P$family, X[1:10, ]), as.numeric(predict(cg, X[1:10, ], type = "response")), tolerance = 1e-12)
    }
  }
})

test_that("a cv.glmnet fit runs in C++ through the adapter with the same runs as glmnet's refit", {
  skip_if_not_installed("glmnet")
  set.seed(2); n <- 120; df <- data.frame(matrix(rnorm(n * 6), n, 6)); df$y <- factor(rbinom(n, 1, plogis(df$X1 - df$X2)), levels = 0:1)
  fit <- glmnet::cv.glmnet(as.matrix(df[, 1:6]), df$y, family = "binomial", nfolds = 4)
  m <- as_cv_model(fit, df, s = "lambda.min", outcome = "y"); expect_true(isTRUE(m$fast))
  op <- options(cvvar.cpp_glmnet = FALSE); mr <- as_cv_model(fit, df, s = "lambda.min", outcome = "y"); options(op); expect_null(mr$fast)
  op <- options(cvvar.lasso_stop = -1); m <- as_cv_model(fit, df, s = "lambda.min", outcome = "y"); options(op); expect_identical(m$gnet$stop_after, -1L)
  go <- function(mm) suppressWarnings(haven_runs(list(lasso = mm), df[, 1:6], df$y, design = cv_design(5L), metric = c("brier", "auc"), R = 2L, B = 6L, RQ = 6L, seed = 3L))
  a <- go(mr); b <- go(m)
  expect_equal(b$full$est, a$full$est, tolerance = 1e-12); expect_equal(b$sweeps[[1]]$est, a$sweeps[[1]]$est, tolerance = 1e-12)   # R's refit predicts through R's matrix product
  expect_equal(b$synthetic$full_est, a$synthetic$full_est, tolerance = 1e-12); expect_identical(b$full$n_warn, a$full$n_warn)
})

test_that("cv.glmnet refits fit their paths one penalty at a time, as glmnet fits them, and stop past the CV minimum", {
  skip_if_not_installed("glmnet")
  P0 <- list(family = 1L, alpha = 1, nlambda = 100L, lmr = -1, lambda = numeric(0), standardize = TRUE, intercept = TRUE, thresh = 1e-7, dfmax = -1L, pmax = -1L,
             pf = numeric(0), exclude = integer(0), maxit = 100000L, type_gaussian = 0L, kopt = 0L, type_measure = 0L, nfolds = 3L, grouped = TRUE, s_kind = 1L, s_value = 0)
  for (fam in 0:1) for (n in c(60, 200)) for (p in c(6, 90)) {
    set.seed(n + p + fam); X <- matrix(rnorm(n * p), n, p); eta <- X[, 1] - 0.7 * X[, 2] + 0.4 * X[, 3]
    y <- if (fam == 1) rbinom(n, 1, plogis(eta)) else eta + rnorm(n)
    P <- P0; P$family <- fam
    for (tg in if (fam == 0) 1:2 else 1L) for (sk in 0:1) {
      P$type_gaussian <- tg; P$s_kind <- sk
      full <- cvvar:::.gnet_cv_cpp(X, y, P, 5L, integer(0))                        # glmnet's cv.glmnet: the paths to their ends
      P$stop_after <- 100000L; stepped <- cvvar:::.gnet_cv_cpp(X, y, P, 5L, integer(0))
      expect_identical(stepped[names(stepped) != "n_curve"], full[names(full) != "n_curve"])   # one penalty at a time, never stopped: the same fit, bit for bit
      P$stop_after <- 20L; st <- cvvar:::.gnet_cv_cpp(X, y, P, 5L, integer(0))
      k <- st$n_curve; i <- match(full$lambda_min, full$lambda)
      if (i <= k - 20L) {                                                            # the minimum before the stop: glmnet's penalty and coefficients
        expect_identical(st$lambda_min, full$lambda_min); expect_identical(st$s, full$s)
        expect_identical(cvvar:::.gnet_predict_cpp(st, st$s, fam, X[1:10, ]), cvvar:::.gnet_predict_cpp(full, full$s, fam, X[1:10, ]))
      }
      expect_identical(st$lambda, full$lambda[seq_along(st$lambda)]); expect_identical(st$beta, full$beta[, seq_along(st$lambda), drop = FALSE])
      P$stop_after <- NULL
    }
  }
})
