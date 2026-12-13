test_that("glmnet() and cv.glmnet() in C++ are glmnet's, bit for bit", {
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
      expect_identical(cvvar:::.gnet_predict_cpp(r, r$s, P$family, X[1:10, ]), as.numeric(predict(cg, X[1:10, ], type = "response")))
    }
  }
})

test_that("a cv.glmnet fit runs in C++ through the adapter with the same runs as glmnet's refit", {
  skip_if_not_installed("glmnet")
  set.seed(2); n <- 120; df <- data.frame(matrix(rnorm(n * 6), n, 6)); df$y <- factor(rbinom(n, 1, plogis(df$X1 - df$X2)), levels = 0:1)
  fit <- glmnet::cv.glmnet(as.matrix(df[, 1:6]), df$y, family = "binomial", nfolds = 4)
  m <- as_cv_model(fit, df, s = "lambda.min", outcome = "y"); expect_true(isTRUE(m$fast))
  op <- options(cvvar.cpp_glmnet = FALSE); mr <- as_cv_model(fit, df, s = "lambda.min", outcome = "y"); options(op); expect_null(mr$fast)
  go <- function(mm) suppressWarnings(haven_runs(list(lasso = mm), df[, 1:6], df$y, design = cv_design(5L), metric = c("brier", "auc"), R = 2L, B = 6L, RQ = 6L, seed = 3L))
  a <- go(mr); b <- go(m)
  expect_identical(b$full$est, a$full$est); expect_identical(b$sweeps[[1]]$est, a$sweeps[[1]]$est); expect_identical(b$synthetic$full_est, a$synthetic$full_est)
  expect_identical(b$full$n_warn, a$full$n_warn)
})
