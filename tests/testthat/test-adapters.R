test_that("the glm and lm fast paths give the predictions of glm() and lm() refit", {
  set.seed(4); n <- 90
  df <- data.frame(x1 = rnorm(n), x2 = rnorm(n), x3 = rbinom(n, 1, 0.3)); df$x4 <- df$x1 + df$x2      # x4 aliased: rank deficient
  df$y <- factor(rbinom(n, 1, plogis(df$x1)), levels = c(0, 1)); df$yc <- df$x1 + rnorm(n)
  g <- glm(y ~ x1 + x2 + x3 + x4, family = binomial, data = df); l <- lm(yc ~ x1 + x2 + x3 + x4, data = df)
  mg <- as_cv_model(g, df); ml <- as_cv_model(l, df)
  expect_true(isTRUE(mg$fast)); expect_true(isTRUE(ml$fast))
  tr <- 1:60; te <- 61:90
  for (case in list(list(m = mg, f = function(d) glm(y ~ x1 + x2 + x3 + x4, family = binomial, data = d), y = as.numeric(df$y == "1"), type = "response"),
                    list(m = ml, f = function(d) lm(yc ~ x1 + x2 + x3 + x4, data = d), y = df$yc, type = "response"))) {
    x <- case$m$prepare(df)
    o <- case$m$fit(x[tr, , drop = FALSE], case$y[tr], 1L)
    p1 <- case$m$predict(o, x[te, , drop = FALSE])
    p0 <- suppressWarnings(as.numeric(predict(case$f(df[tr, ]), newdata = df[te, ], type = case$type)))
    expect_equal(p1, p0, tolerance = 1e-12)
    expect_true(attr(o, "cvvar_flags")[["rank_deficient"]])
  }
  ## factors, interactions and transformations computed row by row take the C++ path; a basis estimated from the
  ## data (poly) takes R's refit
  df$f <- factor(sample(c("a", "b"), n, TRUE))
  expect_true(isTRUE(as_cv_model(glm(y ~ x1 * f + log(abs(x1)), family = binomial, data = df), df)$fast))
  expect_null(as_cv_model(glm(y ~ poly(x1, 2) + x2, family = binomial, data = df), df)$fast)
  expect_true(isTRUE(as_cv_model(glm(yc ~ x1, family = gaussian(link = "log"), data = transform(df, yc = exp(yc))), df)$fast))
})

test_that("C++ lm and glm runs equal R's refits, across families, links and edge cases", {
  set.seed(11); n <- 200
  df <- data.frame(x1 = rnorm(n), x2 = rnorm(n), x3 = runif(n, 0.5, 3), g = factor(sample(c("a", "b", "c"), n, TRUE)))
  df$x4 <- 2 * df$x1
  eta <- 0.3 + df$x1 - 0.7 * df$x2 + 0.5 * (df$g == "b")
  df$yb <- factor(rbinom(n, 1, plogis(eta)), levels = 0:1); df$yc <- eta + rnorm(n); df$yp <- rpois(n, exp(0.3 * eta))
  df$ys <- factor(as.integer(df$x1 > 0), levels = 0:1); df$yg <- rgamma(n, shape = 3, rate = 3 / (1 + df$x3 + 0.2 * df$x1^2))
  fits <- list(lm(yc ~ x1 * g + I(x2^2) + log(x3), data = df), lm(yc ~ x1 + x4 + x2, data = df),
               glm(yb ~ x1 + x2 + g, binomial, data = df), glm(yb ~ x1 + x2 + g, binomial(link = "probit"), data = df),
               glm(yb ~ x1 + x2, binomial(link = "cloglog"), data = df), glm(yp ~ x1 + x2 + g, poisson, data = df),
               suppressWarnings(glm(ys ~ x1 + x2, binomial, data = df)), glm(yb ~ x1 + x4 + x2, binomial, data = df),
               glm(yb ~ x1 + x2, binomial(link = "cauchit"), data = df), glm(yb ~ x1 + x2 + g, quasibinomial, data = df),
               glm(yp ~ x1 + x2, quasipoisson, data = df), glm(yp ~ x1 + x3, poisson(link = "sqrt"), data = df),
               glm(yg ~ x1 + x2 + g, Gamma(link = "log"), data = df), glm(yg ~ x3, Gamma, data = df), glm(yg ~ x3 + x1, Gamma(link = "identity"), data = df),
               glm(yg ~ x1 + x2, inverse.gaussian(link = "log"), data = df), glm(yg ~ x3, inverse.gaussian, data = df),
               glm(yg ~ x1 + x2, gaussian(link = "log"), data = df), glm(yg ~ x3, gaussian(link = "inverse"), data = df))
  folds <- sample(rep(1:5, length.out = n))
  for (fit in fits) {
    mc <- as_cv_model(fit, data = df); expect_true(isTRUE(mc$fast))
    fo <- formula(fit); oc <- cvvar:::.make_outcome(df[[all.vars(fo)[1]]]); y <- if (oc$type == "binary") oc$y01 else df[[all.vars(fo)[1]]]
    cl <- cvvar:::.freeze_call(fit$call, environment(fo), drop = "data"); cl$formula <- fo
    mr <- cvvar:::.lm_model(cl, cvvar:::.formula_parts(fo, df), oc, inherits(fit, "glm"), length(coef(fit))); mr$name <- mc$name <- "m"
    met <- cvvar:::.as_metrics(if (oc$type == "binary") "brier" else "mse", oc$type)
    r1 <- cvvar:::.cv_run(list(mc$prepare(df)), y, folds, list(mc), met, 1L, oc$type == "binary")
    r2 <- cvvar:::.cv_run(list(mr$prepare(df)), y, folds, list(mr), met, 1L, oc$type == "binary")
    expect_equal(r1$est, r2$est, tolerance = 1e-9)
    expect_identical(r1$n_rank_deficient, r2$n_rank_deficient); expect_identical(r1$n_not_converged, r2$n_not_converged)
  }
  ## R's refit fails where a held-out row has a factor level the training set lacks; so does the C++ path
  d2 <- data.frame(x1 = rnorm(80), g = factor(c("r", "r", sample(c("a", "b"), 78, TRUE)))); d2$y <- d2$x1 + rnorm(80)
  m2 <- as_cv_model(lm(y ~ x1 + g, data = d2), d2); f2 <- c(1L, 1L, sample(rep(1:4, length.out = 78)))
  r <- cvvar:::.cv_run(list(m2$prepare(d2)), d2$y, f2, list(m2), cvvar:::.as_metrics("mse", "continuous"), 1L, FALSE)
  expect_identical(unname(r$n_no_pred), 1L)
})

test_that("adapters find the outcome, the predictors and the positive class", {
  set.seed(5); n <- 60; df <- data.frame(a = rnorm(n), b = rnorm(n), id = seq_len(n))
  df$y <- factor(ifelse(df$a + rnorm(n) > 0, "yes", "no"))
  m <- as_cv_model(glm(y ~ a + b, family = binomial, data = df), df)
  expect_identical(m$outcome, "y"); expect_identical(m$vars, c("a", "b"))
  fit <- m$fit(m$prepare(df), as.numeric(df$y == "yes"), 1L)
  expect_equal(m$predict(fit, m$prepare(df)), unname(fitted(glm(y ~ a + b, family = binomial, data = df))), tolerance = 1e-10)
  expect_error(as_cv_model(ranger::ranger(y ~ a + b, data = df, num.trees = 10), df), "probability = TRUE")
  r <- as_cv_model(ranger::ranger(y ~ a + b, data = df, probability = TRUE, num.trees = 20, seed = 3), df)
  o <- r$fit(r$prepare(df), as.numeric(df$y == "yes"), 99L)
  expect_equal(r$predict(o, r$prepare(df)), unname(predict(ranger::ranger(y ~ a + b, data = df, probability = TRUE, num.trees = 20, seed = 3), df)$predictions[, "yes"]))
})

test_that("the ranger fast path grows the same forest as the formula call", {
  set.seed(8); n <- 120; df <- data.frame(a = rnorm(n), b = rnorm(n), c = rexp(n)); df$y <- factor(rbinom(n, 1, plogis(df$a)), levels = c(0, 1)); df$yc <- df$a + rnorm(n)
  for (case in list(list(f = ranger::ranger(y ~ a + b + c, data = df, probability = TRUE, num.trees = 50, min.node.size = 5), y = as.numeric(df$y == "1"), fo = y ~ a + b + c, prob = TRUE),
                    list(f = ranger::ranger(yc ~ a + b + c, data = df, num.trees = 50, min.node.size = 5), y = df$yc, fo = yc ~ a + b + c, prob = FALSE))) {
    m <- as_cv_model(case$f, df); expect_true(isTRUE(m$fast))
    x <- m$prepare(df); o <- m$fit(x[1:80, ], case$y[1:80], 11L); p1 <- m$predict(o, x[81:120, ])
    d <- df[1:80, ]; g <- ranger::ranger(case$fo, data = d, probability = case$prob, num.trees = 50, min.node.size = 5, seed = 11L, num.threads = 1L, oob.error = FALSE)
    p0 <- predict(g, df[81:120, ])$predictions; if (case$prob) p0 <- p0[, "1"]
    expect_equal(p1, as.numeric(p0), tolerance = 1e-14)
  }
})

test_that("model inputs built from the encoded matrix equal those built from the decoded data frame", {
  set.seed(9); n <- 60
  df <- data.frame(a = rnorm(n), b = rbinom(n, 1, 0.4), c = sample(c(2L, 5L), n, TRUE), d = rexp(n))
  df$y <- factor(rbinom(n, 1, plogis(df$a)), levels = 0:1); X <- df[, c("a", "b", "c", "d")]
  codec <- cvvar:::.make_codec(X); M <- cvvar:::.encode(codec, X); M[, "a"] <- M[, "a"] + 0.1   # a synthetic-like matrix
  Xd <- cvvar:::.decode(codec, M)
  ms <- list(as_cv_model(glm(y ~ a + b + c + d, binomial, data = df), df),
             cv_model(fit = function(x, y, seed) NULL, predict = function(o, x) 0),
             as_cv_model(ranger::ranger(y ~ a + b + c + d, data = df, probability = TRUE, num.trees = 5, seed = 1), df))
  for (m in ms) { expect_true(is.function(m$prepare_num)); expect_equal(m$prepare_num(M, codec), m$prepare(Xd), ignore_attr = TRUE) }
})

test_that("ranger refits give the same runs at any number of threads", {
  skip_if_not_installed("ranger")
  set.seed(8); n <- 100; df <- data.frame(a = rnorm(n), b = rnorm(n), c = rnorm(n)); df$y <- factor(rbinom(n, 1, plogis(df$a)), levels = 0:1); df$z <- df$a + rnorm(n)
  for (case in list(list(f = y ~ a + b + c, prob = TRUE), list(f = z ~ a + b + c, prob = FALSE))) {
    go <- function(nt) { fit <- ranger::ranger(case$f, data = df, probability = case$prob, num.trees = 50, num.threads = nt)
      haven_runs(list(rf = as_cv_model(fit, df)), df[, c("a", "b", "c")], df[[all.vars(case$f)[1]]], design = cv_design(5L), metric = if (case$prob) "brier" else "mse",
                 R = 2L, B = 4L, RQ = 4L, seed = 5L) }
    a <- go(1L); b <- go(2L)
    expect_identical(b$full$est, a$full$est); expect_identical(b$sweeps[[1]]$est, a$sweeps[[1]]$est); expect_identical(b$synthetic$full_est, a$synthetic$full_est)
  }
})

test_that("glm.nb refits in C++ equal MASS's glm.nb", {
  skip_if_not_installed("MASS")
  for (link in c("log", "sqrt")) for (n in c(80, 300)) {
    set.seed(n); d <- data.frame(x1 = rnorm(n), x2 = rnorm(n)); mu <- if (link == "log") exp(0.7 + 0.5 * d$x1) else (1.5 + 0.3 * d$x1)^2
    d$y <- rnbinom(n, size = 1.5, mu = mu)
    fit <- eval(bquote(MASS::glm.nb(y ~ x1 + x2, data = d, link = .(as.name(link)))))
    m <- as_cv_model(fit, d); expect_true(isTRUE(m$fast)); expect_identical(m$outcome_type, "count")
    f <- cvvar:::.glm_fit_cpp(model.matrix(fit), d$y, m$cpp$fam, FALSE, 1e-8, 25L)
    expect_equal(as.numeric(f$coef), unname(coef(fit)), tolerance = 1e-9)
    fo <- formula(fit); cl <- cvvar:::.freeze_call(fit$call, environment(fo), drop = "data"); cl$init.theta <- NULL; cl$formula <- fo
    mr <- cvvar:::.lm_model(cl, cvvar:::.formula_parts(fo, d), cvvar:::.make_outcome(d$y), TRUE, 3L); mr$name <- m$name <- "m"
    folds <- sample(rep(1:5, length.out = n)); met <- cvvar:::.as_metrics(c("mse", "poisson_deviance"), "continuous")
    r1 <- cvvar:::.cv_run(list(m$prepare(d)), d$y, folds, list(m), met, 1L, FALSE); r2 <- cvvar:::.cv_run(list(mr$prepare(d)), d$y, folds, list(mr), met, 1L, FALSE)
    expect_equal(r1$est, r2$est, tolerance = 1e-9); expect_identical(unname(r1$n_warn), unname(r2$n_warn))
  }
})

test_that("rpart refits in C++ are rpart's, bit for bit", {
  skip_if_not_installed("rpart")
  for (meth in c("class", "anova")) for (n in c(40, 200)) {
    set.seed(n + nchar(meth)); df <- data.frame(matrix(rnorm(n * 5), n, 5)); df$X2 <- round(df$X2)
    df$y <- if (meth == "class") factor(rbinom(n, 1, plogis(df$X1 - df$X2)), levels = 0:1) else df$X1 + rnorm(n)
    ctl <- rpart::rpart.control(minsplit = 8, cp = 0.002)
    fit <- rpart::rpart(y ~ ., data = df, method = meth, control = ctl); m <- as_cv_model(fit, df); expect_true(isTRUE(m$fast))
    tr <- 1:round(0.75 * n); te <- setdiff(seq_len(n), tr); f2 <- rpart::rpart(y ~ ., data = df[tr, ], method = meth, control = ctl)
    pr <- if (meth == "class") as.numeric(predict(f2, df[te, ], type = "prob")[, "1"]) else as.numeric(predict(f2, df[te, ]))
    X <- m$prepare(df); yy <- if (meth == "class") as.numeric(df$y == "1") else df$y
    expect_identical(cvvar:::.rpart_fit_predict_cpp(X[tr, ], yy[tr], m$rpart, X[te, ]), pr)
    op <- options(cvvar.cpp_rpart = FALSE); mr <- as_cv_model(fit, df); options(op); expect_null(mr$fast)
    go <- function(mm) haven_runs(list(cart = mm), df[, 1:5], df$y, design = cv_design(5L), metric = if (meth == "class") "brier" else "mse", R = 2L, B = 5L, RQ = 5L, seed = 4L)
    a <- go(mr); b <- go(m); expect_identical(b$full$est, a$full$est); expect_identical(b$sweeps[[1]]$est, a$sweeps[[1]]$est)
    expect_equal(b$synthetic$full_est, a$synthetic$full_est, tolerance = 1e-13)   # last-digit rounding
  }
})

test_that("rpart refits without the surrogate and competitor searches give the same trees where no value is missing", {
  skip_if_not_installed("rpart")
  fpc <- cvvar:::.rpart_fit_predict_cpp; runc <- cvvar:::.rpart_run_cpp
  for (meth in c(3L, 1L)) for (n in c(60L, 300L)) for (s in 1:3) {
    set.seed(100L * s + n); p <- 6L; X <- matrix(rnorm(n * p), n, p, dimnames = list(NULL, paste0("x", 1:p))); if (s == 3L) X[, 1] <- round(X[, 1])
    y <- if (meth == 3L) as.numeric(rbinom(n, 1, plogis(X[, 1] - X[, 2]))) else X[, 1] - X[, 2] + rnorm(n)
    par <- function(skip) list(method = meth, split = 1L, skip_search = skip, minsplit = 10, minbucket = 3, cp = 0.001, maxcompete = 4, maxsurrogate = 5,
                               usesurrogate = 2, surrogatestyle = 0, maxdepth = 30)
    tr <- sample(n, floor(0.8 * n))
    a <- fpc(X[tr, ], y[tr], par(TRUE), X[-tr, ]); expect_identical(a, fpc(X[tr, ], y[tr], par(FALSE), X[-tr, ]))
    ## and rpart's own predictions
    d <- data.frame(X, y = if (meth == 3L) factor(y, levels = 0:1) else y)
    f <- rpart::rpart(y ~ ., data = d[tr, ], method = if (meth == 3L) "class" else "anova", control = rpart::rpart.control(minsplit = 10, minbucket = 3, cp = 0.001, xval = 0))
    pr <- stats::predict(f, d[-tr, ]); expect_identical(as.numeric(a), as.numeric(unname(if (meth == 3L) pr[, "1"] else pr)))
    folds <- sample(rep(1:5, length.out = n)); expect_identical(runc(X, y, folds, 5L, par(TRUE)), runc(X, y, folds, 5L, par(FALSE)))
    ## a missing value keeps the searches: rpart's predictions with its surrogates
    Xn <- X; Xn[sample(n * p, 10)] <- NA; dn <- data.frame(Xn, y = d$y)
    fn <- rpart::rpart(y ~ ., data = dn[tr, ], method = if (meth == 3L) "class" else "anova", control = rpart::rpart.control(minsplit = 10, minbucket = 3, cp = 0.001, xval = 0))
    pn <- stats::predict(fn, dn[-tr, ]); expect_identical(as.numeric(fpc(Xn[tr, ], y[tr], par(TRUE), Xn[-tr, ])), as.numeric(unname(if (meth == 3L) pn[, "1"] else pn)))
  }
  ## through haven_runs(): the same runs with the searches kept
  set.seed(8); n <- 120; df <- data.frame(a = rnorm(n), b = rnorm(n), c = rnorm(n)); df$y <- df$a - df$b + rnorm(n)
  fit <- rpart::rpart(y ~ ., data = df, method = "anova", control = rpart::rpart.control(minsplit = 10, minbucket = 3, cp = 0.001, xval = 0))
  go <- function(m) haven_runs(list(cart = m), df[, c("a", "b", "c")], df$y, design = cv_design(5L), metric = "mse", R = 2L, B = 4L, RQ = 4L, seed = 4L)
  m1 <- as_cv_model(fit, df); op <- options(cvvar.rpart_skip_search = FALSE); m0 <- as_cv_model(fit, df); options(op)
  expect_true(m1$rpart$skip_search); expect_false(m0$rpart$skip_search)
  r1 <- go(m1); r0 <- go(m0)
  expect_identical(r1$full$est, r0$full$est); expect_identical(r1$sweeps[[1]]$est_runs, r0$sweeps[[1]]$est_runs); expect_identical(r1$synthetic$full_est_runs, r0$synthetic$full_est_runs)
})

test_that("trees grown by cvvar's own rpart code are the installed rpart's trees, node for node and bit for bit", {
  skip_if_not_installed("rpart")
  st <- cvvar:::.rpart_own_state_cpp(); expect_named(st, c("anova", "class")); expect_true(all(st %in% c(-1L, 1L, 2L)))
  skip_if(any(st < 0L), "the installed rpart is not reproduced by cvvar's own code on this machine; rpart's routine is used")
  cmp <- cvvar:::.rpart_own_compare_cpp; runc <- cvvar:::.rpart_run_cpp; fpc <- cvvar:::.rpart_fit_predict_cpp
  ctl <- list(c(20, 7, 0.01, 30), c(10, 3, 0.001, 30), c(2, 1, 0, 30), c(20, 7, 0.01, 2))
  for (meth in c(3L, 1L)) for (n in c(30L, 120L, 400L)) for (s in 1:4) {
    set.seed(1000L * meth + 10L * n + s); p <- 7L; X <- matrix(rnorm(n * p), n, p, dimnames = list(NULL, paste0("x", 1:p)))
    X[, 2] <- round(X[, 2]); X[, 3] <- as.numeric(X[, 3] > 0); X[, 4] <- round(X[, 4], 1); if (s == 2L) X[, 1] <- round(X[, 1])     # tied values, also in the first predictor
    if (s == 3L) X[, 7] <- X[, 5]                                                                                                 # two identical predictors: equally good splits
    eta <- X[, 1] - 0.7 * X[, 5] + 0.5 * X[, 3] * X[, 6]
    y <- if (meth == 3L) as.numeric(rbinom(n, 1, plogis(eta))) else if (s == 4L) round(eta + rnorm(n)) else eta + rnorm(n)
    folds <- sample(rep(1:5, length.out = n))
    for (cc in ctl) for (sp in if (meth == 3L) 1:2 else 1L) {
      P <- list(method = meth, split = sp, skip_search = TRUE, own = TRUE, minsplit = cc[1], minbucket = cc[2], cp = cc[3], maxcompete = 4, maxsurrogate = 5,
                usesurrogate = 2, surrogatestyle = 0, maxdepth = cc[4])
      for (k in 1:2) { tr <- which(folds != k); expect_identical(cmp(X[tr, , drop = FALSE], y[tr], P, X[-tr, , drop = FALSE], st[[if (meth == 3L) "class" else "anova"]]), 1L) }
      ## a whole run, where the folds share the sort of the predictors without ties, against rpart's routine
      P0 <- P; P0$own <- FALSE
      expect_identical(runc(X, y, folds, 5L, P), runc(X, y, folds, 5L, P0))
      expect_identical(runc(X, y, folds, 5L, P), runc(X, y, folds, 5L, P))                                  # and again, from the kept sort
    }
  }
  ## rpart()'s own predictions
  set.seed(31); n <- 200; d <- data.frame(a = rnorm(n), b = round(rnorm(n)), c = rnorm(n)); d$y <- factor(rbinom(n, 1, plogis(d$a - d$b)), levels = 0:1); tr <- 1:150
  f <- rpart::rpart(y ~ ., data = d[tr, ], method = "class", control = rpart::rpart.control(xval = 0))
  P <- list(method = 3L, split = 1L, skip_search = TRUE, own = TRUE, minsplit = 20, minbucket = 7, cp = 0.01, maxcompete = 4, maxsurrogate = 5, usesurrogate = 2, surrogatestyle = 0, maxdepth = 30)
  expect_identical(as.numeric(fpc(as.matrix(d[tr, 1:3]), as.numeric(d$y[tr]) - 1, P, as.matrix(d[-tr, 1:3]))), as.numeric(unname(stats::predict(f, d[-tr, ])[, "1"])))
  ## a missing value, a single class: rpart's routine does the fit, with the same result as before
  Xn <- as.matrix(d[, 1:3]); Xn[5, 2] <- NA; P0 <- P; P0$own <- FALSE
  expect_identical(fpc(Xn[tr, ], as.numeric(d$y[tr]) - 1, P, Xn[-tr, ]), fpc(Xn[tr, ], as.numeric(d$y[tr]) - 1, P0, Xn[-tr, ]))
  expect_identical(fpc(as.matrix(d[tr, 1:3]), rep(1, 150), P, as.matrix(d[-tr, 1:3])), fpc(as.matrix(d[tr, 1:3]), rep(1, 150), P0, as.matrix(d[-tr, 1:3])))
  ## through haven_runs(), and the option that keeps rpart's routine
  set.seed(8); n <- 120; df <- data.frame(a = rnorm(n), b = rnorm(n), c = round(rnorm(n))); df$y <- df$a - df$b + rnorm(n)
  fit <- rpart::rpart(y ~ ., data = df, method = "anova", control = rpart::rpart.control(minsplit = 10, minbucket = 3, cp = 0.001, xval = 0))
  go <- function(m) haven_runs(list(cart = m), df[, c("a", "b", "c")], df$y, design = cv_design(5L), metric = "mse", R = 2L, B = 4L, RQ = 4L, seed = 4L)
  m1 <- as_cv_model(fit, df); op <- options(cvvar.rpart_own = FALSE); m0 <- as_cv_model(fit, df); options(op)
  expect_true(m1$rpart$own); expect_false(m0$rpart$own)
  r1 <- go(m1); r0 <- go(m0)
  expect_identical(r1$full$est, r0$full$est); expect_identical(r1$sweeps[[1]]$est_runs, r0$sweeps[[1]]$est_runs); expect_identical(r1$synthetic$full_est_runs, r0$synthetic$full_est_runs)
  expect_identical(r1$synthetic$half_est_runs, r0$synthetic$half_est_runs)
})

test_that("ranger forests are refit by rangerfast when it grows the installed ranger's forests, with the same runs", {
  skip_if_not_installed("ranger"); skip_if_not_installed("rangerfast")
  rep <- utils::packageDescription("rangerfast")[["Config/rangerfast/reproduces"]]
  skip_if(is.null(rep) || !identical(as.character(utils::packageVersion("ranger")), rep))
  set.seed(5); n <- 120; df <- data.frame(a = rnorm(n), b = rnorm(n), c = rbinom(n, 1, 0.4))
  df$y <- factor(rbinom(n, 1, plogis(df$a - df$c)), levels = 0:1); df$z <- df$a + df$b + rnorm(n)
  for (case in list(list(f = y ~ a + b + c, prob = TRUE), list(f = z ~ a + b + c, prob = FALSE))) {
    fit <- ranger::ranger(case$f, data = df, probability = case$prob, num.trees = 40, min.node.size = 5)
    go <- function(m) haven_runs(list(rf = m), df[, c("a", "b", "c")], df[[all.vars(case$f)[1]]], design = cv_design(5L),
                                 metric = if (case$prob) "brier" else "mse", R = 2L, B = 4L, RQ = 4L, seed = 5L)
    m <- as_cv_model(fit, df); op <- options(cvvar.rangerfast = FALSE); m0 <- as_cv_model(fit, df); options(op)
    expect_true(m$rangerfast); expect_false(m0$rangerfast)
    a <- go(m); b <- go(m0)
    expect_identical(a$full$est, b$full$est); expect_identical(a$sweeps[[1]]$est, b$sweeps[[1]]$est); expect_identical(a$synthetic$full_est, b$synthetic$full_est)
  }
})

test_that("a forest's folds in one call of rangerfast's ranger_folds() give the runs of the fold-by-fold calls", {
  skip_if_not_installed("ranger"); skip_if_not_installed("rangerfast")
  rep <- utils::packageDescription("rangerfast")[["Config/rangerfast/reproduces"]]
  skip_if(is.null(rep) || !identical(as.character(utils::packageVersion("ranger")), rep))
  skip_if(!exists("ranger_folds", envir = asNamespace("rangerfast"), inherits = FALSE))
  set.seed(6); n <- 120; df <- data.frame(a = rnorm(n), b = rnorm(n), c = rbinom(n, 1, 0.4))
  df$y <- factor(rbinom(n, 1, plogis(df$a - df$c)), levels = 0:1); df$z <- df$a + df$b + rnorm(n)
  both <- function(expr) { e <- substitute(expr); pf <- parent.frame()
    set.seed(1); a <- eval(e, pf); ra <- .Random.seed
    op <- options(cvvar.ranger_folds = FALSE); on.exit(options(op)); set.seed(1); b <- eval(e, pf); rb <- .Random.seed
    list(a = a, b = b, same_rng = identical(ra, rb)) }
  for (case in list(list(f = y ~ a + b + c, prob = TRUE), list(f = z ~ a + b + c, prob = FALSE))) {
    y <- df[[all.vars(case$f)[1]]]; X <- df[, c("a", "b", "c")]; mt <- if (case$prob) c("brier", "auc") else "mse"
    fit <- ranger::ranger(case$f, data = df, probability = case$prob, num.trees = 40, min.node.size = 5)
    m <- as_cv_model(fit, df); expect_true(m$rangerfast); expect_true(is.function(m$cv_predict))
    ## the one call is made, and gives a prediction for every row
    p1 <- m$cv_predict(m$prepare(X), if (case$prob) as.numeric(y == "1") else y, rep(1:5, length.out = n), 9L)
    expect_true(is.numeric(p1) && length(p1) == n && all(is.finite(p1)))
    ## one run of the procedure: the estimates, and R's generator left in the same state
    r <- both(cv_run(list(rf = m), X, y, cv_design(5L), mt, seed = 3L, model_seed = 9L)$est)
    expect_identical(r$a, r$b); expect_true(r$same_rng)
    ## HAVEN's runs, the forest alone and beside models that run in C++
    lmfit <- if (case$prob) glm(case$f, binomial, df) else lm(case$f, df)
    for (ms in list(list(rf = m), list(lin = as_cv_model(lmfit, df), rf = m))) {
      h <- both(haven_runs(ms, X, y, design = cv_design(5L), metric = mt, R = 3L, B = 4L, RQ = 4L, seed = 5L))
      for (f in c("est", "est_runs", "s2", "run_contrib", "contrib")) expect_identical(h$a$sweeps[[1]][[f]], h$b$sweeps[[1]][[f]])
      expect_identical(h$a$full$est, h$b$full$est)
      expect_identical(h$a$synthetic[c("full_est", "half_est", "full_est_runs", "half_est_runs")], h$b$synthetic[c("full_est", "half_est", "full_est_runs", "half_est_runs")])
    }
    ## a forest ranger_folds() leaves to the separate calls (importance asked for): the same runs again
    fit2 <- ranger::ranger(case$f, data = df, probability = case$prob, num.trees = 40, importance = "impurity")
    r2 <- both(cv_run(list(rf = as_cv_model(fit2, df)), X, y, cv_design(5L), mt, seed = 3L, model_seed = 9L)$est)
    expect_identical(r2$a, r2$b); expect_true(r2$same_rng)
  }
  ## a binary outcome with a fold whose training set has one class (no fit there): the same run
  yb <- factor(c(rep(1, 6), rep(0, n - 6)), levels = 0:1); fo <- rep(1:5, length.out = n); fo[1:6] <- 1L
  fit3 <- ranger::ranger(y ~ a + b + c, data = transform(df, y = yb), probability = TRUE, num.trees = 30)
  r3 <- both(cv_run(list(rf = as_cv_model(fit3, transform(df, y = yb))), df[, c("a", "b", "c")], yb, cv_design(5L), "brier", folds = fo, seed = 3L, model_seed = 9L)$est)
  expect_identical(r3$a, r3$b); expect_true(r3$same_rng)
})
