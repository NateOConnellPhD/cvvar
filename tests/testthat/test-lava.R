## wm_haven(lava = TRUE): the LAVA fits (src/lava_core.h, src/ridge.cpp, R/lava.R) and the working model built on them
.lv_data <- function(n = 120L, p = 60L, seed = 1L, binary = TRUE) { set.seed(seed); X <- matrix(rnorm(n * p), n, p, dimnames = list(NULL, paste0("x", seq_len(p))))
  eta <- 1.6 * X[, 1] - 1.3 * X[, 2] + 0.9 * X[, 3]; list(X = X, y = if (binary) as.integer(runif(n) < plogis(eta)) else eta + rnorm(n)) }
.lv_std <- function(X, pop) { mu <- colMeans(X); s <- sqrt(colSums(sweep(X, 2, mu)^2) / (nrow(X) - !pop)); list(Z = sweep(sweep(X, 2, mu), 2, s, "/"), mu = mu, sd = s) }
## the gradient of mean loss + r sum h_u(t_j) at th = (intercept, standardized slopes)
.lv_grad <- function(Z, y, r, u, th, binary) { eta <- th[1] + drop(Z %*% th[-1]); e <- if (binary) plogis(eta) - y else eta - y; c(mean(e), drop(crossprod(Z, e)) / nrow(Z) + r * pmin(pmax(th[-1], -u), u)) }

test_that("the two solvers reach the same stationary point, u = Inf is ridge, and the largest slope leaves the shrinkage", {
  for (binary in c(TRUE, FALSE)) for (shape in list(c(120L, 60L), c(50L, 120L))) {
    d <- .lv_data(shape[1], shape[2], binary = binary); s <- .lv_std(d$X, binary); Zt <- t(s$Z); y <- as.numeric(d$y); r <- 0.5; st <- c(if (binary) qlogis(mean(y)) else mean(y), numeric(ncol(d$X)))
    f0 <- cvvar:::.lava_solve(Zt, y, r, Inf, st, binary, FALSE); expect_lt(max(abs(.lv_grad(s$Z, y, r, Inf, f0$theta, binary))), 1e-7)
    u <- 0.4 * max(abs(f0$theta[-1])); fa <- cvvar:::.lava_solve(Zt, y, r, u, f0$theta, binary, FALSE); fb <- cvvar:::.lava_solve(Zt, y, r, u, f0$theta, binary, TRUE)
    expect_true(fa$ok && fb$ok); expect_lt(max(abs(.lv_grad(s$Z, y, r, u, fa$theta, binary))), 1e-7); expect_lt(max(abs(.lv_grad(s$Z, y, r, u, fb$theta, binary))), 1e-7)
    expect_lt(max(abs(fa$theta - fb$theta)), 1e-5); expect_gt(max(abs(fa$theta[-1])), max(abs(f0$theta[-1])))
  }
})

test_that("continuous outcome: the path starts at the ridge fit, every fit is stationary, and the stopped path agrees where it was fitted", {
  d <- .lv_data(90L, 140L, binary = FALSE); seed <- 11L; n <- 90L; rg <- cvvar:::.ridge_continuous(d$X, d$y, 3L, 5L, seed); fid <- cvvar:::.ridge_folds_cpp(seed, n, 5L, 3L)
  cv <- colMeans(cvvar:::.lava_ls_cv(d$X, d$y, fid, rg$lambda, cvvar:::.LAVA_FR)); expect_equal(cv[1], rg$cv_mse, tolerance = 1e-10)
  f1 <- cvvar:::.lava_ls_fit(d$X, d$y, rg$lambda, 1)
  expect_equal(as.numeric(f1$beta), as.numeric(rg$beta), tolerance = 1e-10); expect_equal(f1$sigma, rg$sigma, tolerance = 1e-10); expect_equal(f1$df, rg$df, tolerance = 1e-10)
  s <- .lv_std(d$X, FALSE); r <- rg$lambda / n; tR <- as.numeric(rg$beta) * s$sd
  for (fr in c(0.6, 0.3, 0.1)) { f <- cvvar:::.lava_ls_fit(d$X, d$y, rg$lambda, fr); th <- c(f$beta0 + sum(f$beta * s$mu), as.numeric(f$beta) * s$sd); u <- fr * max(abs(tR))
    expect_lt(max(abs(.lv_grad(s$Z, d$y, r, u, th, FALSE))), 1e-8); expect_setequal(as.integer(f$sparse), which(abs(th[-1]) > u * (1 + 1e-7)))
    g <- cvvar:::.lava_solve(t(s$Z), d$y, r, u, c(mean(d$y), tR), FALSE, FALSE); expect_lt(max(abs(g$theta - th)), 1e-5); expect_gt(f$df, rg$df) }
  cs <- colMeans(cvvar:::.lava_ls_cv(d$X, d$y, fid, rg$lambda, cvvar:::.LAVA_FR, 4L)); ok <- is.finite(cs)
  expect_true(ok[1] && !all(ok) && which.min(cv) %in% which(ok)); expect_equal(cs[ok], cv[ok], tolerance = 1e-9)
  lv <- cvvar:::.lava_continuous(d$X, d$y, rg, seed, 3L, 5L); expect_true(lv$active); expect_identical(lv$j + 1L, which.min(cv)); expect_lt(lv$sigma, rg$sigma); expect_true(all(1:2 %in% lv$sparse))
})

test_that("binary outcome: the path starts at the ridge fit, the fit is stationary, and fixed thresholds give the same fit", {
  d <- .lv_data(110L, 150L); seed <- 5L; n <- 110L; y <- as.numeric(d$y); rg <- cvvar:::.ridge_binary(d$X, d$y, 3L, 5L, seed); fid <- cvvar:::.ridge_folds_cpp(seed, n, 5L, 3L, as.integer(d$y))
  cv <- cvvar:::.lava_logit_cv(d$X, y, rg$lambda, fid, c(1, 0.5, 0.25)); expect_equal(cv[, 1], cvvar:::.ridge_logit_cv_path(d$X, y, rg$lambda, fid)[, 1], tolerance = 1e-12)
  f1 <- cvvar:::.lava_logit_fit(d$X, y, rg$lambda, 1); expect_equal(as.numeric(f1$theta), as.numeric(f1$ridge)); expect_equal(as.numeric(f1$ridge), as.numeric(rg$theta), tolerance = 1e-5)
  f <- cvvar:::.lava_logit_fit(d$X, y, rg$lambda, 0.4); s <- .lv_std(d$X, TRUE); th <- c(f$theta[1] + sum(f$theta[-1] * s$mu), as.numeric(f$theta[-1]) * s$sd)
  expect_lt(max(abs(.lv_grad(s$Z, y, rg$lambda, f$u, th, TRUE))), 1e-7); expect_setequal(as.integer(f$sparse), which(abs(th[-1]) > f$u * (1 + 1e-9))); expect_equal(f$u, 0.4 * f$tmax)
  ## at the threshold of a training set's own fraction the fixed-threshold score is that fold's score
  one <- matrix(ifelse(fid[, 1] == 1L, 1L, 2L)); tr <- fid[, 1] != 1L; sf <- .lv_std(d$X[tr, ], TRUE)
  f0 <- cvvar:::.lava_solve(t(sf$Z), y[tr], rg$lambda, Inf, c(qlogis(mean(y[tr])), numeric(150)), TRUE, TRUE); u <- 0.5 * max(abs(f0$theta[-1]))
  fl <- cvvar:::.lava_solve(t(sf$Z), y[tr], rg$lambda, u, f0$theta, TRUE, FALSE); Zte <- sweep(sweep(d$X[!tr, ], 2, sf$mu), 2, sf$sd, "/")
  expect_equal(sum((y[!tr] - plogis(fl$theta[1] + drop(Zte %*% fl$theta[-1])))^2), sum((y[!tr] - plogis(cvvar:::.lava_logit_fit(d$X[tr, ], y[tr], rg$lambda, 0.5)$theta[1] + drop(d$X[!tr, ] %*% cvvar:::.lava_logit_fit(d$X[tr, ], y[tr], rg$lambda, 0.5)$theta[-1])))^2), tolerance = 1e-6)
})

test_that("the working model: at the ridge endpoint the ridge arm stands; otherwise the LAVA index is calibrated against the LAVA fit", {
  expect_error(wm_haven(lava = TRUE), "expand"); expect_error(wm_haven(expand = TRUE, lava = TRUE), "refit")
  wR <- wm_haven(expand = TRUE, refit = TRUE, Rc = 12L); wL <- wm_haven(expand = TRUE, refit = TRUE, lava = TRUE, Rc = 12L); expect_match(wL$name, "LAVA"); expect_null(wR$lava)
  d <- .lv_data(160L, 80L, seed = 3L); base <- 77; fR <- cvvar:::.wm_fit(wR, d$X, d$y, TRUE, base); fL <- cvvar:::.wm_fit(wL, d$X, d$y, TRUE, base)
  expect_true(fL$lava$active); expect_lt(fL$lava$fraction, 1); expect_true(all(1:2 %in% fL$lava$sparse)); expect_identical(fL$ridge, fR$ridge)
  cal <- fL$calibration; expect_true(is.finite(cal$B_obs) && is.finite(cal$s) && all(is.finite(fL$theta))); expect_equal(cal$ridge$s, fR$calibration$s)
  expect_gt(abs(fL$theta[2]) / sqrt(sum(fL$theta[-1]^2)), abs(fR$theta[2]) / sqrt(sum(fR$theta[-1]^2)))        # the first covariate carries more of the index
  ## a calibration dataset's score: the C++ task and the R code agree, and it is not the ridge score
  st <- list(b = fL$theta[-1], a1 = fL$theta[1], lam = fL$ridge$lambda, n = 160L, base = base, a_of = function(s) fL$theta[1], ex = list(terms = list(), fit = TRUE, lava = fL$lava$u)); sv <- c(0.8, 1, 1.3)
  g1 <- cvvar:::.wm_cal_r(st, fL, 2L, sv); g2 <- cvvar:::.wm_cal_r_r(st, fL, 2L, sv); expect_equal(as.numeric(g1), as.numeric(g2), tolerance = 1e-10); st0 <- st; st0$ex$lava <- NULL
  expect_false(isTRUE(all.equal(as.numeric(g1), as.numeric(cvvar:::.wm_cal_r(st0, fL, 2L, sv)))))
  testthat::local_mocked_bindings(.lava_binary = function(...) list(active = FALSE, fraction = 1, j = 0L), .lava_continuous = function(...) list(active = FALSE, fraction = 1, j = 0L), .package = "cvvar")
  f1 <- cvvar:::.wm_fit(wL, d$X, d$y, TRUE, base); expect_identical(f1$theta, fR$theta); expect_identical(f1$calibration, fR$calibration); expect_false(f1$lava$active)
  dc <- .lv_data(100L, 30L, seed = 4L, binary = FALSE); c0 <- cvvar:::.wm_fit(wR, dc$X, dc$y, FALSE, base); c1 <- cvvar:::.wm_fit(wL, dc$X, dc$y, FALSE, base)
  expect_identical(c1$ridge, c0$ridge); expect_identical(c1$u, c0$u); expect_identical(c1$varfun, c0$varfun)
})

test_that("haven_runs() takes the LAVA working model for both outcome types and leaves the observed part as it was", {
  d <- .lv_data(140L, 30L, seed = 6L); df <- data.frame(d$X, y = d$y); X <- df[, seq_len(30L)]; m <- list(glm = as_cv_model(glm(y ~ x1 + x2 + x3 + x4, data = df, family = binomial()), df))
  call <- function(w) haven_runs(m, X, df$y, design = cv_design(5L), metric = c("brier", "auc"), R = 4L, aux_runs = 2L, B = 8L, RQ = 9L, seed = 5L, keep_first = 8L, wm = w)
  r1 <- call(wm_haven(expand = TRUE, refit = TRUE)); r2 <- call(wm_haven(expand = TRUE, refit = TRUE, lava = TRUE))
  expect_identical(r2$wm, "haven, expanded mean, joint refit, LAVA"); expect_false(is.null(r2$working_model$lava)); expect_equal(r2$full, r1$full); expect_equal(r2$obs, r1$obs)
  dc <- .lv_data(120L, 40L, seed = 7L, binary = FALSE); df <- data.frame(dc$X, y = dc$y); X <- df[, seq_len(40L)]; m <- list(lm = as_cv_model(lm(y ~ x1 + x2 + x3 + x4, data = df), df))
  call <- function(w) haven_runs(m, X, df$y, design = cv_design(5L), metric = c("mse", "r2"), R = 4L, aux_runs = 2L, B = 8L, RQ = 9L, seed = 5L, keep_first = 8L, wm = w)
  r1 <- call(wm_haven(expand = TRUE, refit = TRUE)); r2 <- call(wm_haven(expand = TRUE, refit = TRUE, lava = TRUE))
  expect_true(r2$working_model$lava$active); expect_lt(r2$working_model$ridge$sigma, r1$working_model$ridge$sigma); expect_equal(r2$full, r1$full); expect_equal(r2$obs, r1$obs)
})
