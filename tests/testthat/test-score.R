test_that("the null-rate step's H has the closed forms of Section 5a", {
  for (y in c(-2.3, -0.7, 0, 0.4, 1.9)) {
    expect_equal(cvvar:::.H(y, 0), pnorm(y) * pnorm(-y), tolerance = 1e-12)
    expect_equal(cvvar:::.H(y, 0.5), min(pnorm(y), pnorm(-y)), tolerance = 1e-12)
    for (r in c(0.05, 0.2, 0.35, 0.45)) {
      e <- 1e-5
      expect_equal(cvvar:::.H_y(y, r), (cvvar:::.H(y + e, r) - cvvar:::.H(y - e, r)) / (2 * e), tolerance = 1e-6)
      expect_equal(cvvar:::.H_r(y, r), (cvvar:::.H(y, r + e) - cvvar:::.H(y, r - e)) / (2 * e), tolerance = 1e-6)
    }
  }
  ## Phi2 at zero in closed form, and against a direct integral elsewhere
  for (rho in c(-0.999999, -0.9, -0.5, -0.1)) expect_equal(cvvar:::.pbvn_eq(0, rho), 1 / 4 + asin(rho) / (2 * pi), tolerance = 1e-12)
  y <- 0.3; rho <- -0.4
  f <- function(x) sapply(x, function(a) pnorm((y - rho * a) / sqrt(1 - rho^2)) * dnorm(a))
  expect_equal(cvvar:::.pbvn_eq(y, rho), integrate(f, -Inf, y, rel.tol = 1e-12)$value, tolerance = 1e-10)
})

test_that("with r forced to 0 the step is the unadjusted probit step", {
  p01 <- 0.2; p11 <- 0.05; sQ <- 0.3
  st <- cvvar:::.null_rate_step(p01, p11, sQ, TRUE)
  lam_h <- p11 + p01 / 2
  if (st$r_case == "zero") {
    expect_equal(st$lambda_n, pnorm(qnorm(lam_h) + sQ))
    expect_equal(st$w_n, st$lambda_n * (1 - st$lambda_n), tolerance = 1e-12)
  }
  st2 <- cvvar:::.null_rate_step(0.6, 0.1, sQ, TRUE)
  expect_true(st2$r > 0 && st2$r < 0.5)
  expect_equal(cvvar:::.H(st2$Y, st2$r), 0.6 / 2, tolerance = 1e-9)
})

test_that("the paired ratio's denominator is the weighted average of the two estimates", {
  set.seed(2); Rs <- rnorm(40); H1 <- Rs + rnorm(40); H2 <- Rs + rnorm(40)
  pr <- cvvar:::.paired_ratio(Rs, H1, H2)
  m <- (H1 + H2) / 2; dd <- (H1 - H2) / 2; rho <- cor(Rs, m); z <- (1 + rho^2) / 2
  expect_equal(pr$kt, var(Rs) / (2 * (z * var(m) + (1 - z) * mean(dd^2))))
  ## at layer 1 the depth ratio is the paired ratio. Its Monte Carlo contributions use the common
  ## denominator; the paired ratio normalizes each part
  lr <- cvvar:::.layer_ratio(Rs, cbind(H1, H2), 2L)
  expect_equal(lr$kt, pr$kt)
})

test_that("depth-4 F is exact on a power law and continuous at q0", {
  x <- c(2, 4, 8); V <- 1; c0 <- 0.3; dl <- 0.7
  A <- V + c0 * (x^dl - 1)
  Fr <- cvvar:::.depth4_F(A, diag(1e-6, 3), x)
  expect_equal(Fr$F, V, tolerance = 1e-9); expect_equal(Fr$delta, dl, tolerance = 1e-8)
  t <- log(x); q0 <- (t[2] - t[1]) / (t[3] - t[2]); A2 <- c(1.2, 1.1, 1.1 - 0.1 / q0)
  expect_equal(cvvar:::.depth4_F(A2, diag(1e-6, 3), x)$F, 1.2 + t[1] / (t[2] - t[1]) * 0.1, tolerance = 1e-9)
})

test_that("the C++ jackknifes equal leave-one-out recomputation", {
  set.seed(3); nq <- 60; Rs <- rnorm(nq); Bl <- cbind(Rs + rnorm(nq), Rs + rnorm(nq), Rs + rnorm(nq))
  kt_of <- function(Rs, Bl) { Bk <- ncol(Bl); mk <- rowMeans(Bl); sw <- apply(Bl, 1, var); rho <- cor(Rs, mk); z <- (1 + (Bk - 1) * rho^2) / Bk
    var(Rs) / (z * Bk * var(mk) + (1 - z) * mean(sw)) }
  r <- cvvar:::.ratio_jack(Rs, Bl, numeric(0), numeric(0))
  kj <- vapply(seq_len(nq), function(i) kt_of(Rs[-i], Bl[-i, ]), 0)
  expect_equal(r$kt, kt_of(Rs, Bl), tolerance = 1e-13)
  expect_equal(r$khat_raw, nq * r$kt - (nq - 1) / nq * sum(kj), tolerance = 1e-12)
  ## within-regime ratio
  fn <- runif(nq) < 0.3; hs <- rnorm(2 * nq); hn <- runif(2 * nq) < 0.3
  k <- cvvar:::.regime_kappa_cpp(Rs, hs, !fn, !hn)
  kt <- var(Rs[!fn]) / var(hs[!hn]); hid <- c(seq_len(nq), seq_len(nq))
  kj <- vapply(seq_len(nq), function(i) var(Rs[!fn & seq_len(nq) != i]) / var(hs[!hn & hid != i]), 0)
  expect_equal(k[2], kt, tolerance = 1e-13); expect_equal(k[1], nq * kt - (nq - 1) / nq * sum(kj), tolerance = 1e-12)
})

test_that("interval ends are clipped to the metric's range", {
  d <- cvvar:::.clip_interval(list(lower = 0.93, upper = 1.04), cvvar:::.metric_range("auc"))
  expect_identical(c(d$lower, d$upper), c(0.93, 1))
  d <- cvvar:::.clip_interval(list(lower = -0.01, upper = 0.2), cvvar:::.metric_range("brier"))
  expect_identical(c(d$lower, d$upper), c(0, 0.2))
})

test_that("the bivariate normal at equal arguments is accurate and terminates at the extremes", {
  for (y in c(-4, -1, 0, 0.7, 4)) for (rho in c(-0.9999, -0.5, -0.01)) {
    ref <- pnorm(y)^2 - integrate(function(u) exp(-y^2 / (1 + sin(u))) / (2 * pi), asin(rho), 0, rel.tol = 1e-13, abs.tol = 0, subdivisions = 500L)$value
    expect_equal(cvvar:::.pbvn_eq(y, rho), ref, tolerance = 1e-12)
  }
})

test_that("depth 4 scores a line with null runs like any other, and reports the null rates", {
  set.seed(11); n <- 120
  df <- data.frame(x1 = rnorm(n), x2 = rnorm(n), x3 = rnorm(n)); df$y <- 1 + df$x1 - 0.5 * df$x2 + rnorm(n)
  fits <- list(a = lm(y ~ x1 + x2, df), b = lm(y ~ ., df))
  r <- haven(fits, df, K = 5L, R = 4L, aux_runs = 4L, B = 10L, RQ = 12L, layers = c(30L, 15L), S = c(10L, 10L), metric = c("mse", "mae"),
             seed = 3L, keep_runs = TRUE, outcome = "y")$runs
  s4 <- haven_score(r, depth = 4L)
  r$sweeps[[1]]$null[2, 1, "a", "mse"] <- TRUE                        # a null half run on one line
  s2 <- haven_score(r); n4 <- haven_score(r, depth = 4L); n4c <- haven_score(r, depth = 4L, check = TRUE)
  expect_identical(n4$lines, s2$lines)
  d <- n4$details$a_mse[["depth"]]
  expect_equal(d$depth4$V_haven, s4$details$a_mse[["depth"]]$depth4$V_haven)        # the same estimate with the null run
  expect_equal(unname(d$null_rate[, "data"]), c(1 / 20, 0, 0)); expect_equal(unname(d$null_rate[, "block_size"]), c(60, 30, 15))
  expect_equal(d$A[1], n4$details$a_mse$V_haven)                                    # layer 1 is the depth-2 estimate
  expect_identical(n4c$details$a_mse[["depth"]]$check$note, "line has null runs")
  expect_false(is.null(n4c$details$b_mse[["depth"]]$check$L))
})

test_that("depth 4 is scored from two runs on each block (Cross-run)", {
  set.seed(12); n <- 120
  df <- data.frame(x1 = rnorm(n), x2 = rnorm(n), x3 = rnorm(n)); df$y <- 1 + df$x1 - 0.5 * df$x2 + rnorm(n)
  fits <- list(a = lm(y ~ x1 + x2, df), b = lm(y ~ ., df))
  r <- haven(fits, df, K = 5L, R = 6L, aux_runs = 2L, B = 20L, RQ = 12L, layers = c(30L, 15L), S = c(20L, 20L), metric = c("mse", "mae"),
             seed = 4L, keep_runs = TRUE, outcome = "y")$runs
  expect_identical(dim(r$synthetic$layers[[1]]$est_runs), c(12L, 4L, 2L, 2L, 2L))
  expect_equal(apply(r$synthetic$layers[[2]]$est_runs, 1:4, mean), unclass(r$synthetic$layers[[2]]$est), ignore_attr = TRUE)
  s <- haven_score(r, depth = 4L)
  for (nm in names(s$details)) { d <- s$details[[nm]]; if (!isTRUE(d$exists) || is.null(d[["depth"]]$A)) next
    expect_equal(d[["depth"]]$A[1], d$V_haven)                                      # layer 1 is the Cross-run depth-2 estimate
    expect_true(is.finite(d[["depth"]]$depth4$F)) }
  expect_true(any(vapply(s$details, function(d) !is.null(d[["depth"]]$A), TRUE)))
  expect_error(haven_score(r, depth = 4L, check = TRUE), "check of depth two")
  r$synthetic$layers[[1]]$est_runs <- NULL
  expect_error(haven_score(r, depth = 4L), "0.0.0.9016")
})

test_that("the lower layers can hold fewer runs than the halves (layer_runs): Cross-run depth 4 from a Direct bank", {
  set.seed(12); n <- 120
  df <- data.frame(x1 = rnorm(n), x2 = rnorm(n), x3 = rnorm(n)); df$y <- 1 + df$x1 - 0.5 * df$x2 + rnorm(n)
  fits <- list(a = lm(y ~ x1 + x2, df), b = lm(y ~ ., df))
  run <- function(...) haven(fits, df, K = 5L, R = 6L, B = 20L, RQ = 12L, metric = c("mse", "mae"), seed = 4L, keep_runs = TRUE, outcome = "y", ...)
  a <- run(aux_runs = 6L, layer_runs = 2L, layers = c(30L, 15L), S = c(20L, 20L))   # the whole procedure on the halves, two runs on the lower layers
  b <- run(aux_runs = 2L, layers = c(30L, 15L), S = c(20L, 20L))                    # two runs everywhere
  d <- run(aux_runs = 6L)                                                          # no layers
  expect_identical(a$runs$layer_runs, 2L)
  expect_identical(dim(a$runs$sweeps[[1]]$est_runs)[5], 6L); expect_identical(dim(a$runs$sweeps[[2]]$est_runs)[5], 2L)
  expect_identical(dim(a$runs$synthetic$layers[[1]]$est_runs)[5], 2L)
  expect_identical(a$lines, d$lines)                                               # adding layers leaves the lines as they were
  sa <- haven_score(a$runs, aux_runs = 2L, depth = 4L); sb <- haven_score(b$runs, depth = 4L)
  for (nm in names(sa$details)) { x <- sa$details[[nm]][["depth"]]; y <- sb$details[[nm]][["depth"]]
    expect_equal(x$A, y$A); expect_equal(x$Sigma, y$Sigma); expect_equal(x$depth4$F, y$depth4$F); expect_equal(x$null_rate, y$null_rate) }
  expect_error(haven_score(a$runs, depth = 4L), "layer_runs")                       # six runs are not stored on the lower layers
  expect_error(run(aux_runs = 2L, layer_runs = 3L, layers = c(30L, 15L), S = 4L), "layer_runs")
})

test_that("HS is (h/n) W with HAVEN's degrees of freedom and interval", {
  set.seed(12); n <- 120
  df <- data.frame(x1 = rnorm(n), x2 = rnorm(n), x3 = rnorm(n)); df$y <- 1 + df$x1 - 0.5 * df$x2 + rnorm(n)
  r <- haven(list(a = lm(y ~ x1 + x2, df)), df, K = 5L, R = 4L, B = 10L, RQ = 12L, metric = c("mse", "r2"), seed = 3L, keep_runs = TRUE, outcome = "y")
  for (d in r$details) {
    tt <- d$df_terms
    expect_equal(d$df, max(1, 2 / tt[["s2"]]), tolerance = 1e-12)             # HAVEN's degrees of freedom: 2 / s2, nothing else
    hs <- cvvar:::.hs_line(r$runs, d)
    expect_equal(hs$variance, d$W * d$h / d$n); expect_equal(hs$variance, d$hs)
    s2 <- stats::var(d$w) / (d$B * d$W^2) + tt[["sampling_W"]]                 # no synthetic-ratio or null-rate term
    expect_equal(hs$df, max(1, 2 / s2))
    expect_true(hs$lower <= d$estimate && d$estimate <= hs$upper)
    expect_identical(hs$scale, d$scale)                                         # the scale rule does not depend on the variance
  }
})
