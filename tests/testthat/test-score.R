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
  r <- cvvar:::.ratio_jack(Rs, Bl)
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

test_that("depth 4 scores a line with null runs exactly as depth 2 does", {
  set.seed(11); n <- 120
  df <- data.frame(x1 = rnorm(n), x2 = rnorm(n), x3 = rnorm(n)); df$y <- 1 + df$x1 - 0.5 * df$x2 + rnorm(n)
  fits <- list(a = lm(y ~ x1 + x2, df), b = lm(y ~ ., df))
  r <- haven(fits, df, K = 5L, R = 4L, B = 10L, RQ = 12L, layers = c(30L, 15L), S = c(10L, 10L), metric = c("mse", "mae"),
             seed = 3L, keep_runs = TRUE, outcome = "y")$runs
  r$sweeps[[1]]$null[2, 1, "a", "mse"] <- TRUE                        # a null half run on one line
  s2 <- haven_score(r); s4 <- haven_score(r, depth = 4L); s4c <- haven_score(r, depth = 4L, check = TRUE)
  expect_identical(s4$lines, s2$lines)
  for (s in list(s4, s4c)) {
    d <- s$details$a_mse
    expect_identical(d$depth_note, "line has null runs: scored at depth 2")
    expect_null(d[["depth"]]$depth4)
    d$depth_note <- NULL; d[["depth"]] <- NULL
    expect_identical(d, s2$details$a_mse)
  }
  expect_identical(s4$details$a_mse[["depth"]]$note, "line has null runs: scored at depth 2")
  expect_identical(s4c$details$a_mse[["depth"]]$check$note, "line has null runs")
  expect_false(is.null(s4$details$a_mae[["depth"]]$depth4))             # lines without null runs get depth 4
  expect_false(is.null(s4c$details$b_mse[["depth"]]$check$L))
})

test_that("HS is (h/n) W through HAVEN's split-noise step, degrees of freedom and interval", {
  set.seed(12); n <- 120
  df <- data.frame(x1 = rnorm(n), x2 = rnorm(n), x3 = rnorm(n)); df$y <- 1 + df$x1 - 0.5 * df$x2 + rnorm(n)
  r <- haven(list(a = lm(y ~ x1 + x2, df)), df, K = 5L, R = 4L, B = 10L, RQ = 12L, metric = c("mse", "r2"), seed = 3L, keep_runs = TRUE, outcome = "y")
  for (d in r$details) {
    tt <- d$df_terms
    ## the shared function gives HAVEN's own degrees of freedom back
    expect_equal(cvvar:::.split_noise_df(d$V_one, d$V_haven, tt[["s2"]], tt, d$N_hat, d$R0, d$n), d$df, tolerance = 1e-12)
    hs <- cvvar:::.hs_line(r$runs, d)
    V1 <- d$W * d$h / d$n
    expect_equal(hs$V_one, V1); expect_equal(hs$variance, max(V1 - d$N_hat, 0) + d$N_hat / d$R0); expect_equal(hs$variance, d$hs)
    s2 <- stats::var(d$w) / (d$B * d$W^2) + tt[["sampling_W"]]                 # no synthetic-ratio or null-rate term
    expect_equal(hs$df, cvvar:::.split_noise_df(V1, hs$variance, s2, tt, d$N_hat, d$R0, d$n))
    expect_true(hs$lower <= d$estimate && d$estimate <= hs$upper)
    expect_identical(hs$scale, d$scale)                                         # the scale rule does not depend on the variance
  }
})

test_that("a line whose variance needs a regime with too few synthetic half runs is withheld, and an undefined one fails", {
  base <- list(exists = TRUE, withheld = FALSE, reason = "", estimate = 0.4, V_haven = 0.2, lower = 0.1, upper = 0.7, df = 5, df_terms = c(a = 1),
               two_regime = list(applies = TRUE, insufficient = TRUE))
  w <- cvvar:::.withhold_line(base)
  expect_false(w$exists); expect_true(w$withheld); expect_equal(w$estimate, 0.4)
  expect_true(all(is.na(unlist(w[c("V_haven", "lower", "upper", "df")])))); expect_identical(w$reason, cvvar:::.WITHHELD_REASON)
  ok <- cvvar:::.withhold_line(utils::modifyList(base, list(two_regime = list(applies = TRUE, insufficient = FALSE))))
  expect_true(ok$exists); expect_false(ok$withheld); expect_equal(ok$V_haven, 0.2)
  bad <- cvvar:::.withhold_line(utils::modifyList(base, list(V_haven = NaN, two_regime = list(applies = TRUE, insufficient = FALSE))))
  expect_false(bad$exists); expect_false(bad$withheld); expect_identical(bad$reason, cvvar:::.FAILED_REASON)
  expect_identical(cvvar:::.MIN_REGIME_RUNS, 6L)
})
