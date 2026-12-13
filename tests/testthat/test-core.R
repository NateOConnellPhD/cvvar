rng_binary <- function(n, p = 4, seed = 1) {
  set.seed(seed); X <- matrix(rnorm(n * p), n, p, dimnames = list(NULL, paste0("x", seq_len(p))))
  y <- rbinom(n, 1, plogis(-0.5 + X %*% seq(0.8, 0.2, length.out = p)))
  list(X = X, y = as.numeric(y))
}

test_that("safe_seed and the legacy seeds match the reference", {
  for (x in c(1, 20260920, 2^31 + 5, 1e12 + 7)) expect_identical(cvvar:::safe_seed(x), eng_safe_seed(x))
  b <- 123456789
  expect_identical(cvvar:::task_seed(b, "half", 3, 2), eng_safe_seed(b + 710002 + 2 * 3))
  expect_identical(cvvar:::task_seed(b, "half", 3, 1), eng_safe_seed(b + 710001 + 2 * 3))
  expect_identical(cvvar:::task_seed(b, "syn_run", 7), eng_safe_seed(b + 3000001 + 1e8 + 7))
  s <- cvvar:::task_seed(b, "layer_block", 2, 10, 3)
  expect_true(is.integer(s) && s >= 1L && s <= .Machine$integer.max - 1L)
  expect_identical(s, cvvar:::task_seed(b, "layer_block", 2, 10, 3))
  expect_false(identical(s, cvvar:::task_seed(b, "layer_block", 2, 10, 4)))
})

test_that("fold draws match the reference, draw for draw", {
  d <- rng_binary(57)
  for (K in c(5L, 10L)) {
    set.seed(99); a <- cvvar:::.draw_folds(cv_design(K), d$y); set.seed(99); b <- eng_make_balanced_folds(57, K)
    expect_identical(a, b)
    set.seed(99); a <- cvvar:::.draw_folds(cv_design(K, stratified = TRUE), d$y); set.seed(99); b <- eng_make_stratified_folds(d$y, K)
    expect_identical(a, b)
  }
})

test_that("binary metrics and contributions match the reference", {
  for (s in 1:5) {
    d <- rng_binary(83, seed = s); set.seed(s); f <- eng_make_stratified_folds(d$y, 5)
    p <- plogis(rnorm(83)); p[1:6] <- 1e-9; p[7:9] <- p[10]           # values below the clamp and ties
    ms <- cvvar:::.as_metrics(c("brier", "logloss", "auc"), "binary")
    r <- lapply(ms, function(m) m$eval(d$y, p, f, 5L))
    mv <- eng_metric_vector_bin(d$y, p); th <- eng_cv_auc(pmin(pmax(p, 1e-6), 1 - 1e-6), d$y, f)
    inf <- eng_influence_bin(d$y, p, f, th)
    expect_equal(r$brier$estimate, mv[["brier"]], tolerance = 1e-14)
    expect_equal(r$logloss$estimate, mv[["logloss"]], tolerance = 1e-14)
    expect_equal(r$auc$estimate, th, tolerance = 1e-14)
    for (m in c("brier", "logloss", "auc")) expect_equal(r[[m]]$contrib, inf[[m]], tolerance = 1e-12)
  }
})

test_that("continuous metrics and contributions match the reference", {
  set.seed(3); y <- rnorm(60); yhat <- y + rnorm(60, sd = 0.7); f <- sample(rep(1:5, length.out = 60))
  ms <- cvvar:::.as_metrics(c("mse", "mae", "r2"), "continuous")
  r <- lapply(ms, function(m) m$eval(y, yhat, f, 5L)); mv <- eng_metric_vector_con(y, yhat); inf <- eng_influence_con(y, yhat)
  for (m in names(ms)) { expect_equal(r[[m]]$estimate, mv[[m]], tolerance = 1e-14); expect_equal(r[[m]]$contrib, inf[[m]], tolerance = 1e-12) }
})

test_that("a run with the reference glm reproduces the reference run", {
  d <- rng_binary(120, seed = 11); set.seed(5); f <- eng_make_stratified_folds(d$y, 5)
  glm_model <- cv_model(fit = function(x, y, seed) { b <- suppressWarnings(glm.fit(cbind(1, x), y, family = binomial()))$coefficients; b[!is.finite(b)] <- 0; b },
                        predict = function(b, newx) plogis(drop(cbind(1, newx) %*% b)), name = "glm")
  run <- cvvar:::.cv_run(list(d$X), d$y, f, list(glm_model), cvvar:::.as_metrics(c("brier", "logloss", "auc"), "binary"),
                         model_seed = 1L, binary = TRUE, contrib = TRUE)
  oof <- numeric(120); for (k in 1:5) oof[f == k] <- eng_glm(d$X[f != k, ], d$y[f != k], d$X[f == k, , drop = FALSE])
  mv <- eng_metric_vector_bin(d$y, oof); mv["auc"] <- eng_cv_auc(oof, d$y, f)
  expect_equal(unname(run$est["glm", ]), unname(mv[c("brier", "logloss", "auc")]), tolerance = 1e-12)
  expect_false(run$null["glm", "brier"])
  inf <- eng_influence_bin(d$y, oof, f, mv[["auc"]])
  expect_equal(run$s2["glm", "auc"], var(inf$auc), tolerance = 1e-12)
})

test_that("a failed fit leaves the run without an estimate, and constant folds are null", {
  d <- rng_binary(50, seed = 2); f <- rep(1:5, length.out = 50)
  bad <- cv_model(fit = function(x, y, seed) if (nrow(x) > 0 && y[1] == 1) stop("no") else 0, predict = function(o, newx) rep(0.3, nrow(newx)), name = "bad")
  r <- cvvar:::.cv_run(list(d$X), d$y, f, list(bad), cvvar:::.as_metrics("brier", "binary"), 1L, TRUE)
  if (any(vapply(1:5, function(k) d$y[f != k][1] == 1, TRUE))) { expect_false(r$defined["bad", "brier"]); expect_true(r$n_no_pred[["bad"]] > 0) }
  const <- cv_model(fit = function(x, y, seed) mean(y), predict = function(o, newx) rep(o, nrow(newx)), name = "const")
  r <- cvvar:::.cv_run(list(d$X), d$y, f, list(const), cvvar:::.as_metrics(c("brier", "auc"), "binary"), 1L, TRUE)
  expect_true(all(r$null["const", ])); expect_identical(r$n_null[["const", "brier"]], 5L); expect_equal(r$est[["const", "auc"]], 0.5)
})

test_that("the model's random numbers are held fixed across fits", {
  d <- rng_binary(40, seed = 4); f <- rep(1:4, length.out = 40)
  rnd <- cv_model(fit = function(x, y, seed) runif(1), predict = function(o, newx) rep(o, nrow(newx)), name = "rnd")
  r <- cvvar:::.cv_run(list(d$X), d$y, f, list(rnd), cvvar:::.as_metrics("brier", "binary"), model_seed = 77L, binary = TRUE)
  set.seed(77); u <- runif(1)
  expect_equal(r$est[["rnd", "brier"]], mean((d$y - u)^2))
})

test_that("leave-one-out and leave-pair-out match the reference", {
  d <- rng_binary(30, p = 3, seed = 21)
  glm_model <- cv_model(fit = function(x, y, seed) { b <- suppressWarnings(glm.fit(cbind(1, x), y, family = binomial()))$coefficients; b[!is.finite(b)] <- 0; b },
                        predict = function(b, newx) plogis(drop(cbind(1, newx) %*% b)), name = "glm")
  r <- cvvar:::.cv_run(list(d$X), d$y, seq_len(30), list(glm_model), cvvar:::.as_metrics(c("brier", "logloss", "auc"), "binary"), 1L, TRUE, contrib = TRUE, loo = TRUE)
  oof <- vapply(1:30, function(i) eng_glm(d$X[-i, ], d$y[-i], d$X[i, , drop = FALSE]), 0)
  mv <- eng_metric_vector_bin(d$y, oof)
  ca <- which(d$y == 1); co <- which(d$y == 0)
  conc <- outer(seq_along(ca), seq_along(co), Vectorize(function(a, b) { i <- ca[a]; j <- co[b]; p <- eng_glm(d$X[-c(i, j), ], d$y[-c(i, j)], d$X[c(i, j), , drop = FALSE]); if (p[1] > p[2]) 1 else if (p[1] == p[2]) 0.5 else 0 }))
  expect_equal(r$est[["glm", "brier"]], mv[["brier"]], tolerance = 1e-12)
  expect_equal(r$est[["glm", "logloss"]], mv[["logloss"]], tolerance = 1e-12)
  expect_equal(r$est[["glm", "auc"]], mean(conc), tolerance = 1e-12)
  H <- conc - mean(conc); psi <- numeric(30); psi[ca] <- rowSums(H); psi[co] <- colSums(H)
  expect_equal(r$contrib[, "glm", "auc"], psi / (length(ca) * length(co)) * 30, tolerance = 1e-12)
})
