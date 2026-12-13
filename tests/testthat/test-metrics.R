## Every built-in metric against a direct R computation: the estimate, and the contributions against the
## derivative of the metric in the observation weights (contribution = estimate + N * d estimate / d w_m).

score1 <- function(name, y, p, folds, K, ...) {
  m <- cv_metric(name, ...)
  r <- cvvar:::.score_run_cpp(matrix(p, ncol = 1L), y, as.integer(folds), as.integer(K), m$code, m$param, m$outcome == "binary", TRUE,
                              cvvar:::.P_EPS, if (m$outcome == "binary") cvvar:::.NULL_LO else -Inf, if (m$outcome == "binary") 1 - cvvar:::.NULL_LO else Inf)
  list(est = r$est[1, 1], contrib = as.numeric(r$contrib[, 1, 1]), defined = r$defined[1, 1])
}
infl <- function(f, N, h = 1e-6) { e <- f(rep(1, N)); e + N * vapply(seq_len(N), function(m) { w <- rep(1, N); w[m] <- 1 + h; (f(w) - e) / h }, 0) }
wm <- function(x, w) sum(w * x) / sum(w)

## weighted versions of the class metrics and of the fold-wise AUC and PR-AUC
class_w <- function(name, y, h) function(w) {
  a <- wm(y * h, w); b <- wm(h, w); c <- wm(y, w)
  sens <- a / c; spec <- (1 - b - c + a) / (1 - c)
  switch(name, sensitivity = sens, specificity = spec, balanced_accuracy = (sens + spec) / 2, precision = a / b, f1 = 2 * a / (b + c),
         mcc = (a - b * c) / sqrt(b * (1 - b) * c * (1 - c)))
}
auc_w <- function(y, p, folds) function(w) {
  num <- 0; den <- 0
  for (k in unique(folds)) { i <- which(folds == k & y == 1); j <- which(folds == k & y == 0)
    if (!length(i) || !length(j)) next
    s <- outer(p[i], p[j], function(a, b) (a > b) + 0.5 * (a == b)); W <- outer(w[i], w[j])
    num <- num + sum(W * s); den <- den + sum(W) }
  num / den
}
prauc_w <- function(y, p, folds) function(w) {
  num <- 0; den <- 0
  for (i in which(y == 1)) { f <- folds == folds[i] & p >= p[i]; A <- sum(w[f] * y[f]) / sum(w[f]); num <- num + w[i] * A; den <- den + w[i] }
  num / den
}

test_that("binary metrics: estimates and contributions", {
  set.seed(11); N <- 160; K <- 5L; y <- rbinom(N, 1, 0.35); folds <- sample(rep_len(1:K, N))
  p <- plogis(rnorm(N) + y); p[1:6] <- round(p[1:6], 1); p[7:9] <- p[10]           # ties
  pc <- pmin(pmax(p, cvvar:::.P_EPS), 1 - cvvar:::.P_EPS)
  for (th in c(0.5, 0.3)) {
    h <- as.numeric(p > th)
    expect_equal(score1("misclass", y, p, folds, K, threshold = th)$est, mean(h != y))
    expect_equal(score1("accuracy", y, p, folds, K, threshold = th)$est, mean(h == y))
    TP <- sum(y * h); FP <- sum((1 - y) * h); FN <- sum(y * (1 - h)); TN <- sum((1 - y) * (1 - h))
    direct <- list(sensitivity = TP / (TP + FN), specificity = TN / (TN + FP), balanced_accuracy = (TP / (TP + FN) + TN / (TN + FP)) / 2,
                   precision = TP / (TP + FP), f1 = 2 * TP / (2 * TP + FP + FN),
                   mcc = (TP * TN - FP * FN) / sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN)))
    for (nm in names(direct)) {
      s <- score1(nm, y, p, folds, K, threshold = th)
      expect_equal(s$est, direct[[nm]], tolerance = 1e-12, label = nm)
      expect_equal(s$contrib, infl(class_w(nm, y, h), N), tolerance = 1e-4, label = paste(nm, "contributions"))
      expect_equal(mean(s$contrib), s$est, tolerance = 1e-12)
    }
  }
  a <- auc_w(y, pc, folds)(rep(1, N)); s <- score1("auc", y, p, folds, K)
  expect_equal(s$est, a, tolerance = 1e-12)
  expect_equal(score1("gini", y, p, folds, K)$est, 2 * a - 1, tolerance = 1e-12)
  expect_equal(score1("rank_loss", y, p, folds, K)$est, 1 - a, tolerance = 1e-12)
  expect_equal(score1("gini", y, p, folds, K)$contrib, 2 * s$contrib, tolerance = 1e-12)
  pr <- score1("pr_auc", y, p, folds, K)
  expect_equal(pr$est, prauc_w(y, pc, folds)(rep(1, N)), tolerance = 1e-12)
  expect_equal(pr$contrib, infl(prauc_w(y, pc, folds), N), tolerance = 1e-4)
  expect_equal(score1("average_precision", y, p, folds, K)$est, pr$est)
  expect_equal(score1("abs_error", y, p, folds, K)$contrib, abs(y - pc))
  expect_equal(score1("spherical", y, p, folds, K)$contrib, ifelse(y == 1, pc, 1 - pc) / sqrt(pc^2 + (1 - pc)^2))
  expect_equal(score1("recall", y, p, folds, K)$est, score1("sensitivity", y, p, folds, K)$est)
  ## undefined cases
  expect_false(score1("precision", y, rep(0.1, N), folds, K)$defined)                  # no positive predictions
  expect_false(score1("sensitivity", rep(0, N), p, folds, K)$defined)
  expect_false(score1("pr_auc", rep(0, N), p, folds, K)$defined)
})

test_that("continuous metrics: estimates and contributions", {
  set.seed(12); N <- 120; K <- 4L; folds <- sample(rep_len(1:K, N)); y <- rexp(N) + 0.1; p <- y * exp(rnorm(N, 0, 0.3))
  e <- y - p
  direct <- list(huber = ifelse(abs(e) <= 1, e^2 / 2, abs(e) - 0.5), pinball = ifelse(e >= 0, 0.5 * e, -0.5 * e), logcosh = log(cosh(e)),
                 msle = (log1p(y) - log1p(p))^2, mape = abs(e) / abs(y), poisson_deviance = 2 * (y * log(y / p) - e),
                 gamma_deviance = 2 * (-log(y / p) + e / p))
  for (nm in names(direct)) { s <- score1(nm, y, p, folds, K); expect_equal(s$contrib, direct[[nm]], tolerance = 1e-12, label = nm); expect_equal(s$est, mean(direct[[nm]])) }
  s <- score1("pinball", y, p, folds, K, tau = 0.9); expect_equal(s$contrib, ifelse(e >= 0, 0.9 * e, -0.1 * e)); expect_identical(cv_metric("pinball", tau = 0.9)$name, "pinball_tau0.9")
  s <- score1("huber", y, p, folds, K, delta = 0.3); expect_equal(s$contrib, ifelse(abs(e) <= 0.3, e^2 / 2, 0.3 * (abs(e) - 0.15)))
  s <- score1("rmse", y, p, folds, K); expect_equal(s$est, sqrt(mean(e^2)))
  expect_equal(s$contrib, infl(function(w) sqrt(wm(e^2, w)), N), tolerance = 1e-4)
  expect_false(score1("mape", replace(y, 3, 0), p, folds, K)$defined)
  expect_false(score1("gamma_deviance", y, replace(p, 2, -1), folds, K)$defined)
  expect_error(cv_metric("mse", threshold = 0.2), "takes no parameter")
  expect_error(cv_metric("nonsense"), "Unknown metric")
})

test_that("leave-one-out: the engine and the R path agree for every metric, PR-AUC by leave-pair-out", {
  set.seed(13); n <- 30; df <- data.frame(a = rnorm(n), b = rnorm(n)); df$y <- factor(rbinom(n, 1, plogis(df$a)), levels = 0:1)
  m <- as_cv_model(glm(y ~ ., binomial, data = df), df)
  mets <- c("brier", "auc", "gini", "rank_loss", "pr_auc", "sensitivity", "f1", "mcc", "spherical")
  go <- function(eng) { op <- options(cvvar.engine = eng); on.exit(options(op))
    haven_runs(list(glm = m), df[, 1:2], df$y, design = cv_design_loo(), metric = mets, R = 1L, B = 3L, RQ = 3L, layers = 3L, S = 3L, seed = 4L) }
  a <- go(FALSE); b <- go(TRUE)
  for (f in c("est", "s2", "null", "n_null", "contrib")) expect_equal(b$full[[f]], a$full[[f]], tolerance = 1e-12, label = f)
  for (f in c("est", "s2", "null", "obs_sum", "obs_count")) expect_equal(b$sweeps[[1]][[f]], a$sweeps[[1]][[f]], tolerance = 1e-12, label = f)
  a <- list(est = a$full$est[1, , ])
  ## PR-AUC under leave-pair-out by hand
  X <- model.matrix(~ a + b, df); yy <- as.numeric(df$y == "1"); cs <- which(yy == 1); A <- numeric(length(cs))
  for (k in seq_along(cs)) { i <- cs[k]; T_ <- 1; S_ <- 1
    for (j in setdiff(seq_len(n), i)) { f <- glm.fit(X[-c(i, j), ], yy[-c(i, j)], family = binomial()); pr <- pmin(pmax(plogis(X[c(i, j), ] %*% f$coefficients), cvvar:::.P_EPS), 1 - cvvar:::.P_EPS)
      c_ <- as.numeric(pr[2] >= pr[1]); T_ <- T_ + yy[j] * c_; S_ <- S_ + c_ }
    A[k] <- T_ / S_ }
  expect_equal(unname(a$est["pr_auc"]), mean(A), tolerance = 1e-10)
})
