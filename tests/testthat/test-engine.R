test_that("the C++ copy of R's generator draws what R draws", {
  RNGkind("Mersenne-Twister", "Inversion", "Rejection")
  for (s in c(1L, 77L, 123456789L, .Machine$integer.max - 1L)) {
    set.seed(s); expect_identical(runif(700), cvvar:::.rrng_unif(s, 700L))
    for (n in c(1L, 2L, 9L, 125L, 70000L)) { set.seed(s); expect_identical(sample.int(n), cvvar:::.rrng_sample_int(s, n)) }
    for (strat in c(FALSE, TRUE)) for (N in c(1L, 3L, 40L, 249L)) {
      y <- as.numeric(seq_len(N) %% 7 == 0); if (N >= 3) y[2] <- 2
      set.seed(s); expect_identical(as.integer(cvvar:::.draw_folds(cv_design(5L, strat), y)), cvvar:::.rrng_draw_folds(s, 5L, strat, y))
    }
  }
})

test_that("the block engine gives the R path's runs", {
  set.seed(5); n <- 90; df <- data.frame(a = rnorm(n), b = rnorm(n), c = rexp(n)); df$y <- factor(rbinom(n, 1, plogis(df$a - df$b)), levels = 0:1)
  m <- as_cv_model(glm(y ~ ., binomial, data = df), df); expect_true(is.list(m$cpp))
  go <- function(eng) { op <- options(cvvar.engine = eng); on.exit(options(op))
    haven_runs(list(glm = m), df[, 1:3], df$y, design = cv_design(5L, TRUE), metric = c("brier", "auc"), R = 3L, B = 40L, RQ = 15L, layers = 20L, S = 25L, seed = 2L) }
  a <- go(FALSE); b <- go(TRUE)
  for (k in 1:2) for (f in c("est", "s2", "null", "n_null", "obs_sum", "obs_count")) expect_equal(b$sweeps[[k]][[f]], a$sweeps[[k]][[f]], tolerance = 1e-13)
  expect_equal(b$sweeps[[1]]$contrib, a$sweeps[[1]]$contrib, tolerance = 1e-13)
  for (f in c("full_est", "half_est", "half_null", "full_null")) expect_equal(b$synthetic[[f]], a$synthetic[[f]], tolerance = 1e-13)
  for (f in c("est", "s2", "null", "contrib", "n_not_converged")) expect_equal(b$full[[f]], a$full[[f]], tolerance = 1e-13)
  expect_equal(b$synthetic$layers[[1]]$est, a$synthetic$layers[[1]]$est, tolerance = 1e-13)
})

test_that("permutations from the C++ generator equal replicate(B, sample.int(n))", {
  RNGkind("Mersenne-Twister", "Inversion", "Rejection"); set.seed(321); P <- replicate(7, sample.int(53))
  expect_identical(cvvar:::.rrng_perms(321L, 53L, 7L), P)
})

test_that("the block engine runs cv.glmnet and rpart models as the R path does (K-fold and leave-one-out)", {
  skip_if_not_installed("glmnet"); skip_if_not_installed("rpart")
  set.seed(6); n <- 60; df <- data.frame(matrix(rnorm(n * 5), n, 5)); df$y <- factor(rbinom(n, 1, plogis(df$X1 - df$X2)), levels = 0:1)
  ms <- list(lasso = as_cv_model(glmnet::cv.glmnet(as.matrix(df[, 1:5]), df$y, family = "binomial", nfolds = 4), df, s = "lambda.min", outcome = "y"),
             cart = as_cv_model(rpart::rpart(y ~ ., data = df, method = "class", control = rpart::rpart.control(minsplit = 8, cp = 0.005)), df))
  for (m in ms) expect_identical(m$cpp$kind %in% c(3L, 4L), TRUE)
  go <- function(eng, design, R) { op <- options(cvvar.engine = eng); on.exit(options(op))
    suppressWarnings(haven_runs(ms, df[, 1:5], df$y, design = design, metric = c("brier", "auc"), R = R, B = 4L, RQ = 4L, seed = 7L)) }
  for (cfg in list(list(cv_design(5L), 2L), list(cv_design_loo(), 1L))) {
    a <- go(FALSE, cfg[[1]], cfg[[2]]); b <- go(TRUE, cfg[[1]], cfg[[2]])
    for (f in c("null", "n_null", "n_warn", "n_no_pred")) expect_identical(b$full[[f]], a$full[[f]], label = f)
    expect_equal(b$full$est, a$full$est, tolerance = 1e-12)   # the R path's cv.glmnet predicts through R's matrix product
    for (f in c("s2", "contrib")) expect_equal(b$full[[f]], a$full[[f]], tolerance = 1e-13, label = f)   # as for the other kinds: summation order
    expect_equal(b$sweeps[[1]]$est, a$sweeps[[1]]$est, tolerance = 1e-12); expect_identical(b$sweeps[[1]]$obs_count, a$sweeps[[1]]$obs_count)
    for (f in c("s2", "obs_sum")) expect_equal(b$sweeps[[1]][[f]], a$sweeps[[1]][[f]], tolerance = 1e-13, label = f)
    for (f in c("full_est", "half_est")) expect_equal(b$synthetic[[f]], a$synthetic[[f]], tolerance = 1e-13, label = f)   # last-digit rounding
  }
})

test_that("a mixed set runs its C++ models in the engine and the rest in R, with the runs of the all-R path", {
  skip_if_not_installed("ranger"); skip_if_not_installed("rpart")
  set.seed(9); n <- 80; df <- data.frame(a = rnorm(n), b = rnorm(n), c = rnorm(n)); df$y <- factor(rbinom(n, 1, plogis(df$a - df$b)), levels = 0:1)
  ms <- list(glm = as_cv_model(glm(y ~ ., binomial, data = df), df),
             rf = as_cv_model(ranger::ranger(y ~ ., data = df, probability = TRUE, num.trees = 30, num.threads = 1), df),
             cart = as_cv_model(rpart::rpart(y ~ ., data = df, method = "class", control = rpart::rpart.control(minsplit = 8, cp = 0.01)), df))
  go <- function(eng) { op <- options(cvvar.engine = eng); on.exit(options(op))
    haven_runs(ms, df[, c("a", "b", "c")], df$y, design = cv_design(5L), metric = c("brier", "auc"), R = 2L, B = 6L, RQ = 5L, seed = 3L, layers = 10L, S = 4L) }
  a <- go(FALSE); b <- go(TRUE)
  expect_identical(dimnames(b$full$est), dimnames(a$full$est))
  for (f in c("est", "null", "n_null", "n_warn", "n_no_pred")) expect_identical(b$full[[f]], a$full[[f]], label = f)
  for (f in c("s2", "contrib")) expect_equal(b$full[[f]], a$full[[f]], tolerance = 1e-13, label = f)
  for (k in 1:2) { expect_identical(b$sweeps[[k]]$est, a$sweeps[[k]]$est); expect_equal(b$sweeps[[k]]$obs_sum, a$sweeps[[k]]$obs_sum, tolerance = 1e-13) }
  for (f in c("full_est", "half_est", "full_null", "half_n_null")) expect_identical(b$synthetic[[f]], a$synthetic[[f]], label = f)
  expect_identical(b$synthetic$layers[[1]]$est, a$synthetic$layers[[1]]$est)
  expect_equal(haven_score(b)$lines, haven_score(a)$lines, tolerance = 1e-10)
})

test_that("cv_run() runs leave-one-out and leave-pair-out in the engine for C++ models, mixed with R models, as the R path does", {
  skip_if_not_installed("glmnet"); skip_if_not_installed("rpart")
  set.seed(9); n <- 40; df <- data.frame(matrix(rnorm(n * 4), n, 4)); df$y <- factor(rbinom(n, 1, plogis(df$X1 - df$X2)), levels = 0:1)
  ms <- list(glm = as_cv_model(glm(y ~ ., data = df, family = binomial), df),
             lasso = as_cv_model(glmnet::cv.glmnet(as.matrix(df[, 1:4]), df$y, family = "binomial", nfolds = 3), df, s = "lambda.min", outcome = "y"),
             mean = cv_model(fit = function(x, y, seed) mean(y), predict = function(object, newx) rep(object, nrow(newx)), name = "mean"),
             cart = as_cv_model(rpart::rpart(y ~ ., data = df, method = "class", control = rpart::rpart.control(minsplit = 8, cp = 0.005)), df))
  go <- function(eng) { op <- options(cvvar.engine = eng); on.exit(options(op))
    suppressWarnings(cv_run(ms, df[, 1:4], df$y, cv_design_loo(), c("brier", "auc", "logloss"), folds = seq_len(n), model_seed = 3L, contrib = TRUE)) }
  a <- go(FALSE); b <- go(NULL)
  for (f in c("est", "defined", "null", "n_null", "n_rank_deficient", "n_not_converged", "n_no_pred", "n_warn")) expect_equal(b[[f]], a[[f]], tolerance = 1e-12, label = f)
  for (f in c("s2", "contrib")) expect_equal(b[[f]], a[[f]], tolerance = 1e-12, label = f)   # summation order
})
