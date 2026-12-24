## The simulation populations (inst/simulations/populations.R): the grid's datasets do not change when a covariate law is
## added, and the laws with dependence have the marginal distributions of "copula" and the correlations they are given.

.sim_env <- function() {
  e <- new.env(parent = globalenv()); src <- system.file("simulations", package = "cvvar")
  skip_if(!nzchar(src), "the simulation files are not installed")
  for (f in c("populations.R", "models.R", "jobs.R")) sys.source(file.path(src, f), envir = e)
  e
}

test_that("the grid's datasets are the ones of 0.0.0.9021", {
  e <- .sim_env()
  one <- function(part, key, index) { d <- e$sim_dataset(e$sim_build_cells(part)[[key]], index); X <- as.matrix(d$df[, setdiff(names(d$df), "y")])
    y <- if (is.factor(d$df$y)) as.numeric(d$df$y) - 1 else d$df$y; c(sum(X), sum(y), sum(d$folds), d$seed) }
  expect_equal(one("binary", "additive__copula__K5__fixed__noise0__80", 1L), c(127.6066570757, 18, 240, 100276324), tolerance = 1e-10)
  expect_equal(one("continuous", "interaction__copula__normal__K5__fixed__noise20__250", 3L), c(713.6287130599, -28.1648159384, 750, 270497191), tolerance = 1e-10)
  expect_equal(one("binary", "product__signmix__K5__fixed__noise0__250", 2L), c(402.4169288175, 82, 750, 270287252), tolerance = 1e-10)
  expect_identical(e$SIM_XLAWS[1:2], c("copula", "signmix"))
})

test_that("the laws with dependence keep the marginal distributions and have their correlations", {
  e <- .sim_env(); set.seed(11); N <- 20000L; cont <- c("x1", "x2", "x3", "x4", "x5", "x9", "x11", "x12")
  base <- e$sim_make_X(N, "copula", 10L); up <- upper.tri(diag(8))
  for (law in e$SIM_XDEP_LAWS) {
    X <- e$sim_make_X(N, law, 10L)
    expect_identical(colnames(X), colnames(base)); expect_false(anyNA(X)); expect_true(all(is.finite(X)))
    expect_lt(max(abs(apply(X[, cont], 2, stats::quantile, c(.1, .25, .5, .75, .9)) - apply(base[, cont], 2, stats::quantile, c(.1, .25, .5, .75, .9)))), 0.12)
    expect_lt(max(abs(colMeans(X[, c("x6", "x7", "x8_1", "x8_2", "x10", "z1")]) - c(0.4, 0.5, 0.3, 0.1, 0.5, 0.03))), 0.015)
    expect_lt(max(abs(colMeans(X[, c("w8", "w9", "w10")]) - c(0, 0, 0.5))), 0.03)                          # a normal, a t and a binary noise column
  }
  r <- function(X, rows = TRUE) stats::cor(X[rows, cont], method = "spearman")
  expect_lt(abs(mean(r(e$sim_make_X(N, "factor"))[up]) - 0.35 * 0.96), 0.03)
  B <- r(e$sim_make_X(N, "blocks")); expect_gt(min(B[1:4, 1:4][upper.tri(diag(4))]), 0.62); expect_gt(min(B[5:8, 5:8][upper.tri(diag(4))]), 0.62); expect_lt(max(B[1:4, 5:8]), 0.25); expect_gt(min(B[1:4, 5:8]), 0.14)
  G <- e$sim_make_X(N, "group"); expect_gt(mean(r(G, G[, "x6"] == 1)[up]), 0.62); expect_lt(abs(mean(r(G, G[, "x6"] == 0)[up])), 0.03)
  far <- function(X) mean(rowSums(abs(scale(X[, c("x1", "x3", "x9")])) > 2) == 3)                                # three normal columns beyond two SDs in the same row
  expect_gt(far(e$sim_make_X(N, "tcopula")), 4 * far(e$sim_make_X(N, "factor")))
  W <- e$sim_make_X(N, "blocks", 10L); S <- stats::cor(W[, paste0("w", 1:10)], method = "spearman")
  expect_gt(S[1, 2], 0.6); expect_lt(S[1, 6], 0.3)                                                               # w1, w2 share a block of five; w6 is in the next
})

test_that("the other signal profiles: the same signal level on other columns, and signal in the noise columns", {
  e <- .sim_env(); set.seed(12); N <- 40000L; X <- e$sim_make_X(N, "copula", 20L)
  expect_equal(stats::var(e$sim_eta_additive_b(X)), stats::var(e$sim_eta_additive(X)), tolerance = 0.03)
  expect_lt(abs(mean(e$sim_p_from_X("additive_b", X)) - mean(e$sim_p_from_X("additive", X))), 0.01)
  for (base in c("additive", "interaction")) for (lay in c("spread", "dense")) {
    dg <- paste0(base, "_", lay); ex <- e$sim_extra_signal(X, lay, e$SIM_BASE_VAR$continuous[[base]])
    expect_equal(stats::var(ex), e$SIM_BASE_VAR$continuous[[base]], tolerance = 0.05)
    expect_equal(e$sim_m_from_X(dg, X), e$sim_m_from_X(base, X) + ex)
    expect_lt(abs(mean(e$sim_p_from_X(dg, X)) - mean(e$sim_p_from_X(base, X))), 0.01)                        # the prevalence stays the base population's
    expect_equal(e$sim_s0_of(dg), e$sim_s0_of(base))
  }
  sp <- e$sim_extra_signal(X, "spread", 1); W <- X[, paste0("w", 1:20)]
  expect_gt(abs(stats::cor(sp, W[, "w1"])), 0.3); expect_lt(abs(stats::cor(sp, W[, "w2"])), 0.03)                 # every fourth noise column carries it
  expect_error(e$sim_extra_signal(X[, 1:14], "dense", 1), "noise columns")
  expect_identical(e$sim_p_interaction(X), stats::plogis(e$sim_logit_interaction(X)))
})

test_that("the robustness arms: 58 settings of each outcome type, apart from the grid's", {
  e <- .sim_env()
  for (part in c("binary", "continuous")) {
    cs <- e$sim_build_cells(part, Filter(function(a) a$arm %in% e$SIM_ROBUST_ARMS, e$sim_new_arms(part)))
    old <- c(e$sim_build_cells(part), e$sim_build_cells(part, Filter(function(a) !(a$arm %in% e$SIM_ROBUST_ARMS), e$sim_new_arms(part))))
    expect_length(cs, 58L); expect_identical(as.integer(table(vapply(cs, `[[`, "", "arm"))[c("xdep", "xplace", "xsignal")]), c(36L, 6L, 16L))
    expect_false(any(names(cs) %in% names(old)))
    base <- sub("^additive_b__", "additive__", sub("_(spread|dense)__", "__", names(cs)))                          # the same setting with the grid's signal profile
    expect_true(all(sub("__(factor|blocks|group|tcopula)__", "__copula__", base) %in% names(old)))
    s1 <- vapply(cs, function(cl) e$sim_observed_seed(cl, 1L), 1L); s0 <- vapply(old, function(cl) e$sim_observed_seed(cl, 1L), 1L)
    expect_false(anyDuplicated(s1) > 0L); expect_false(any(s1 %in% s0))
    t1 <- vapply(cs, e$sim_truth_seed, 1L); expect_false(anyDuplicated(t1) > 0L); expect_false(any(t1 %in% vapply(old, e$sim_truth_seed, 1L)))
    for (k in c(1L, length(cs))) { d <- e$sim_dataset(cs[[k]], 1L); expect_equal(nrow(d$df), cs[[k]]$n); expect_equal(ncol(d$df), 15L + cs[[k]]$p_noise); expect_false(anyNA(d$df)) }
  }
})
