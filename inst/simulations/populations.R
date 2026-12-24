## =================================================================================================
## Populations, grid cells and seeds of the simulations of
## the HAVEN paper (O'Connell and Speiser, 2026, Efficient estimation of cross-validation variance).
##
## Every dataset is regenerated from its seed. Nothing here estimates anything; the estimator is the
## cvvar package.
## =================================================================================================

SIM_BASE_SEED <- 20260920L
SIM_RNG_KIND  <- c("Mersenne-Twister", "Inversion", "Rejection")
SIM_SIGNAL_DGMS <- c("additive_b", "additive_spread", "additive_dense", "interaction_spread", "interaction_dense")   # other signal profiles (the xplace and xsignal arms)
SIM_DGMS <- list(binary = c("additive", "interaction", "rare_interaction", "rare_additive", "product", "add_low", "add_high", "disc", SIM_SIGNAL_DGMS),
                 continuous = c("additive", "interaction", "product", "add_low", "add_high", "disc", SIM_SIGNAL_DGMS))      # append only (seeds use the position)
SIM_XLAWS <- c("copula", "signmix", "factor", "blocks", "group", "tcopula")      # append only (seeds use the position)
SIM_XDEP_LAWS <- c("factor", "blocks", "group", "tcopula")                        # the laws with dependence among the covariates (the xdep arm)
SIM_FOLD_RULES <- c("fixed", "stratified")
SIM_ELAWS <- c("t5", "normal", "skew_x")
SIM_MIN_CASES <- 2L
SIM_CART_CONTROL <- list(minsplit = 10L, minbucket = 3L, cp = 0.001)

sim_safe_seed <- function(x) { z <- as.double(x) %% (.Machine$integer.max - 1); as.integer(z + 1) }

## ---- covariates (14 columns, both grids) --------------------------------------------------------
SIM_X_NAMES <- c("x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8_1", "x8_2", "x9", "x10", "z1", "x11", "x12")

sim_latent_to_continuous <- function(Z) {
  stopifnot(ncol(Z) == 8L)
  U <- pmin(pmax(pnorm(Z), 1e-10), 1 - 1e-10)
  x1 <- 1.2 * qnorm(U[, 1])
  x2 <- 1.5 * qt(U[, 2], df = 5) / sqrt(1.5^2 * 5 / 3)
  x3 <- qnorm(U[, 3])
  x4 <- 0.25 * qnorm(U[, 4])
  x5 <- (qgamma(U[, 5], shape = 2, rate = 0.5) - 4) / sqrt(8)
  x9 <- 3 * qnorm(U[, 6])
  mu11 <- exp(0.6^2 / 2); sd11 <- sqrt(exp(0.6^2) * (exp(0.6^2) - 1))
  x11 <- (qlnorm(U[, 7], meanlog = 0, sdlog = 0.6) - mu11) / sd11
  mu12 <- 2 / 7; sd12 <- sqrt(2 * 5 / (7^2 * 8))
  x12 <- (qbeta(U[, 8], shape1 = 2, shape2 = 5) - mu12) / sd12
  cbind(x1 = x1, x2 = x2, x3 = x3, x4 = x4, x5 = x5, x9 = x9, x11 = x11, x12 = x12)
}
sim_assemble_X <- function(C, x6, x7, x8, x10, z1) {
  X <- cbind(x1 = C[, "x1"], x2 = C[, "x2"], x3 = C[, "x3"], x4 = C[, "x4"], x5 = C[, "x5"],
             x6 = x6, x7 = x7, x8_1 = as.numeric(x8 == 1), x8_2 = as.numeric(x8 == 2),
             x9 = C[, "x9"], x10 = x10, z1 = z1, x11 = C[, "x11"], x12 = C[, "x12"]) * 1
  X[, SIM_X_NAMES, drop = FALSE]
}
sim_draw_discrete <- function(n) list(x6 = rbinom(n, 1, 0.4), x7 = rbinom(n, 1, 0.5),
                                      x8 = sample(0:2, n, replace = TRUE, prob = c(0.6, 0.3, 0.1)),
                                      x10 = rbinom(n, 1, 0.5), z1 = rbinom(n, 1, 0.03))
sim_make_X_copula <- function(n) { C <- sim_latent_to_continuous(matrix(rnorm(n * 8L), n, 8L)); d <- sim_draw_discrete(n); sim_assemble_X(C, d$x6, d$x7, d$x8, d$x10, d$z1) }
## sign mixture: (x1, x2) and (x3, x5) share a random sign on the latent scale
sim_make_X_signmix <- function(n) {
  d <- sim_draw_discrete(n); E <- matrix(rnorm(n * 8L), n, 8L); s <- 2 * rbinom(n, 1, 0.5) - 1
  Z1 <- E[, 1]; Z2 <- s * 0.8 * Z1 + 0.6 * E[, 2]; Z3 <- E[, 3]; Z5 <- s * 0.8 * Z3 + 0.6 * E[, 5]
  C <- sim_latent_to_continuous(cbind(Z1, Z2, Z3, E[, 4], Z5, E[, 6], E[, 7], E[, 8]))
  sim_assemble_X(C, d$x6, d$x7, d$x8, d$x10, d$z1)
}
## pure-noise columns: 70% normal, 20% t5, 10% binary
sim_make_noise <- function(n, p_noise) {
  if (!p_noise) return(NULL)
  kind <- rep(c("n", "t", "b"), times = c(ceiling(0.7 * p_noise), ceiling(0.2 * p_noise), p_noise))[seq_len(p_noise)]
  W <- matrix(NA_real_, n, p_noise, dimnames = list(NULL, paste0("w", seq_len(p_noise))))
  for (j in seq_len(p_noise)) W[, j] <- switch(kind[j], n = rnorm(n), t = rt(n, df = 5) / sqrt(5 / 3), b = rbinom(n, 1, 0.5))
  W
}
## ---- covariates with dependence (the xdep arm) ----------------------------------------------------
## The same fourteen columns with the same marginal distributions, and the same kinds of noise column, drawn with
## dependence. Every continuous column is the marginal transform of a standard normal latent variable that "copula"
## uses, and a discrete column is a latent variable cut at the quantiles of its probabilities; only the joint law of
## the latent variables changes. Under "copula" all of them are independent.
##   factor   one common factor: every two latent variables (signal, discrete and noise columns alike) have correlation 0.35
##   blocks   correlated blocks: x1 to x4 with x6 and x7; x5, x9, x11, x12 with x8, x10 and z1; noise columns in blocks of
##            five. Correlation 0.7 within a block and 0.2 between blocks
##   group    the correlation depends on a binary column: in the rows with x6 = 1 every two continuous latent variables
##            (signal and noise) have correlation 0.7, in the rows with x6 = 0 they are independent. The discrete columns
##            are drawn as under "copula"
##   tcopula  the factor law with one scale per row: the latent variables are divided by sqrt(chi-square_4 / 4), a t copula
##            with 4 degrees of freedom, so a row tends to be extreme in every column at once
sim_noise_kind <- function(p_noise) rep(c("n", "t", "b"), times = c(ceiling(0.7 * p_noise), ceiling(0.2 * p_noise), p_noise))[seq_len(p_noise)]
sim_unit <- function(u) pmin(pmax(u, 1e-10), 1 - 1e-10)
sim_noise_from_latent <- function(L) {                 # L: n x p_noise standard normal latent variables; the kinds of sim_make_noise()
  p <- ncol(L); kind <- sim_noise_kind(p); W <- matrix(NA_real_, nrow(L), p, dimnames = list(NULL, paste0("w", seq_len(p))))
  for (j in seq_len(p)) W[, j] <- switch(kind[j], n = L[, j], t = qt(sim_unit(pnorm(L[, j])), df = 5) / sqrt(5 / 3), b = as.numeric(L[, j] > 0))
  W
}
sim_discrete_from_latent <- function(D) list(x6 = as.numeric(D[, 1] > qnorm(0.6)), x7 = as.numeric(D[, 2] > 0), x8 = (D[, 3] > qnorm(0.6)) + (D[, 3] > qnorm(0.9)),
                                             x10 = as.numeric(D[, 4] > 0), z1 = as.numeric(D[, 5] > qnorm(0.97)))
sim_make_X_dep <- function(n, xlaw, p_noise = 0L) {
  q <- 13L + p_noise                                   # latent variables: 8 continuous (x1, x2, x3, x4, x5, x9, x11, x12), 5 discrete (x6, x7, x8, x10, z1), the noise columns
  E <- matrix(rnorm(n * q), n, q); Fc <- rnorm(n)
  if (xlaw == "factor") {
    L <- sqrt(0.35) * Fc + sqrt(0.65) * E; d <- sim_discrete_from_latent(L[, 9:13, drop = FALSE])
  } else if (xlaw == "blocks") {
    b <- c(1L, 1L, 1L, 1L, 2L, 2L, 2L, 2L, 1L, 1L, 2L, 2L, 2L, if (p_noise) 3L + (seq_len(p_noise) - 1L) %/% 5L)
    H <- matrix(rnorm(n * max(b)), n, max(b)); L <- sqrt(0.2) * Fc + sqrt(0.5) * H[, b, drop = FALSE] + sqrt(0.3) * E
    d <- sim_discrete_from_latent(L[, 9:13, drop = FALSE])
  } else if (xlaw == "group") {
    d <- sim_draw_discrete(n); g <- d$x6 == 1; L <- E; L[g, ] <- sqrt(0.7) * Fc[g] + sqrt(0.3) * E[g, , drop = FALSE]
  } else if (xlaw == "tcopula") {
    S <- sqrt(rchisq(n, df = 4) / 4); L <- qnorm(sim_unit(pt((sqrt(0.35) * Fc + sqrt(0.65) * E) / S, df = 4))); d <- sim_discrete_from_latent(L[, 9:13, drop = FALSE])
  } else stop("Unknown covariate law: ", xlaw)
  X <- sim_assemble_X(sim_latent_to_continuous(L[, 1:8, drop = FALSE]), d$x6, d$x7, d$x8, d$x10, d$z1)
  if (p_noise) cbind(X, sim_noise_from_latent(L[, 13L + seq_len(p_noise), drop = FALSE])) else X
}
sim_make_X <- function(n, xlaw = "copula", p_noise = 0L) {
  if (xlaw %in% SIM_XDEP_LAWS) return(sim_make_X_dep(n, xlaw, p_noise))
  X <- if (xlaw == "copula") sim_make_X_copula(n) else if (xlaw == "signmix") sim_make_X_signmix(n) else stop("Unknown covariate law: ", xlaw)
  W <- sim_make_noise(n, p_noise)
  if (is.null(W)) X else cbind(X, W)
}

## ---- binary outcomes ------------------------------------------------------------------------------
sim_clamp_prob <- function(p, eps = 1e-5) pmin(pmax(as.numeric(p), eps), 1 - eps)
sim_eta_additive <- function(X) 0.75 * X[, "x1"] - 0.55 * X[, "x2"] + 0.45 * X[, "x3"] + 0.50 * X[, "x5"] +
  0.55 * X[, "x6"] + 0.45 * X[, "x8_2"] + 0.25 * X[, "x11"]
sim_p_additive <- function(X, intercept = -1.85, gamma = 1) plogis(intercept + gamma * sim_eta_additive(X))
sim_logit_interaction <- function(X, intercept = -3.4) {
  x1 <- X[, "x1"]; x2 <- X[, "x2"]; x3 <- X[, "x3"]; x4 <- X[, "x4"]; x5 <- X[, "x5"]; x6 <- X[, "x6"]
  x8_1 <- X[, "x8_1"]; x8_2 <- X[, "x8_2"]; z1 <- X[, "z1"]; x11 <- X[, "x11"]; x12 <- X[, "x12"]
  intercept + 1.2 * x1 + 0.9 * x2 + 1.9 * (x3^2 - 1) + 0.3 * x4 + 1.0 * x5 + 0.6 * x6 +
    0.3 * x8_1 + 0.6 * x8_2 + 3.5 * z1 + 3.2 * sin(x11) + 1.8 * (x12 > 1.2) +
    0.35 * (x2^3 - 3 * x2) + 0.40 * (x1 * x2) + 0.45 * (x1 * x6) + 0.30 * (x3 * x8_2) + 0.35 * (x11 * (x12 > 1.2))
}
sim_p_interaction <- function(X, intercept = -3.4) plogis(sim_logit_interaction(X, intercept))
sim_p_product <- function(X, intercept = -1.75) plogis(intercept + 0.8 * X[, "x1"] + 1.5 * X[, "x1"] * X[, "x2"] +
                                                         1.0 * X[, "x3"] * X[, "x5"] + 0.6 * X[, "x6"] + 0.5 * X[, "x11"])
sim_p_disc <- function(X, intercept = -3.0) plogis(intercept + 2.8 * (X[, "x1"]^2 + X[, "x3"]^2 < 1.4) + 0.5 * X[, "x5"] + 0.6 * X[, "x6"])
## ---- other signal profiles ---------------------------------------------------------------------
## additive_b: the additive form with its signal on the columns that carry none in "additive": x9 (SD 3), x12 (beta), x4
## (SD 0.25), the balanced binary columns x7 and x10 and the rare binary column z1. Effects per SD in the order of
## "additive"'s, scaled so that under "copula" the index has the variance of "additive"'s (1.72); the binary intercept
## gives the same mean logit.
sim_eta_additive_b <- function(X) 0.9885 * (0.30 * X[, "x9"] - 0.55 * X[, "x12"] + 1.80 * X[, "x4"] + 1.00 * X[, "x7"] + 0.55 * X[, "x10"] + 2.00 * X[, "z1"])
## <base>_spread and <base>_dense: the base population with signal in the noise columns as well, on every fourth of them
## (spread) or on all of them (dense): equal effects per SD with alternating signs, scaled so that under "copula" the
## noise columns add to the index (the logit, or the mean) as much variance as the base population's index has. For a
## binary outcome the intercept is shifted so that the prevalence stays the base population's (0.23 and 0.22 under
## "copula"); for a continuous outcome the error scale is the base population's, so R2 rises (0.50 to 0.66).
SIM_BASE_VAR <- list(binary = c(additive = 1.72, interaction = 112.4), continuous = c(additive = 1.72, interaction = 1.80))
SIM_EXTRA_SHIFT <- c(additive = -0.29, interaction = -5.9)
sim_extra_signal <- function(X, layout, v) {
  W <- X[, grep("^w[0-9]+$", colnames(X)), drop = FALSE]; p <- ncol(W); if (!p) stop("The ", layout, " profile needs noise columns.")
  j <- if (layout == "spread") seq.int(1L, p, by = 4L) else seq_len(p); Z <- W[, j, drop = FALSE]
  b <- sim_noise_kind(p)[j] == "b"; if (any(b)) Z[, b] <- 2 * Z[, b] - 1                 # a binary column as -1 and 1: unit variance, as the other kinds
  sqrt(v / length(j)) * drop(Z %*% rep_len(c(1, -1), length(j)))
}
sim_profile_of <- function(dgm) { m <- regmatches(dgm, regexec("^(additive|interaction)_(spread|dense)$", dgm))[[1]]; if (length(m)) list(base = m[2], layout = m[3]) else NULL }
sim_p_from_X <- function(dgm, X) switch(dgm,
  additive_b = plogis(-2.41 + sim_eta_additive_b(X)),
  additive_spread = , additive_dense = , interaction_spread = , interaction_dense = {
    f <- sim_profile_of(dgm); plogis((if (f$base == "additive") -1.85 + sim_eta_additive(X) else sim_logit_interaction(X, -3.4)) + SIM_EXTRA_SHIFT[[f$base]] + sim_extra_signal(X, f$layout, SIM_BASE_VAR$binary[[f$base]])) },
  additive = sim_p_additive(X), add_low = sim_p_additive(X, -1.3777, 0.28), add_high = sim_p_additive(X, -2.2548, 1.35),
  interaction = sim_p_interaction(X, -3.4), rare_interaction = sim_p_interaction(X, -6.5), rare_additive = sim_p_additive(X, -4.0),
  product = sim_p_product(X), disc = sim_p_disc(X), stop("Unknown DGM: ", dgm))
sim_draw_y <- function(p, min_cases = SIM_MIN_CASES, max_tries = 200L) {
  n <- length(p)
  for (t in seq_len(max_tries)) { y <- rbinom(n, 1L, p); s <- sum(y); if (s >= min_cases && n - s >= min_cases) return(y) }
  NULL
}

## ---- continuous outcomes --------------------------------------------------------------------------
sim_m_interaction <- function(X) {
  x1 <- X[, "x1"]; x2 <- X[, "x2"]; x3 <- X[, "x3"]; x5 <- X[, "x5"]; x6 <- X[, "x6"]; x8_2 <- X[, "x8_2"]; x11 <- X[, "x11"]; x12 <- X[, "x12"]
  (1.2 * x1 + 0.9 * x2 + 1.9 * (x3^2 - 1) + 1.0 * x5 + 0.6 * x6 + 0.6 * x8_2 + 3.2 * sin(x11) + 1.8 * (x12 > 1.2) +
     0.40 * (x1 * x2) + 0.45 * (x1 * x6) + 0.35 * (x11 * (x12 > 1.2))) / 3
}
sim_m_product <- function(X) 0.8 * X[, "x1"] + 1.5 * X[, "x1"] * X[, "x2"] + 1.0 * X[, "x3"] * X[, "x5"] + 0.6 * X[, "x6"] + 0.5 * X[, "x11"]
sim_m_disc <- function(X) 2.8 * (X[, "x1"]^2 + X[, "x3"]^2 < 1.4) + 0.5 * X[, "x5"] + 0.6 * X[, "x6"]
sim_m_from_X <- function(dgm, X) switch(dgm, additive_b = sim_eta_additive_b(X),
                                        additive_spread = , additive_dense = , interaction_spread = , interaction_dense = {
                                          f <- sim_profile_of(dgm); sim_m_from_X(f$base, X) + sim_extra_signal(X, f$layout, SIM_BASE_VAR$continuous[[f$base]]) },
                                        additive = , add_low = , add_high = sim_eta_additive(X), interaction = sim_m_interaction(X),
                                        product = sim_m_product(X), disc = sim_m_disc(X), stop("Unknown DGM: ", dgm))
sim_s0_of <- function(dgm) switch(dgm, additive_b = , additive_spread = , additive_dense = 1.2405, interaction_spread = , interaction_dense = 1.2633, additive = 1.2405, add_low = 2.9531, add_high = 0.6203, interaction = 1.2633, product = 2.2176, disc = 1.4223, stop("Unknown DGM: ", dgm))
sim_sigma_from_X <- function(dgm, X) sim_s0_of(dgm) * exp(0.2 * X[, "x1"])
## standardized errors (mean 0, variance 1); skew_x: gamma errors, shape 2 where x3 < 0 and 20 where x3 >= 0
sim_draw_eps <- function(n, elaw, X) switch(elaw, t5 = rt(n, df = 5) * sqrt(3 / 5), normal = rnorm(n),
  skew_x = { k <- ifelse(X[, "x3"] < 0, 2, 20); (rgamma(n, shape = k, rate = 1) - k) / sqrt(k) }, stop("Unknown error law: ", elaw))

## One dataset of a cell from the current state of the generator.
sim_gen_data <- function(cell, n = cell$n) {
  if (!is.null(cell$gen)) return(cell$gen(n))                    # populations of their own (the depth study)
  if (cell$part == "binary") {
    X <- sim_make_X(n, cell$xlaw, cell$p_noise)
    p <- sim_clamp_prob(sim_p_from_X(cell$dgm, X), eps = 1e-8)
    y <- sim_draw_y(p, max_tries = 1000L)
    if (is.null(y)) stop("The true law could not produce ", SIM_MIN_CASES, " of each class in 1000 draws.")
    list(X = X, y = y)
  } else {
    X <- sim_make_X(n, cell$xlaw, cell$p_noise); m <- sim_m_from_X(cell$dgm, X); s <- sim_sigma_from_X(cell$dgm, X)
    list(X = X, y = m + s * sim_draw_eps(n, cell$elaw, X))
  }
}

## The data frame the models are fit to: the covariates and the outcome y (a factor with levels 0, 1 for a binary outcome).
sim_frame <- function(d, part) {
  df <- as.data.frame(d$X)
  df$y <- if (part == "binary") factor(d$y, levels = c(0, 1)) else d$y
  df
}

## ---- grid cells -----------------------------------------------------------------------------------
## The 44 cells of each grid, the cells outside it, and their keys.
sim_arms <- function(part) {
  base <- list(
    list(arm = "spine",  dgm = c("additive", "interaction"), n = c(80L, 100L, 250L, 500L, 1000L)),
    list(arm = "signal", dgm = c("add_low", "add_high"), n = c(250L, 1000L)),
    list(arm = "noise",  dgm = c("additive", "interaction"), n = c(80L, 250L, 1000L), p_noise = 20L),
    list(arm = "K10",    dgm = c("additive", "interaction"), n = c(80L, 250L, 1000L), K = 10L))
  part_arms <- if (part == "binary") list(list(arm = "rare", dgm = "rare_additive", n = c(80L, 250L), fold_rule = c("fixed", "stratified")))
               else list(list(arm = "errors", dgm = "additive", elaw = c("t5", "skew_x"), n = c(250L, 1000L)))
  tail <- list(
    list(arm = "xmis", dgm = "product", xlaw = c("copula", "signmix"), n = c(80L, 250L), truth = "nested"),
    list(arm = "disc", dgm = "disc", n = c(250L, 1000L)),
    list(arm = "highdim", dgm = c("additive", "interaction"), n = 80L,  p_noise = 100L, models = c("lasso", "knn", "cart", "rf")),
    list(arm = "highdim", dgm = c("additive", "interaction"), n = 80L,  p_noise = 300L, models = c("lasso", "knn", "cart", "rf")),
    list(arm = "highdim", dgm = c("additive", "interaction"), n = 250L, p_noise = 300L, models = c("lasso", "knn", "cart", "rf")),
    list(arm = "highdim", dgm = c("additive", "interaction"), n = 500L, p_noise = 600L, models = c("lasso", "knn", "cart", "rf")))
  c(base, part_arms, tail)
}
sim_new_arms <- function(part) list(
  list(arm = "pm",      dgm = c("additive", "interaction"), n = 250L, p_noise = 5L),
  list(arm = "pm",      dgm = c("additive", "interaction"), n = 250L, p_noise = 10L),
  list(arm = "pm",      dgm = c("additive", "interaction"), n = 250L, p_noise = 15L),
  list(arm = "loo",     dgm = c("additive", "interaction"), n = c(80L, 100L), K = "loo"),
  list(arm = "hdlarge", dgm = c("additive", "interaction"), n = 1000L, p_noise = 1200L, models = "lasso"),
  list(arm = "hdlarge2k", dgm = c("additive", "interaction"), n = 2000L, p_noise = 2400L, models = "lasso"),
  ## covariates with dependence: the reference populations under each law, with twenty noise columns at n = 250, and the
  ## two correlated laws with 300 noise columns at n = 250. Each has the same setting under "copula" in the grid.
  list(arm = "xdep",    dgm = c("additive", "interaction"), xlaw = SIM_XDEP_LAWS, n = c(80L, 250L, 1000L)),
  list(arm = "xdep",    dgm = c("additive", "interaction"), xlaw = SIM_XDEP_LAWS, n = 250L, p_noise = 20L),
  list(arm = "xdep",    dgm = c("additive", "interaction"), xlaw = c("factor", "blocks"), n = 250L, p_noise = 300L, models = c("lasso", "knn", "cart", "rf")),
  ## signal in the noise columns: on every fourth (spread) and on all (dense), with 20 and with 300 of them at n = 250,
  ## under the independent law and the blocks law. The grid and the xdep arm have the same settings with no signal there.
  list(arm = "xsignal", dgm = c("additive_spread", "additive_dense", "interaction_spread", "interaction_dense"), xlaw = c("copula", "blocks"), n = 250L, p_noise = 20L),
  list(arm = "xsignal", dgm = c("additive_spread", "additive_dense", "interaction_spread", "interaction_dense"), xlaw = c("copula", "blocks"), n = 250L, p_noise = 300L, models = c("lasso", "knn", "cart", "rf")),
  ## the additive signal on the other columns, under the independent law and the blocks law
  list(arm = "xplace",  dgm = "additive_b", xlaw = c("copula", "blocks"), n = c(80L, 250L, 1000L)))
SIM_ROBUST_ARMS <- c("xdep", "xsignal", "xplace")                                     # the arms of the robustness run

SIM_TRUTH_BY_N <- c(`80` = 3000L, `100` = 3000L, `250` = 2000L, `500` = 1500L, `1000` = 1000L, `2000` = 1000L)

sim_build_cells <- function(part, arms = sim_arms(part), datasets = 100L) {
  first_model <- if (part == "binary") "glm" else "lm"
  cells <- list()
  for (arm in arms) {
    g <- expand.grid(dgm = arm$dgm, xlaw = if (is.null(arm$xlaw)) "copula" else arm$xlaw,
                     elaw = if (part == "binary") NA_character_ else if (is.null(arm$elaw)) "normal" else arm$elaw,
                     n = arm$n, fold_rule = if (is.null(arm$fold_rule)) "fixed" else arm$fold_rule, stringsAsFactors = FALSE)
    for (i in seq_len(nrow(g))) {
      n <- as.integer(g$n[i]); Klab <- if (is.null(arm$K)) "5" else as.character(arm$K); K <- if (Klab == "loo") n else as.integer(Klab)
      cell <- list(part = part, arm = arm$arm, dgm = g$dgm[i], xlaw = g$xlaw[i], elaw = g$elaw[i], n = n, K = K, K_label = Klab,
                   fold_rule = g$fold_rule[i], p_noise = if (is.null(arm$p_noise)) 0L else as.integer(arm$p_noise),
                   models = if (is.null(arm$models)) c(first_model, "lasso", "knn", "cart", "rf") else arm$models,
                   datasets = datasets, truth_kind = if (identical(arm$truth, "nested")) "nested" else "plain",
                   Mtruth = SIM_TRUTH_BY_N[[as.character(n)]], Mx = 300L, Ry = 50L, M_noise = 500L, truth_sizes = integer(0))
      cell$key <- if (part == "binary") paste(cell$dgm, cell$xlaw, paste0("K", cell$K), cell$fold_rule, paste0("noise", cell$p_noise), cell$n, sep = "__")
                  else paste(cell$dgm, cell$xlaw, cell$elaw, paste0("K", cell$K), cell$fold_rule, paste0("noise", cell$p_noise), cell$n, sep = "__")
      cells[[cell$key]] <- cell
    }
  }
  cells
}

## ---- seeds ----------------------------------------------------------------------------------------
sim_cell_offset <- function(cell) {
  o <- 101 * match(cell$dgm, SIM_DGMS[[cell$part]]) + 7 * match(cell$xlaw, SIM_XLAWS) + 3 * match(cell$fold_rule, SIM_FOLD_RULES) +
    1009 * cell$K + 10009 * cell$p_noise
  if (cell$part == "continuous") o <- o + 31 * match(cell$elaw, SIM_ELAWS)
  o
}
sim_observed_seed <- function(cell, index) {
  if (!is.null(cell$seed_base)) return(sim_safe_seed(as.double(cell$seed_base) + 1000003 * cell$n + 10007 * index))
  sim_safe_seed(as.double(SIM_BASE_SEED) + 1000003 * cell$n + 10007 * index + sim_cell_offset(cell))
}
sim_truth_seed <- function(cell) {
  if (!is.null(cell$seed_base)) return(sim_safe_seed(as.double(cell$seed_base) + 900001 + 37 * cell$n))
  sim_safe_seed(as.double(SIM_BASE_SEED) + 900001 + 37 * cell$n + sim_cell_offset(cell))
}
## the fixed fold assignment at size N: sample(rep(1:K, length.out = N)) after this seed
sim_fixed_fold_seed <- function(N, K) sim_safe_seed(SIM_BASE_SEED + 7919L * N + 97L * K)
## (drawn on a stream of its own, so the generator's state is left where it was)
sim_fixed_folds <- function(N, K) {
  st <- if (exists(".Random.seed", envir = globalenv(), inherits = FALSE)) get(".Random.seed", envir = globalenv()) else NULL
  on.exit(if (!is.null(st)) assign(".Random.seed", st, envir = globalenv()), add = TRUE)
  set.seed(sim_fixed_fold_seed(N, K)); sample(rep(seq_len(K), length.out = N))
}

## Observed dataset `index` of a cell, with the partition of its first full run.
sim_dataset <- function(cell, index) {
  do.call(RNGkind, as.list(SIM_RNG_KIND))
  set.seed(sim_observed_seed(cell, index)); d <- sim_gen_data(cell)
  folds <- if (cell$K >= cell$n) seq_len(cell$n) else if (cell$fold_rule == "random") NULL else if (cell$fold_rule == "fixed") sim_fixed_folds(cell$n, cell$K) else {
    f <- integer(cell$n); for (cl in unique(d$y)) { ii <- which(d$y == cl); f[ii] <- sample(rep(sample(seq_len(cell$K)), length.out = length(ii))) }; f }
  list(df = sim_frame(d, cell$part), folds = folds, seed = sim_observed_seed(cell, index))
}

## Fold seeds of the partitions: in the fixed arm every run at size N on a half or a
## synthetic dataset used the fixed assignment at N; full runs 2, 3, ... are new and keep cvvar's seeds.
## The function is self-contained (it runs in workers that have not sourced this file).
sim_fold_seed <- function(cell) {
  if (cell$fold_rule != "fixed" || cell$K >= cell$n) return(NULL)
  K <- cell$K; base <- as.double(SIM_BASE_SEED)
  f <- function(stage, N, i, j) if (stage == "full") NULL else as.integer((base + 7919 * N + 97 * K) %% (.Machine$integer.max - 1) + 1)
  environment(f) <- list2env(list(K = K, base = base), parent = baseenv())
  f
}
