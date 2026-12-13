## The working model's covariate distribution ---------------------------------
##
## The binary columns are drawn as observed rows. The continuous columns are
## drawn from a Gaussian copula given the binary columns: each continuous
## column is mapped to normal scores by its ranks, the scores are regressed on
## the binary columns, the residual covariance is a probabilistic PCA of a rank
## chosen by cross-validated Gaussian likelihood, and a draw is mapped back by
## interpolating the observed quantiles.

.binary_columns <- function(X) which(vapply(seq_len(ncol(X)), function(j) {
  u <- sort(unique(X[, j][is.finite(X[, j])])); length(u) <= 2L && all(u %in% c(0, 1)) }, logical(1)))

.normal_score_fit <- function(Xc) {
  n <- nrow(Xc); q <- ncol(Xc); Z <- matrix(NA_real_, n, q); maps <- vector("list", q)
  for (j in seq_len(q)) {
    r <- rank(Xc[, j], ties.method = "average"); Z[, j] <- stats::qnorm((r - 0.5) / n)
    maps[[j]] <- list(z = stats::qnorm((seq_len(n) - 0.5) / n), x = sort(Xc[, j]))
  }
  colnames(Z) <- colnames(Xc); list(Z = Z, maps = maps)
}

.inverse_normal_score <- function(Z, maps, col_names) {
  Xc <- matrix(NA_real_, nrow(Z), ncol(Z), dimnames = list(NULL, col_names))
  for (j in seq_len(ncol(Z))) Xc[, j] <- stats::approx(x = maps[[j]]$z, y = maps[[j]]$x, xout = Z[, j], rule = 2, ties = "ordered")$y
  Xc
}

.latent_design <- function(D) if (!ncol(D)) matrix(1, nrow(D), 1L) else cbind(1, D)

.fit_latent_mean <- function(D, Z, idx, ridge = 1e-6) {
  W <- .latent_design(D[idx, , drop = FALSE]); pen <- diag(ridge, ncol(W)); pen[1, 1] <- 0
  solve(crossprod(W) + pen, crossprod(W, Z[idx, , drop = FALSE]))
}

## Symmetrize and floor the eigenvalues at floor_eigen.
.make_pd <- function(S, floor_eigen = 1e-5) {
  S <- as.matrix(S); ee <- eigen((S + t(S)) / 2, symmetric = TRUE); vals <- pmax(ee$values, floor_eigen)
  ee$vectors %*% (vals * t(ee$vectors))
}

.ppca_covariance <- function(R, rank, floor_eigen = 1e-5) {
  q <- ncol(R)
  if (q == 1L) return(matrix(max(stats::var(R[, 1]), floor_eigen), 1L, 1L))
  S <- .make_pd(stats::cov(R), floor_eigen); ee <- eigen(S, symmetric = TRUE); vals <- pmax(ee$values, floor_eigen); U <- ee$vectors
  if (rank >= q) return(.make_pd(S, floor_eigen))
  if (rank <= 0L) return(diag(max(mean(vals), floor_eigen), q))
  psi <- max(mean(vals[(rank + 1L):q]), floor_eigen)
  load <- U[, seq_len(rank), drop = FALSE] %*% diag(sqrt(pmax(vals[seq_len(rank)] - psi, 0)), rank)
  .make_pd(load %*% t(load) + diag(psi, q), floor_eigen)
}

.gaussian_nll <- function(R, Sigma) {
  Sigma <- .make_pd(Sigma); ld <- as.numeric(determinant(Sigma, logarithm = TRUE)$modulus); Sinv <- solve(Sigma)
  0.5 * mean(ld + rowSums((R %*% Sinv) * R))
}

## Fit. `seed` is the task seed. Done in C++ (src/xgen.cpp, the same computation with Eigen's matrix operations, so
## the two agree to rounding); .xgen_fit_r() is the R code, kept for checking.
.xgen_fit <- function(X, seed, max_rank = 5L, cv_folds = 5L, ridge = 1e-6) {
  X <- as.matrix(X); storage.mode(X) <- "double"
  .xgen_fit_cpp(X, as.integer(seed), as.integer(max_rank), as.integer(cv_folds), as.numeric(ridge))
}
.xgen_fit_r <- function(X, seed, max_rank = 5L, cv_folds = 5L, ridge = 1e-6) {
  X <- as.matrix(X); n <- nrow(X); p <- ncol(X)
  bin_idx <- .binary_columns(X); cont_idx <- setdiff(seq_len(p), bin_idx)
  if (!length(cont_idx)) stop("The working model's covariate distribution needs at least one continuous covariate.", call. = FALSE)
  D <- if (length(bin_idx)) X[, bin_idx, drop = FALSE] else matrix(numeric(0), n, 0L)
  Xc <- X[, cont_idx, drop = FALSE]; ns <- .normal_score_fit(Xc); Z <- ns$Z; q <- ncol(Z)
  .set_task_seed(seed); cv_folds <- min(cv_folds, max(2L, floor(n / 25))); f <- sample(rep(seq_len(cv_folds), length.out = n))
  candidate_ranks <- unique(c(seq.int(0L, min(as.integer(max_rank), max(0L, q - 1L))), q))
  scores <- stats::setNames(rep(NA_real_, length(candidate_ranks)), candidate_ranks)
  for (ii in seq_along(candidate_ranks)) {
    rr <- candidate_ranks[ii]; fold_loss <- numeric(cv_folds)
    for (k in seq_len(cv_folds)) {
      tr <- which(f != k); va <- which(f == k); B <- .fit_latent_mean(D, Z, tr, ridge)
      Rtr <- Z[tr, , drop = FALSE] - .latent_design(D[tr, , drop = FALSE]) %*% B
      Rva <- Z[va, , drop = FALSE] - .latent_design(D[va, , drop = FALSE]) %*% B
      fold_loss[k] <- .gaussian_nll(Rva, .ppca_covariance(Rtr, rr))
    }
    scores[ii] <- mean(fold_loss)
  }
  rank_selected <- as.integer(candidate_ranks[which.min(scores)])
  B <- .fit_latent_mean(D, Z, seq_len(n), ridge); R <- Z - .latent_design(D) %*% B
  Sigma <- .ppca_covariance(R, rank_selected)
  list(X = X, n_obs = nrow(X), p = ncol(X), D = D, bin_idx = as.integer(bin_idx), cont_idx = as.integer(cont_idx), maps = ns$maps, B = B, Sigma = Sigma, chol_Sigma = chol(Sigma),
       rank = rank_selected, rank_scores = scores, col_names = colnames(X), cont_names = colnames(X)[cont_idx])
}

## Draw m rows from the current state of the generator.
## A draw of m rows: src/wmdraw.cpp, with R's random draws.
.xgen_draw <- function(object, m) {
  if (is.null(object$n_obs)) { object$n_obs <- nrow(object$X); object$p <- ncol(object$X) }
  .xgen_draw_cpp(object, as.integer(m))
}

## Evaluate `expr` on a stream of its own, seeded by `seed`, and put the
## generator back where it was, so the draws of the surrounding task are
## unchanged.
.on_stream <- function(seed, expr) {
  st <- get(".Random.seed", envir = globalenv(), inherits = FALSE)
  on.exit(assign(".Random.seed", st, envir = globalenv()), add = TRUE)
  set.seed(seed)
  expr
}
