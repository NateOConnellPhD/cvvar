## Ridge fits of the working model ---------------------------------------------
##
## Binary outcome: ridge logistic regression with glmnet's objective (covariates
## standardized, intercept unpenalized, constant columns given coefficient 0),
## penalty by the Brier score over `nrep` repetitions of stratified
## `nfold`-fold CV on glmnet's default 100-value path, with the fits done by
## cvvar's C++ Newton solver (src/ridge.cpp).
##
## Continuous outcome: ridge least squares in closed form on standardized
## covariates, penalty by squared error over `nrep` repetitions of
## `nfold`-fold CV on 100 penalties, error variance RSS / (n - 1 - tr H).
##
## `seed` is the task seed.

.ridge_binary <- function(X, y, nrep, nfold, seed) {
  n1 <- sum(y == 1L); n0 <- sum(y == 0L); a0 <- stats::qlogis(min(max(mean(y), 1e-6), 1 - 1e-6))
  out0 <- list(theta = c(a0, numeric(ncol(X))), lambda = Inf, ok = FALSE, edge = NA_character_, cv_brier = NA_real_)
  if (min(n1, n0) < 3L) return(out0)
  path <- .ridge_logit_glmnet_path(X, as.numeric(y))              # glmnet's default ridge path, solved in C++
  lam <- path$lambda; nf <- min(nfold, n1, n0)
  fid <- .ridge_folds_cpp(as.integer(seed), length(y), as.integer(nf), as.integer(nrep), as.integer(y))   # stratified folds on the stream of seed
  cvm <- .ridge_logit_cv_path(X, as.numeric(y), lam, fid)
  mc <- colMeans(cvm, na.rm = TRUE); if (!any(is.finite(mc))) return(out0)
  j <- which.min(mc)
  list(theta = path$coef[, j], lambda = lam[j], ok = TRUE, edge = if (j == 1L) "null" else if (j == length(lam)) "small" else "interior",
       cv_brier = mc[j])
}

.ridge_continuous <- function(X, y, nrep, nfold, seed, nlam = 100L) {
  n <- length(y); keep <- apply(X, 2, stats::var) > 0
  out0 <- list(beta0 = mean(y), beta = numeric(ncol(X)), sigma = stats::sd(y), lambda = Inf, df = 0, ok = FALSE, edge = NA_character_, cv_mse = NA_real_)
  if (!any(keep) || n < 2L * nfold) return(out0)
  fid <- .ridge_folds_cpp(as.integer(seed), n, as.integer(nfold), as.integer(nrep))
  f <- .ridge_ls_cv(X, y, fid, nlam)
  if (!isTRUE(f$ok)) return(out0)
  list(beta0 = f$beta0, beta = f$beta, sigma = f$sigma, lambda = f$lambda, df = f$df, ok = TRUE,
       edge = if (f$j == 1L) "null" else if (f$j == nlam) "small" else "interior", cv_mse = f$cv_mse)
}

.need <- function(pkg) if (!requireNamespace(pkg, quietly = TRUE)) stop("Package '", pkg, "' is needed here. Install it with install.packages('", pkg, "').", call. = FALSE)
