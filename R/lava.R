## LAVA working model: wm_haven(lava = TRUE) (experimental) -------------------------------
##
## The ridge fit of the working model shrinks every slope. LAVA (Chernozhukov, Hansen and Liao, 2017) writes the slope
## as a dense part b plus a sparse part a and minimizes, on the training-standardized design with a free intercept,
##     mean loss + (r/2) sum(b^2) + lambda sum(|a|),
## so a few large slopes can leave the ridge shrinkage. Here r is the ridge fit's own penalty, held fixed (binary: its
## glmnet penalty; continuous: its penalty over the number of rows), and lambda is a fraction of
##     lambda_max = r * max|standardized ridge slope|,
## the smallest lambda at which the fit is the ridge fit: the fractions 10^(-j/10), j = 0, ..., 20, lambda_max taken on
## each training set. The fraction is chosen on the ridge fit's own folds by the same criterion (squared error, Brier
## score); ties go to the larger penalty, and fraction 1 is the ridge fit itself, which then stands unchanged.
## The fractions are tried from 1 downward, each fit starting from the one before. The first CV repetition stops once its
## error has not gone below its smallest value for .LAVA_PATIENCE fractions in a row and the other repetitions fit the
## same fractions; the fractions after that are not fitted. (Far down the path most slopes are in the sparse part and the
## fits are close to interpolating: they take most of the time and their error is far above the smallest.)
## The fits are in src/lava_core.h and src/ridge.cpp.
.LAVA_FR <- 10^(-(0:20) / 10)
.LAVA_PATIENCE <- 4L
.lava_pick <- function(cvm) { j <- which.min(cvm); if (!length(j) || !is.finite(cvm[1])) 1L else j }

## Continuous outcome. D: the design the ridge mean was fitted to (covariates and chosen products); rg: that fit; seed:
## its task seed (the same folds). Returns active = FALSE (the ridge fit stands) or the LAVA fit: beta0, beta, the
## residual scale sqrt(RSS / (n - 1 - df)) with the degrees of freedom of the fit at a fixed penalty, the fraction, the
## columns of the sparse part and the CV error at every fraction.
.lava_continuous <- function(D, y, rg, seed, nrep, nfold) {
  out <- list(active = FALSE, fraction = 1, j = 0L, sparse = integer(0))
  if (!isTRUE(rg$ok) || !(is.finite(rg$lambda) && rg$lambda > 0)) return(out)
  fid <- .ridge_folds_cpp(as.integer(seed), length(y), as.integer(nfold), as.integer(nrep))
  cvm <- colMeans(.lava_ls_cv(D, as.numeric(y), fid, rg$lambda, .LAVA_FR, .LAVA_PATIENCE)); out$cv <- cvm; j <- .lava_pick(cvm)
  if (j == 1L) return(out)
  f <- .lava_ls_fit(D, as.numeric(y), rg$lambda, .LAVA_FR[j]); if (!isTRUE(f$ok) || !all(is.finite(f$beta)) || !is.finite(f$sigma)) return(out)
  c(list(active = TRUE, fraction = .LAVA_FR[j], j = j - 1L, sparse = as.integer(f$sparse), cv = cvm), f[c("beta0", "beta", "sigma", "df", "rss", "tmax", "lambda")])
}

## Binary outcome. D: the design of the ridge logistic fit rg (covariates and chosen terms); seed: its task seed.
## Returns active = FALSE (the ridge fit stands) or theta (intercept and slopes in the columns' own units), the
## fraction, the columns of the sparse part and the CV Brier score at every fraction.
.lava_binary <- function(D, y, rg, seed, nrep, nfold) {
  out <- list(active = FALSE, fraction = 1, j = 0L, sparse = integer(0))
  if (!isTRUE(rg$ok) || !(is.finite(rg$lambda) && rg$lambda > 0)) return(out)
  n1 <- sum(y == 1L); n0 <- sum(y == 0L); nf <- min(nfold, n1, n0)
  fid <- .ridge_folds_cpp(as.integer(seed), length(y), as.integer(nf), as.integer(nrep), as.integer(y))
  cvm <- colMeans(.lava_logit_cv(D, as.numeric(y), rg$lambda, fid, .LAVA_FR, .LAVA_PATIENCE), na.rm = TRUE); out$cv <- cvm; j <- .lava_pick(cvm)
  if (j == 1L) return(out)
  f <- .lava_logit_fit(D, as.numeric(y), rg$lambda, .LAVA_FR[j]); if (!isTRUE(f$ok) || !all(is.finite(f$theta))) return(out)
  c(list(active = TRUE, fraction = .LAVA_FR[j], j = j - 1L, sparse = as.integer(f$sparse), cv = cvm, theta = as.numeric(f$theta)), f[c("tmax", "u", "gmax")])
}
