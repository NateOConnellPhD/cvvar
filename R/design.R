## CV procedures ---------------------------------------------------------------

#' A cross-validation procedure
#'
#' `cv_design()` is K-fold cross-validation: the observations are assigned at
#' random to K folds whose sizes differ by at most one, and each fold is
#' predicted by the model fit to the other K - 1. With `stratified = TRUE`
#' (binary outcomes only) the assignment is made within each class, so the
#' numbers of cases and of controls in any two folds differ by at most one.
#'
#' `cv_design_loo()` is leave-one-out. Under leave-one-out a pairwise metric
#' such as the AUC is computed by leave-pair-out: one fit per case-control
#' pair, both held out. `cv_design_lpo()` is the same procedure under the name
#' its pairwise metrics use. Both have one partition, so their split noise is
#' zero and one run is reported.
#'
#' @param K Number of folds, at least 2.
#' @param stratified Stratify the folds by class (binary outcomes).
#' @return An object of class `cv_design`.
#' @export
cv_design <- function(K, stratified = FALSE) {
  K <- as.integer(K)
  if (length(K) != 1L || is.na(K) || K < 2L) stop("K must be one integer of at least 2.", call. = FALSE)
  structure(list(type = "kfold", K = K, stratified = isTRUE(stratified)), class = "cv_design")
}

#' @rdname cv_design
#' @export
cv_design_loo <- function() structure(list(type = "loo", K = NA_integer_, stratified = FALSE), class = "cv_design")

#' @rdname cv_design
#' @export
cv_design_lpo <- function() cv_design_loo()

#' @export
print.cv_design <- function(x, ...) {
  if (x$type == "loo") cat("Leave-one-out (leave-pair-out for pairwise metrics)\n")
  else cat(x$K, "-fold cross-validation", if (x$stratified) ", stratified by class", "\n", sep = "")
  invisible(x)
}

## Number of folds of a run on N observations.
.n_folds <- function(design, N) if (design$type == "loo") N else design$K

## Draws the fold labels of one run on N observations from the current state of
## the generator: balanced folds, or folds stratified by class.
.draw_folds <- function(design, y, N = length(y)) {
  if (design$type == "loo") return(seq_len(N))
  K <- design$K
  if (!design$stratified) return(sample(rep(seq_len(K), length.out = N)))
  ## A class with one observation draws sample() of a single number (R's
  ## recycling behavior); the draws are kept as R makes them.
  f <- integer(N)
  for (cl in unique(y)) {
    ii <- which(y == cl)
    suppressWarnings(f[ii] <- sample(rep(sample(seq_len(K)), length.out = length(ii))))
  }
  f
}

## The half: the largest multiple of K not above n / 2 (K-fold), floor(n / 2)
## under leave-one-out.
.half_size <- function(design, n) {
  if (design$type == "loo") return(as.integer(n %/% 2L))
  K <- design$K
  h <- as.integer(K * (n %/% (2L * K)))
  if (h < 2L * K) stop("The half has ", h, " observations, too few for ", K, "-fold CV (n = ", n, ").", call. = FALSE)
  h
}

## Whether the partition of a synthetic dataset is the union of the partitions
## of its halves: the procedure has K equal folds and
## n = 2h. Stratified folds are equal only when each class count is a multiple
## of K, so stratified designs draw the full run's partition on its own.
.union_partition <- function(design, n, h) {
  design$type == "kfold" && !design$stratified && n == 2L * h
}
