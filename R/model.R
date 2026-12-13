## Models ------------------------------------------------------------------------

#' A model, given by how to fit it and how to predict from it
#'
#' Use `cv_model()` for a model that has no fitted object `haven()` can refit
#' by itself (see [as_cv_model()]), or for a model with rules of your own.
#' Whatever `fit` does on a training set, fallbacks included, is the
#' procedure: cvvar never retries, replaces or discards a fit. A fit that
#' throws an error, or a prediction that is not a finite number for every
#' held-out observation, leaves that run without an estimate.
#'
#' Before every call of `fit` and of `predict`, R's random number generator is
#' set to the same seed, `model_seed`, so a model's own random numbers are held
#' fixed: runs differ only by their data and their partitions. `seed` is also passed to `fit` for models that take a seed of
#' their own.
#'
#' @param fit `function(x, y, seed)` returning a fitted object. `x` holds the
#'   training rows of the predictors as returned by `prepare`, a numeric matrix
#'   by default; `y` is numeric, 0/1 for a binary outcome.
#' @param predict `function(object, newx)` returning a numeric vector, the
#'   probability of the outcome 1 for a binary outcome.
#' @param name A name for the model.
#' @param n_coef Optional `function(x)` returning the number of coefficients of
#'   an unpenalized regression, used for the existence rule and reported with
#'   the interval.
#' @param prepare Optional `function(X)` turning a data frame of predictors
#'   into the input `fit` and `predict` take. It is applied once per dataset,
#'   to the observed data and to every synthetic dataset, and its result is
#'   subset by rows. The default turns numeric and logical columns into a
#'   numeric matrix.
#' @return An object of class `cv_model`.
#' @export
cv_model <- function(fit, predict, name = "model", n_coef = NULL, prepare = NULL) {
  if (!is.function(fit) || !is.function(predict)) stop("`fit` and `predict` must be functions.", call. = FALSE)
  pnum <- if (is.null(prepare)) function(M, codec) .decode_numeric(codec, M) else NULL   # synthetic data without a data frame
  if (is.null(prepare)) prepare <- .prepare_matrix
  structure(list(name = name, fit = fit, predict = predict, n_coef = n_coef, prepare = prepare, prepare_num = pnum, vars = NULL),
            class = "cv_model")
}

#' @export
print.cv_model <- function(x, ...) { cat("cv_model:", x$name, "\n"); invisible(x) }

.prepare_matrix <- function(X) {
  if (is.matrix(X)) { storage.mode(X) <- "double"; return(X) }
  ok <- vapply(X, function(v) is.numeric(v) || is.logical(v), TRUE)
  if (!all(ok)) stop("A cv_model receives a numeric matrix, but column(s) ", paste(names(X)[!ok], collapse = ", "),
                     " are not numeric. Encode them, or give the model a `prepare` function.", call. = FALSE)
  M <- as.matrix(X); storage.mode(M) <- "double"; M
}
