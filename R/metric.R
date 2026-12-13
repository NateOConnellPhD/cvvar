## Metrics -----------------------------------------------------------------------

## Predictions of a binary outcome are clamped to [1e-6, 1 - 1e-6] before every
## binary metric, so that the log-loss is finite.
.P_EPS <- 1e-6
.clamp_prob <- function(p, eps = .P_EPS) pmin(pmax(as.numeric(p), eps), 1 - eps)

#' A performance metric
#'
#' A metric turns the held-out predictions of one CV run into an estimate and into each observation's held-out
#' contribution, the part of the estimate that belongs to that observation. Every built-in metric is computed in C++.
#'
#' Built in, for a binary outcome (predictions are probabilities; a class prediction is 1 when the probability exceeds
#' `threshold`):
#' `"brier"`, `"logloss"`, `"auc"`, `"pr_auc"` (average precision; alias `"average_precision"`), `"gini"`
#' (2 AUC - 1; alias `"somers_d"`), `"rank_loss"` (1 - AUC), `"misclass"`, `"accuracy"`, `"sensitivity"` (aliases
#' `"recall"`, `"tpr"`), `"specificity"` (alias `"tnr"`), `"balanced_accuracy"`, `"precision"` (alias `"ppv"`),
#' `"f1"`, `"mcc"`, `"abs_error"`, `"spherical"`.
#'
#' For a continuous outcome: `"mse"`, `"rmse"`, `"mae"`, `"r2"`, `"huber"` (`delta`), `"pinball"` (quantile loss,
#' `tau`), `"logcosh"`, `"msle"`, `"mape"`, `"poisson_deviance"`, `"gamma_deviance"`.
#'
#' The AUC and its relatives and the PR-AUC are computed within folds: each case is compared with the observations of
#' its own fold, and the comparisons are pooled over folds; under leave-one-out they come from leave-pair-out fits.
#' A metric that is a function of averages (R^2, RMSE, sensitivity, specificity, balanced accuracy, precision, F1,
#' MCC) has as contributions its linearization, and the PR-AUC the empirical influence of each observation.
#'
#' A unit-level metric of your own is given by its loss: `loss(y, p)` returns the loss of each held-out observation,
#' and the estimate is their mean. It runs in R.
#'
#' @param name A built-in metric name, or the name of a metric you define.
#' @param loss For a metric you define, a function of the outcomes and the predictions returning one loss per
#'   observation.
#' @param outcome `"binary"` or `"continuous"`, for a metric you define.
#' @param range For a metric you define, the range of values it can take; interval ends are clipped to it. Built-in
#'   metrics carry their own.
#' @param threshold For the binary class metrics, the probability above which the class prediction is 1 (0.5).
#' @param delta For `"huber"`, the point where the loss turns from quadratic to linear (1).
#' @param tau For `"pinball"`, the quantile (0.5).
#' @return An object of class `cv_metric`.
#' @export
cv_metric <- function(name, loss = NULL, outcome = NULL, range = c(-Inf, Inf), threshold = NULL, delta = NULL, tau = NULL) {
  if (is.null(loss)) {
    key <- if (!is.null(.METRIC_ALIASES[[name]])) .METRIC_ALIASES[[name]] else name
    d <- .METRIC_TABLE[[key]]
    if (is.null(d)) stop("Unknown metric '", name, "'. Built in: ", paste(sort(c(names(.METRIC_TABLE), names(.METRIC_ALIASES))), collapse = ", "),
                         ". Supply `loss` to define one.", call. = FALSE)
    given <- list(threshold = threshold, delta = delta, tau = tau); given <- given[!vapply(given, is.null, TRUE)]
    if (length(given) && (is.na(d$param) || !identical(names(given), d$param)))
      stop("Metric '", key, "' takes ", if (is.na(d$param)) "no parameter" else paste0("the parameter `", d$param, "`"), ".", call. = FALSE)
    par <- if (length(given)) as.numeric(given[[1]]) else d$default
    nm <- if (length(given) && par != d$default) paste0(key, "_", d$param, format(par)) else key
    return(.builtin_metric(nm, d, par))
  }
  outcome <- match.arg(outcome, c("binary", "continuous"))
  if (!is.function(loss)) stop("`loss` must be a function of (y, p).", call. = FALSE)
  structure(list(name = name, kind = "unit", outcome = outcome, range = range, code = 0L, param = NA_real_, scale = c(at = 0, sign = 1),
                 eval = function(y, p, folds, K) {
                   if (outcome == "binary") p <- .clamp_prob(p)
                   l <- as.numeric(loss(y, p))
                   if (length(l) != length(y)) stop("The loss of metric '", name, "' must return one value per observation.", call. = FALSE)
                   list(estimate = mean(l), contrib = l, defined = all(is.finite(l)))
                 }),
            class = "cv_metric")
}

#' @export
print.cv_metric <- function(x, ...) { cat("Metric", x$name, "(", x$kind, ",", x$outcome, "outcome)\n"); invisible(x) }

## The built-in metrics: code of src/score_core.h, outcome, kind, range, parameter.
## scale: the power scale of the interval applies to u = sign * (value - at), the distance from the value at a perfect
## prediction (theory chat, December 8): losses from 0, metrics whose best value is 1 as 1 - metric.
## positive: the metric needs outcome_type "positive" or "count".
.mt <- function(code, outcome, range, kind = "unit", param = NA_character_, default = NA_real_, scale = c(at = 0, sign = 1), positive = FALSE)
  list(code = as.integer(code), outcome = outcome, range = range, kind = kind, param = param, default = default, scale = scale, positive = positive)
.METRIC_TABLE <- list(
  brier = .mt(1, "binary", c(0, 1)), logloss = .mt(2, "binary", c(0, Inf)), auc = .mt(3, "binary", c(0, 1), "pairwise", scale = c(at = 1, sign = -1)),
  misclass = .mt(7, "binary", c(0, 1), param = "threshold", default = 0.5), accuracy = .mt(8, "binary", c(0, 1), param = "threshold", default = 0.5, scale = c(at = 1, sign = -1)),
  sensitivity = .mt(9, "binary", c(0, 1), param = "threshold", default = 0.5, scale = c(at = 1, sign = -1)), specificity = .mt(10, "binary", c(0, 1), param = "threshold", default = 0.5, scale = c(at = 1, sign = -1)),
  balanced_accuracy = .mt(11, "binary", c(0, 1), param = "threshold", default = 0.5, scale = c(at = 1, sign = -1)), precision = .mt(12, "binary", c(0, 1), param = "threshold", default = 0.5, scale = c(at = 1, sign = -1)),
  f1 = .mt(13, "binary", c(0, 1), param = "threshold", default = 0.5, scale = c(at = 1, sign = -1)), mcc = .mt(14, "binary", c(-1, 1), param = "threshold", default = 0.5, scale = c(at = 1, sign = -1)),
  gini = .mt(15, "binary", c(-1, 1), "pairwise", scale = c(at = 1, sign = -1)), rank_loss = .mt(16, "binary", c(0, 1), "pairwise"),
  abs_error = .mt(17, "binary", c(0, 1)), spherical = .mt(18, "binary", c(0, 1), scale = c(at = 1, sign = -1)), pr_auc = .mt(27, "binary", c(0, 1), "pairwise", scale = c(at = 1, sign = -1)),
  mse = .mt(4, "continuous", c(0, Inf)), mae = .mt(5, "continuous", c(0, Inf)), r2 = .mt(6, "continuous", c(-Inf, 1), scale = c(at = 1, sign = -1)),
  rmse = .mt(19, "continuous", c(0, Inf)), huber = .mt(20, "continuous", c(0, Inf), param = "delta", default = 1),
  pinball = .mt(21, "continuous", c(0, Inf), param = "tau", default = 0.5), logcosh = .mt(22, "continuous", c(0, Inf)),
  msle = .mt(23, "continuous", c(0, Inf), positive = TRUE), mape = .mt(24, "continuous", c(0, Inf)),
  poisson_deviance = .mt(25, "continuous", c(0, Inf), positive = TRUE), gamma_deviance = .mt(26, "continuous", c(0, Inf), positive = TRUE))
.METRIC_ALIASES <- list(recall = "sensitivity", tpr = "sensitivity", tnr = "specificity", ppv = "precision",
                        somers_d = "gini", average_precision = "pr_auc")

.builtin_metric <- function(name, d, par) {
  binary <- d$outcome == "binary"
  structure(list(name = name, kind = d$kind, outcome = d$outcome, code = d$code, param = if (is.na(par)) 0 else par, range = d$range, scale = d$scale, positive = d$positive,
                 eval = function(y, p, folds, K) {
                   r <- .score_run_cpp(matrix(as.numeric(p), ncol = 1L), as.numeric(y), as.integer(folds), as.integer(K), d$code,
                                       if (is.na(par)) 0 else par, binary, TRUE, .P_EPS, if (binary) .NULL_LO else -Inf, if (binary) 1 - .NULL_LO else Inf)
                   list(estimate = r$est[1, 1], contrib = as.numeric(r$contrib[, 1, 1]), defined = isTRUE(r$defined[1, 1]))
                 }), class = "cv_metric")
}
.BUILTIN_METRICS <- lapply(stats::setNames(names(.METRIC_TABLE), names(.METRIC_TABLE)), function(k) .builtin_metric(k, .METRIC_TABLE[[k]], .METRIC_TABLE[[k]]$default))

## Metrics given as names or cv_metric objects -> named list of cv_metric
.as_metrics <- function(metric, outcome) {
  if (inherits(metric, "cv_metric")) metric <- list(metric)
  ms <- lapply(metric, function(m) if (inherits(m, "cv_metric")) m else cv_metric(m))
  names(ms) <- vapply(ms, `[[`, "", "name")
  if (anyDuplicated(names(ms))) stop("Metric names must be distinct.", call. = FALSE)
  bad <- names(ms)[vapply(ms, function(m) m$outcome != outcome, TRUE)]
  if (length(bad)) stop("Metric(s) ", paste(bad, collapse = ", "), " are for a ", if (outcome == "binary") "continuous" else "binary",
                        " outcome; the outcome is ", outcome, ".", call. = FALSE)
  ms
}
