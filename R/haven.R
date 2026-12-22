## haven(): the front end -------------------------------------------------------

#' The variance and interval of a cross-validation estimate, by HAVEN
#'
#' Give `haven()` a fitted model, or a list of them, and the data it was fit
#' to. The CV procedure is the one you ran: `R` runs of `K`-fold CV with
#' independent partitions, reported as their mean. The variance HAVEN returns is
#' the variance of that estimate as reported, for that procedure. HAVEN runs
#' `aux_runs` runs of `K`-fold CV (2 by default) on each half of every
#' half-sample split and on each synthetic dataset of the working model and its
#' halves, with the model's own random numbers held fixed, and corrects the
#' squares of their means so that they are those of the mean of `R` runs. Its
#' cost is proportional to `aux_runs`, not to `R`. Models in a list share the
#' runs' partitions, splits and synthetic data, and one working model.
#'
#' Fitted objects of class `lm`, `glm`, `rpart`, `ranger` and `cv.glmnet` are
#' refit from their calls ([as_cv_model()]); any other model can be given as a
#' [cv_model()]. Runs are spread over workers by future.apply: set
#' `future::plan(future::multisession)` before calling.
#'
#' @param fit A fitted model, a [cv_model()], or a named list of either.
#' @param data The data frame the models were fit to, with the outcome.
#' @param K Number of folds. Ignored if `design` is given.
#' @param R Number of runs of K-fold CV with independent partitions that make
#'   up the CV procedure; the reported estimate is their mean.
#' @param aux_runs Runs of K-fold CV on each half-sample and synthetic dataset:
#'   2 by default when `R` is 2 or more; `aux_runs = R` runs the whole
#'   procedure on each. See [haven_runs()].
#' @param metric Metric names or [cv_metric()] objects. All built-in metrics of
#'   the outcome's type by default.
#' @param stratified Stratify the folds by class (binary outcome).
#' @param design A [cv_design()] in place of `K` and `stratified`, e.g.
#'   [cv_design_loo()].
#' @param outcome The outcome's column in `data`, needed only when no model
#'   names it (a [cv_model()]).
#' @param alpha One minus the level of the interval.
#' @param B,RQ Half-sample splits and synthetic datasets.
#' @param wm The working model.
#' @param seed,model_seed Seeds; see [haven_runs()].
#' @param layers,S,depth,check Depth beyond 2; see [haven_runs()] and [haven_score()].
#' @param keep_runs Keep the raw runs in the result.
#' @param keep_first Number of half-sample splits whose runs keep every
#'   observation's held-out contributions; see [haven_runs()].
#' @param layer_runs Runs on each block of the layers below the half; see
#'   [haven_runs()].
#' @param parallel `FALSE` (the default) runs in this R session, or under the
#'   future plan you have set yourself. `TRUE` runs on every available core
#'   for this call; a number runs on that many cores. The results do not
#'   depend on the number of cores.
#' @param partitions,fold_seed Partitions or fold seeds drawn by earlier code;
#'   see [haven_runs()].
#' @param working_model The working model of an earlier call on the same data
#'   and seed (`$runs$working_model`), to skip fitting it again.
#' @param outcome_type For a numeric outcome with more than two values, the
#'   working model's outcome type: `"real"`, `"positive"` (every outcome
#'   greater than 0; the working model is fitted to the log of the outcome)
#'   or `"count"` (nonnegative whole numbers; ridge Poisson with a negative
#'   binomial dispersion). By default it is taken from the model's family
#'   (Gamma and inverse Gaussian: positive; Poisson, quasi-Poisson and
#'   negative binomial: count) and is `"real"` otherwise. It is never inferred
#'   from the values of the outcome. A binary outcome is detected as always.
#' @param critical The critical value of the interval: `"derived"` (the
#'   default) or `"t"`, the t quantile at the working degrees of freedom; see
#'   [haven_score()].
#' @param ... Arguments passed to the adapters, e.g. `s` for `cv.glmnet`.
#' @param null_fit `"withhold"` (the default) issues no interval for R squared
#'   when the reported cross-validation had a null fit, a fold whose held-out
#'   predictions are all equal; `"flag"` only marks such lines. See
#'   [haven_score()].
#' @return An object of class `haven`. Its `lines` hold one row per model and
#'   metric: the estimate, `variance`, the interval, the critical value applied
#'   to the standard error (`crit`, and `interval`: the derived critical value,
#'   or the t quantile at `df` with `critical = "t"`) and the pieces
#'   of the estimator. `wm_z` is the working-model check: the distance of the estimate
#'   from the mean of the synthetic datasets' full-run estimates, in their own
#'   standard deviations. If the working model describes the data, `|wm_z|`
#'   exceeds 3 about 0.3% of the time or less; when it does, `haven()` warns
#'   that the working model does not reproduce the data and the line's variance
#'   may be off.
#' @examples
#' \dontrun{
#' fit <- ranger::ranger(y ~ ., data = df, probability = TRUE)
#' haven(fit, data = df, K = 10, R = 10, metric = "auc")
#' }
#' @export
haven <- function(fit, data, K = 10L, R = 1L, metric = NULL, stratified = FALSE, design = NULL, outcome = NULL, alpha = 0.05,
                  B = 50L, RQ = 100L, wm = wm_haven(), seed = NULL, model_seed = NULL,
                  layers = NULL, S = NULL, depth = 2L, check = FALSE, keep_runs = FALSE, partitions = NULL, fold_seed = NULL, parallel = FALSE,
                  outcome_type = NULL, aux_runs = NULL, keep_first = 50L, working_model = NULL, layer_runs = NULL, critical = c("derived", "t"), null_fit = c("withhold", "flag"), ...) {
  env <- parent.frame()
  critical <- match.arg(critical); null_fit <- match.arg(null_fit)
  .with_parallel(parallel)
  if (!is.data.frame(data)) stop("`data` must be the data frame the model was fit to.", call. = FALSE)
  fits <- if (identical(class(fit), "list")) fit else list(fit)          # a plain list holds several models
  nm <- names(fits); if (is.null(nm)) nm <- rep("", length(fits))
  models <- lapply(seq_along(fits), function(i) as_cv_model(fits[[i]], data, name = if (nzchar(nm[i])) nm[i] else NULL, env = env, ...))
  mn <- vapply(models, `[[`, "", "name")
  if (anyDuplicated(mn)) { mn <- make.unique(mn); for (i in seq_along(models)) models[[i]]$name <- mn[i] }
  outs <- unique(unlist(lapply(models, `[[`, "outcome")))
  if (length(outs) > 1L) stop("The models have different outcomes: ", paste(outs, collapse = ", "), ".", call. = FALSE)
  if (!length(outs)) { if (is.null(outcome)) stop("Name the outcome column with `outcome =`.", call. = FALSE); outs <- outcome }
  vars <- unique(unlist(lapply(models, function(m) if (is.null(m$vars)) setdiff(names(data), outs) else m$vars)))
  for (i in seq_along(models)) if (is.null(models[[i]]$vars)) { v <- setdiff(names(data), outs); pr <- models[[i]]$prepare; models[[i]]$prepare <- function(X) pr(X[, v, drop = FALSE]) }
  X <- data[, vars, drop = FALSE]; y <- data[[outs]]
  oc <- .make_outcome(y)
  if (is.null(metric)) metric <- if (oc$type == "binary") c("auc", "brier", "logloss") else c("mse", "mae", "r2")
  if (is.null(design)) design <- cv_design(K, stratified = stratified)
  if (design$type == "loo") R <- 1L

  runs <- haven_runs(models, X, y, design = design, metric = metric, R = R, aux_runs = aux_runs, B = B, RQ = RQ, layers = layers, S = S, wm = wm,
                     seed = seed, model_seed = model_seed, partitions = partitions, fold_seed = fold_seed, outcome_type = outcome_type,
                     keep_first = keep_first, working_model = working_model, layer_runs = layer_runs)
  sc <- haven_score(runs, alpha = alpha, depth = depth, check = check, critical = critical, null_fit = null_fit)
  msg <- .wm_check_message(sc$details); if (!is.null(msg)) warning(msg, call. = FALSE)
  repro <- .reproduction_check(models, X, y, oc, runs$model_seed)
  out <- list(lines = sc$lines, details = sc$details, design = design, R = R, aux_runs = runs$aux_runs, B = B, RQ = RQ, alpha = alpha, n = nrow(data),
              outcome = outs, seed = runs$seed, model_seed = runs$model_seed, reproduction = repro, seconds = runs$seconds,
              working_model = runs$working_model[c("calibration", "seconds")], version = runs$version,
              runs = if (keep_runs) runs else NULL)
  class(out) <- "haven"
  out
}

## Refit each model on the full data with the procedure HAVEN uses and compare
## its predictions with those of the fitted object. For models without random
## numbers, or with a seed in their call, they should agree.
.reproduction_check <- function(models, X, y, oc, model_seed) {
  vapply(models, function(m) {
    if (is.null(m$object)) return(NA_real_)
    xs <- m$prepare(X); fp <- .fit_predict(m, xs, oc$y01, seq_len(nrow(X)), seq_len(nrow(X)), model_seed)
    if (is.null(fp$p)) return(NA_real_)
    p0 <- tryCatch(if (!is.null(m$predict_original)) m$predict_original(m$object, X) else m$predict(m$object, xs), error = function(e) NULL)
    if (is.null(p0)) return(NA_real_)
    d <- max(abs(fp$p - p0))
    if (isTRUE(m$deterministic) && d > 1e-8)
      warning(sprintf("Refitting '%s' on the full data does not reproduce the fitted object's predictions (largest difference %.3g). HAVEN evaluates the procedure as refit.", m$name, d), call. = FALSE)
    d
  }, 0)
}

#' @export
print.haven <- function(x, ...) {
  des <- x$design
  cat("HAVEN:", if (des$type == "loo") "leave-one-out" else sprintf("%d-fold CV%s, %d run%s", des$K, if (des$stratified) " (stratified)" else "", x$R, if (x$R > 1) "s" else ""),
      sprintf("on n = %d; %d splits, %d synthetic datasets%s\n\n", x$n, x$B, x$RQ,
              if (isTRUE(x$R > 1)) sprintf(", %d run%s on each half and synthetic dataset", x$aux_runs, if (x$aux_runs > 1) "s" else "") else ""))
  L <- x$lines
  tab <- data.frame(model = L$model, metric = L$metric, estimate = signif(L$estimate, 5), se = signif(sqrt(L$variance), 4),
                    lower = signif(L$lower, 5), upper = signif(L$upper, 5), critical = round(L$crit, 3), null_fit = L$null_fit, null_runs = L$null_runs, stringsAsFactors = FALSE)
  names(tab)[5:6] <- paste0(c("lower ", "upper "), 100 * (1 - x$alpha), "%")
  print(tab, row.names = FALSE)
  if (any(L$interval %in% "withheld"))
    cat("\nNo interval where the reported cross-validation had a null fit (a fold with constant held-out predictions); see `null_fit` in ?haven_score.\n")
  bad <- L[!L$exists, , drop = FALSE]
  if (nrow(bad)) { cat("\nNo interval:\n"); for (i in seq_len(nrow(bad))) cat(sprintf("  %s, %s: %s\n", bad$model[i], bad$metric[i], bad$reason[i])) }
  msg <- .wm_check_message(x$details); if (!is.null(msg)) cat("\n", msg, "\n", sep = "")
  invisible(x)
}

#' @export
summary.haven <- function(object, ...) { object$lines }
