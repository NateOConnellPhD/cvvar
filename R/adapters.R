## Adapters: a fitted model object -> a cv_model that refits the same procedure ---
##
## An adapter reads the fitted object's call and refits it on every training
## set HAVEN needs, with every argument the user set, the data replaced by the
## training rows, and the model's random numbers held fixed. The outcome is
## given back to the model in its own form (factor levels, logical, 0/1).

#' Make a cv_model from a fitted model object
#'
#' Methods exist for `lm`, `glm`, `rpart`, `ranger` and `cv.glmnet` objects.
#' Any other model can be given to [haven()] as a [cv_model()].
#'
#' @param object A fitted model.
#' @param data The data the model was fit to: a data frame with the outcome
#'   and the predictors.
#' @param name A name for the model.
#' @param env Environment in which the fitted object's call is evaluated again
#'   (where its arguments other than the data are found). For a formula model,
#'   the formula's environment is used.
#' @param ... Arguments of the method: `s` for `cv.glmnet`, the penalty the
#'   model predicts at. The default is glmnet's own, `"lambda.1se"`, which is
#'   what `predict()` on the fitted object uses; a model you use at
#'   `"lambda.min"` is passed as `as_cv_model(fit, data, s = "lambda.min")`.
#' @return A [cv_model()] with the outcome's column name in `outcome` and the
#'   predictor columns it uses in `vars`.
#' @details A `cv.glmnet` refit fits its paths (the training rows' and each inner
#'   fold's) one penalty at a time with glmnet's own code and stops them once 20
#'   penalties have passed the lowest CV value without a lower one. Every
#'   penalty it fits is glmnet's to the last bit, so the refit is glmnet's
#'   unless the CV curve has a lower minimum further down the path: about 1
#'   refit in 1,400 across the grid of O'Connell and Speiser (2026). Set
#'   `options(cvvar.lasso_stop = W)` to stop W penalties past the minimum, or
#'   `options(cvvar.lasso_stop = -1)` to run the paths to their ends, as glmnet
#'   does; the option is read when the model is made.
#' @export
as_cv_model <- function(object, data, name = NULL, env = parent.frame(), ...) UseMethod("as_cv_model")

#' @export
as_cv_model.cv_model <- function(object, data, name = NULL, env = parent.frame(), ...) { if (!is.null(name)) object$name <- name; object }

#' @export
as_cv_model.default <- function(object, data, name = NULL, env = parent.frame(), ...) {
  stop("cvvar has no adapter for objects of class '", class(object)[1], "'. Give the model to haven() as a cv_model(fit, predict).", call. = FALSE)
}

## ---- shared pieces -------------------------------------------------------------

## The fitted object's call with every argument evaluated once, now, in the
## environment where it was made, except the arguments that carry the data
## (`drop`), which are replaced on every training set. The frozen call no longer
## depends on the user's environment, so it can be evaluated in another R
## process, and it does not carry the data with it. A formula keeps its terms;
## its environment becomes the global environment, and the function called is
## stored itself rather than by name.
.freeze_call <- function(cl, env, drop) {
  cl[[1]] <- eval(cl[[1]], env)                                    # the function itself, so it need not be attached where the call runs
  for (nm in setdiff(names(cl)[-1], c(drop, ""))) {
    v <- eval(cl[[nm]], env)
    ## a bare name of a function that resolves to the same function where the call runs stays a name: some
    ## functions read such arguments unevaluated (glm.nb's link = log)
    if (is.name(cl[[nm]]) && is.function(v)) { g <- get0(as.character(cl[[nm]]), envir = globalenv(), mode = "function"); if (identical(g, v)) next }
    if (inherits(v, "formula")) environment(v) <- globalenv()
    cl[[nm]] <- v
  }
  for (nm in intersect(drop, names(cl))) cl[[nm]] <- NULL
  cl
}

## the frozen call, evaluated with the data arguments given in `...`
.eval_call <- function(cl, ...) {
  args <- list(...)
  e <- new.env(parent = globalenv())
  for (nm in names(args)) { sym <- paste0(".cvvar_", nm); assign(sym, args[[nm]], envir = e); cl[[nm]] <- as.name(sym) }
  eval(cl, e)
}

.formula_parts <- function(fo, data) {
  lhs <- fo[[2]]
  if (!is.name(lhs)) stop("The outcome of the formula must be a column name; '", deparse(lhs), "' is an expression.", call. = FALSE)
  outcome <- as.character(lhs)
  rhs <- all.vars(fo[[3]])
  vars <- if ("." %in% rhs) setdiff(names(data), outcome) else rhs
  miss <- setdiff(c(outcome, vars), names(data))
  if (length(miss)) stop("Column(s) ", paste(miss, collapse = ", "), " of the model are not in `data`.", call. = FALSE)
  list(outcome = outcome, vars = vars)
}

.no_row_args <- function(cl, what) {
  bad <- intersect(names(cl), c("weights", "subset", "offset", "case.weights", "foldid"))
  if (length(bad)) stop(what, " was fit with ", paste(bad, collapse = ", "), ", which refer to the rows of the original data and have no meaning on a training set. ",
                        "Give the model to haven() as a cv_model() that sets them for each training set.", call. = FALSE)
}

## training data frame: predictors and the outcome in its original form
.train_frame <- function(x, y, outcome, oc) { d <- x; d[[outcome]] <- .decode_outcome(oc, y); d }

## ---- lm and glm --------------------------------------------------------------------

#' @export
as_cv_model.lm <- function(object, data, name = NULL, env = parent.frame(), ...) {
  cl <- object$call; if (is.null(cl$data)) stop("The model was fit without `data =`; give haven() the data frame it was fit to.", call. = FALSE)
  .no_row_args(cl, "The model")
  fo <- stats::formula(object); if (!is.null(environment(fo))) env <- environment(fo)
  fp <- .formula_parts(fo, data); oc <- .make_outcome(data[[fp$outcome]])
  is_glm <- inherits(object, "glm")
  if (is_glm && oc$type == "continuous" && object$family$family == "binomial") stop("A binomial glm needs an outcome with two values.", call. = FALSE)
  if (inherits(object, "negbin")) cl$init.theta <- NULL     # MASS writes the full-data theta into the call; the refit starts as the user's call did
  cl$formula <- fo; cl <- .freeze_call(cl, env, drop = "data")
  p <- length(stats::coef(object))
  fam <- .lm_cpp_family(object, is_glm)
  m <- if (!is.na(fam) && .lm_cpp_ok(object, cl)) .lm_cpp_model(object, fp, oc, is_glm, p, fam)
       else .lm_model(cl, fp, oc, is_glm, p)
  m$name <- if (is.null(name)) if (is_glm) "glm" else "lm" else name
  m$object <- object
  m$outcome_type <- .family_outcome_type(if (is_glm) object$family$family else "gaussian")
  m$has_offset <- !is.null(attr(stats::terms(object), "offset"))
  m
}
## outcome type implied by a fitted family (theory chat, December 8)
.family_outcome_type <- function(f) {
  if (f %in% c("Gamma", "inverse.gaussian")) "positive" else if (f %in% c("poisson", "quasipoisson") || grepl("^Negative Binomial", f)) "count" else NULL
}

## The formula's terms are the numeric predictors entered as they are (y ~ . or y ~ x1 + x2 + ...).
.plain_terms <- function(fo, data, fp) {
  tt <- stats::terms(fo, data = data); labs <- attr(tt, "term.labels")
  is.null(attr(tt, "offset")) && length(labs) == length(fp$vars) && all(labs == fp$vars) &&
    all(vapply(data[fp$vars], function(v) is.numeric(v) && !is.factor(v), TRUE))
}

## ---- lm and glm in C++ ----------------------------------------------------------------
## The fit's structure (terms, contrasts, factor levels, family, link, control) is taken from the fitted object and
## the refits are done in C++ (src/glm.cpp), the computation of lm.fit() and glm.fit(). The model matrix is built
## once from the formula on each dataset, so the C++ path is used when the matrix is a row-by-row function of the
## data: no term whose basis is estimated from the data (poly(), ns(), bs(), scale() ...: their parameters appear
## in the terms' predvars), no offset, no starting values. R's refit fails on a training set where a factor has fewer
## than two levels or a held-out row has a level the training set lacks; the C++ path fails there too.

## family code of src/glm.cpp, NA if not supported
.lm_cpp_family <- function(object, is_glm) {
  if (!is_glm) return(0L)
  f <- object$family$family; l <- object$family$link
  if (inherits(object, "negbin")) { L <- match(l, c("identity", "log", "sqrt")); return(if (is.na(L)) NA_integer_ else 16L * 5L + c(0L, 4L, 6L)[L]) }
  F <- match(sub("^quasi(binomial|poisson)$", "\\1", f), c("gaussian", "binomial", "poisson", "Gamma", "inverse.gaussian")) - 1L
  L <- match(l, c("identity", "logit", "probit", "cloglog", "log", "inverse", "sqrt", "1/mu^2", "cauchit")) - 1L
  if (is.na(F) || is.na(L)) return(NA_integer_)
  16L * F + L + if (f %in% c("quasibinomial", "quasipoisson")) 256L else 0L
}
.lm_cpp_ok <- function(object, cl) {
  tt <- stats::terms(object)
  extra <- setdiff(names(cl)[-1], c("formula", "family", "control", "model", "x", "y", "qr", "method", "contrasts", "singular.ok", "na.action", if (inherits(object, "negbin")) "link"))
  identical(attr(tt, "predvars"), attr(tt, "variables")) && is.null(attr(tt, "offset")) && !length(extra) &&
    (is.null(cl$method) || identical(cl$method, "glm.fit") || identical(cl$method, "qr")) && !isFALSE(cl$singular.ok)
}
.lm_cpp_model <- function(object, fp, oc, is_glm, p, fam) {
  tx <- stats::delete.response(stats::terms(object)); xlev <- object$xlevels; contr <- object$contrasts
  cn <- names(stats::coef(object)); ctl <- if (is_glm) object$control else list(epsilon = 1e-8, maxit = 25L)
  fvars <- intersect(fp$vars, names(xlev)); nm <- ncol(stats::model.matrix(object))
  split <- function(x) list(X = x[, seq_len(nm), drop = FALSE], codes = if (length(fvars)) { cd <- x[, -seq_len(nm), drop = FALSE]; storage.mode(cd) <- "integer"; cd } else matrix(0L, nrow(x), 0L))
  m <- cv_model(
    fit = function(x, y, seed) {
      s <- split(x)
      present <- lapply(seq_along(fvars), function(f) sort(unique(s$codes[, f])))
      if (any(lengths(present) < 2L)) stop("a factor has fewer than two levels in the training set")
      f <- .glm_fit_cpp(s$X, as.numeric(y), fam, !is_glm, ctl$epsilon, as.integer(ctl$maxit))
      if (!isTRUE(f$ok)) stop("the fit failed")
      for (w in seq_len(f$n_warn)) warning("glm.fit warning")
      structure(list(b = f$coef, present = present), cvvar_flags = c(rank_deficient = f$rank < length(f$coef), not_converged = !f$converged))
    },
    predict = function(object, newx) {
      s <- split(newx)
      for (f in seq_along(fvars)) if (!all(s$codes[, f] %in% object$present[[f]])) stop("a held-out row has a factor level the training set lacks")
      as.numeric(.glm_predict_cpp(s$X, object$b, fam))
    },
    n_coef = function(x) p,
    prepare = function(X) {
      mf <- stats::model.frame(tx, X, xlev = xlev, na.action = stats::na.pass)
      M <- stats::model.matrix(tx, mf, contrasts.arg = contr)
      if (!identical(colnames(M), cn)) stop("the model matrix does not match the fitted model's coefficients")
      if (length(fvars)) M <- cbind(M, vapply(fvars, function(v) as.integer(factor(X[[v]], levels = xlev[[v]])), integer(nrow(X))))
      storage.mode(M) <- "double"; M
    })
  ## a model matrix that is the predictors as they are with an intercept: built from the encoded synthetic matrix directly
  if (identical(cn, c("(Intercept)", fp$vars)) && !length(fvars))
    m$prepare_num <- function(M, codec) { V <- .decode_numeric(codec, M, fp$vars); if (is.null(V)) NULL else { V <- cbind(1, V); colnames(V) <- cn; V } }
  m$run <- function(x, y, folds, K, seed = NULL) {
    s <- split(x)
    .glm_cv_cpp(s$X, as.numeric(y), as.integer(folds), as.integer(K), fam, !is_glm, ctl$epsilon, as.integer(ctl$maxit), s$codes)
  }
  m$outcome <- fp$outcome; m$vars <- fp$vars; m$deterministic <- TRUE; m$fast <- TRUE
  m$cpp <- list(kind = 1L, fam = fam, is_lm = !is_glm, epsilon = ctl$epsilon, maxit = as.integer(ctl$maxit), nm = nm)   # for the block engine
  m$predict_original <- function(object, X) as.numeric(suppressWarnings(stats::predict(object, newdata = X, type = "response")))
  m
}
.lm_model <- function(cl, fp, oc, is_glm, p) {
  m <- cv_model(
    fit = function(x, y, seed) {
      f <- .eval_call(cl, data = .train_frame(x, y, fp$outcome, oc))
      attr(f, "cvvar_flags") <- c(rank_deficient = anyNA(stats::coef(f)), not_converged = is_glm && !isTRUE(f$converged))
      f
    },
    predict = function(object, newx) as.numeric(suppressWarnings(stats::predict(object, newdata = newx, type = "response"))),
    n_coef = function(x) p,
    prepare = function(X) X[, fp$vars, drop = FALSE])
  m$outcome <- fp$outcome; m$vars <- fp$vars; m$deterministic <- TRUE
  m
}

## ---- rpart -------------------------------------------------------------------------

#' @export
as_cv_model.rpart <- function(object, data, name = NULL, env = parent.frame(), ...) {
  .need("rpart")
  cl <- object$call; if (is.null(cl$data)) stop("The tree was fit without `data =`.", call. = FALSE)
  .no_row_args(cl, "The tree")
  fo <- stats::formula(object); if (!is.null(environment(fo))) env <- environment(fo)
  fp <- .formula_parts(fo, data); oc <- .make_outcome(data[[fp$outcome]])
  cl$formula <- fo; cl <- .freeze_call(cl, env, drop = "data")
  ## the internal cross-validation never changes the tree or its predictions (tested), only the cp table's
  ## cross-validated error, so the refits skip it
  if (is.list(cl$control)) cl$control$xval <- 0L else cl$xval <- 0L
  P <- .rpart_cpp_params(object, cl, fo, data, fp, oc)
  m <- if (is.null(P)) .rpart_model(cl, fp, oc, identical(object$method, "class")) else .rpart_cpp_model(fp, P)
  m$name <- if (is.null(name)) "rpart" else name
  m$deterministic <- TRUE; m$object <- object
  m
}
## rpart in C++ (src/rpart_cpp.cpp: rpart's own C code with rpart()'s R code done step for step) for numeric
## predictors entered as they are, the "class" (binary outcome) and "anova" methods, the controls of the fitted
## object, and default parms (or only the splitting rule). Otherwise rpart refits in R. Same trees and predictions.
.rpart_cpp_params <- function(object, cl, fo, data, fp, oc) {
  if (isFALSE(getOption("cvvar.cpp_rpart")) || !identical(cl[[1]], rpart::rpart)) return(NULL)
  meth <- object$method
  if (!((meth == "class" && oc$type == "binary" && length(oc$levels) == 2L) || (meth == "anova" && oc$type == "continuous"))) return(NULL)
  if (!.plain_terms(fo, data, fp)) return(NULL)
  ctl_names <- names(formals(rpart::rpart.control))
  extra <- setdiff(names(cl)[-1], c("formula", "method", "control", "parms", "model", "x", "y", ctl_names))
  if (length(extra) || any(!nzchar(names(cl)[-1]))) return(NULL)
  split <- 1L
  if (!is.null(cl$parms)) {
    pm <- cl$parms; if (!is.list(pm) || meth != "class" || !identical(names(pm), "split")) return(NULL)
    split <- pmatch(pm$split, c("gini", "information")); if (is.na(split)) return(NULL)
  }
  ct <- object$control
  need <- c("minsplit", "minbucket", "cp", "maxcompete", "maxsurrogate", "usesurrogate", "surrogatestyle", "maxdepth")
  if (!all(need %in% names(ct)) || !all(vapply(ct[need], function(v) is.numeric(v) && length(v) == 1L && is.finite(v), TRUE))) return(NULL)
  ## skip_search: rpart's searches for surrogate and competitor splits are left out where no row has a missing value
  ## (src/rpart_cpp.cpp); options(cvvar.rpart_skip_search = FALSE) keeps them
  ## own: where no row has a missing value the tree is grown by rpart's algorithm in cvvar (src/rpart_own.cpp), once a
  ## comparison with the installed rpart at first use has shown the same trees; options(cvvar.rpart_own = FALSE)
  ## keeps rpart's routine
  c(list(method = if (meth == "class") 3L else 1L, split = as.integer(split), skip_search = !isFALSE(getOption("cvvar.rpart_skip_search")),
         own = !isFALSE(getOption("cvvar.rpart_own"))),
    lapply(ct[need], as.numeric))
}
.rpart_cpp_model <- function(fp, P) {
  m <- cv_model(
    fit = function(x, y, seed) list(x = x, y = as.numeric(y)),
    predict = function(object, newx) { p <- .rpart_fit_predict_cpp(object$x, object$y, P, newx); if (!length(p)) stop("the fit failed"); p },
    prepare = function(X) { M <- as.matrix(X[, fp$vars, drop = FALSE]); storage.mode(M) <- "double"; M })
  m$run <- function(x, y, folds, K, seed = NULL) .rpart_run_cpp(x, as.numeric(y), as.integer(folds), as.integer(K), P)
  m$outcome <- fp$outcome; m$vars <- fp$vars; m$fast <- TRUE; m$rpart <- P
  m$cpp <- list(kind = 4L, params = P)                                  # for the block engine
  m$prepare_num <- function(M, codec) .decode_numeric(codec, M, fp$vars)
  m$predict_original <- NULL
  m
}
.rpart_model <- function(cl, fp, oc, cls) {
  m <- cv_model(
    fit = function(x, y, seed) .eval_call(cl, data = .train_frame(x, y, fp$outcome, oc)),
    predict = function(object, newx) {
      if (!cls) return(as.numeric(stats::predict(object, newdata = newx)))
      pr <- stats::predict(object, newdata = newx, type = "prob")
      as.numeric(pr[, as.character(oc$positive)])
    },
    prepare = function(X) X[, fp$vars, drop = FALSE])
  m$outcome <- fp$outcome; m$vars <- fp$vars
  m
}

## ---- ranger ------------------------------------------------------------------------

#' @export
as_cv_model.ranger <- function(object, data, name = NULL, env = parent.frame(), ...) {
  if (!requireNamespace("rangerfast", quietly = TRUE)) .need("ranger")
  cl <- object$call; .no_row_args(cl, "The forest")
  if (identical(object$treetype, "Classification")) stop("This is a classification forest, which predicts classes, not probabilities. ",
    "The Brier score, log-loss and AUC need probabilities: refit it with probability = TRUE.", call. = FALSE)
  arg1 <- if (length(cl) > 1L && (is.null(names(cl)) || names(cl)[2] == "")) tryCatch(eval(cl[[2]], env), error = function(e) NULL) else NULL
  if (!is.null(cl$formula) || inherits(arg1, "formula")) {
    if (is.null(cl$formula)) { cl$formula <- arg1; cl[[2]] <- NULL }
    if (is.null(cl$data)) stop("The forest was fit without `data =`.", call. = FALSE)
    fp <- .formula_parts(eval(cl$formula, env), data); xy <- FALSE; drop <- "data"
  } else {
    if (is.null(object$dependent.variable.name) || !(object$dependent.variable.name %in% names(data)))
      stop("A forest fit with x and y needs `data` to hold the outcome under the name ranger recorded ('", object$dependent.variable.name, "').", call. = FALSE)
    fp <- list(outcome = object$dependent.variable.name, vars = object$forest$independent.variable.names); xy <- TRUE; drop <- c("x", "y")
  }
  oc <- .make_outcome(data[[fp$outcome]])
  ## a formula that enters numeric predictors as they are is fit through the x/y interface on a numeric matrix,
  ## which grows the same forest from the same seed (tested) without parsing the formula on every fit
  fast <- !xy && .plain_terms(eval(cl$formula, env), data, fp)
  cl <- .freeze_call(cl, env, drop = c(drop, if (fast) c("formula", "data"), "seed", "num.threads", "oob.error"))
  if (fast) xy <- TRUE
  rf <- .rangerfast(cl[[1]]); if (!is.null(rf)) cl[[1]] <- rf$fit
  seed_user <- object$call$seed; if (!is.null(seed_user)) seed_user <- eval(seed_user, env)
  nt <- object$call$num.threads; nt <- if (is.null(nt)) 0L else as.integer(eval(nt, env))     # not given: every core (any count gives the same forest)
  m <- .ranger_model(cl, fp, oc, xy, seed_user, identical(object$treetype, "Probability estimation"), matrix_input = fast, threads = nt,
                     predict_fun = if (is.null(rf)) NULL else rf$predict, folds_fun = if (is.null(rf)) NULL else rf$folds)
  m$name <- if (is.null(name)) "ranger" else name
  m$deterministic <- !is.null(seed_user); m$object <- object; m$rangerfast <- !is.null(rf)
  m
}
## Forests fit by ranger are refit by rangerfast (github.com/NateOConnellPhD/ranger, branch rangerfast) when it is
## installed and grows the forests of the installed ranger (its DESCRIPTION's Config/rangerfast/reproduces): the same
## forests, bit for bit from the same seed, grown and predicted faster. options(cvvar.rangerfast = FALSE) refits with
## ranger itself. Loading rangerfast registers its methods for class ranger in place of ranger's, which give the same
## results; R's note about it is not shown.
.rangerfast <- function(f) {
  if (isFALSE(getOption("cvvar.rangerfast")) || !requireNamespace("ranger", quietly = TRUE) || !identical(f, ranger::ranger)) return(NULL)
  if (!suppressMessages(requireNamespace("rangerfast", quietly = TRUE))) return(NULL)
  rep <- utils::packageDescription("rangerfast")[["Config/rangerfast/reproduces"]]
  if (is.null(rep) || !identical(as.character(utils::packageVersion("ranger")), rep)) return(NULL)
  ## ranger_folds() (rangerfast 0.18.0.9006 and later): the held-out predictions of every fold of a run in one call
  list(fit = getExportedValue("rangerfast", "ranger"), predict = utils::getFromNamespace("predict.ranger", "rangerfast"),
       folds = get0("ranger_folds", envir = asNamespace("rangerfast"), mode = "function", inherits = FALSE))
}
## Threads: a forest grown from a seed is the same at any number of threads (tested), so the refits use the threads of
## the user's call when cvvar runs in this session and one thread inside cvvar's parallel workers.
.ranger_model <- function(cl, fp, oc, xy, seed_user, prob, matrix_input = FALSE, threads = 1L, predict_fun = NULL, folds_fun = NULL) {
  nt <- function() if (isTRUE(getOption("cvvar.worker"))) 1L else threads
  pr <- if (is.null(predict_fun)) stats::predict else predict_fun
  m <- cv_model(
    fit = function(x, y, seed) {
      s <- if (is.null(seed_user)) seed else seed_user
      if (xy) .eval_call(cl, x = x, y = .decode_outcome(oc, y), seed = s, num.threads = nt(), oob.error = FALSE)
      else .eval_call(cl, data = .train_frame(x, y, fp$outcome, oc), seed = s, num.threads = nt(), oob.error = FALSE)
    },
    predict = function(object, newx) {
      p <- pr(object, data = newx, num.threads = nt())$predictions
      if (prob) as.numeric(p[, as.character(oc$positive)]) else as.numeric(p)
    },
    prepare = if (matrix_input) function(X) { M <- as.matrix(X[, fp$vars, drop = FALSE]); storage.mode(M) <- "double"; M } else function(X) X[, fp$vars, drop = FALSE])
  m$outcome <- fp$outcome; m$vars <- fp$vars; m$seed_user <- seed_user; m$fast <- matrix_input
  if (matrix_input) m$prepare_num <- function(M, codec) .decode_numeric(codec, M, fp$vars)
  ## All the folds of a run in one call of rangerfast's ranger_folds(): the forests ranger() grows fold by fold from
  ## the same seed and the predictions predict() gives from them, to the last bit, without an R call per fold.
  ## `fr` is the fold of each row, 0 for rows that are trained on and never held out. NULL when ranger_folds() leaves
  ## the folds to the separate calls (it does whenever its arguments could differ between folds, and when ranger()
  ## would warn or fail); the run is then fit fold by fold as before. options(cvvar.ranger_folds = FALSE) turns it off.
  if (xy && is.function(folds_fun)) {
    clf <- cl; clf[[1]] <- folds_fun
    m$cv_predict <- function(x, y, fr, seed) {
      if (isFALSE(getOption("cvvar.ranger_folds")) || !is.matrix(x)) return(NULL)
      s <- if (is.null(seed_user)) seed else seed_user
      p <- .eval_call(clf, x = x, y = .decode_outcome(oc, y), folds = fr, seed = s, num.threads = nt(), oob.error = FALSE)
      if (is.null(p)) return(NULL)
      if (prob) as.numeric(p[, as.character(oc$positive)]) else as.numeric(p)
    }
    ## the state of R's generator after the separate calls of a fold: the task seed is set, then predict() draws its
    ## seed, one uniform number
    m$cv_rng_end <- function(seed) { .set_task_seed(seed); stats::runif(1); invisible(NULL) }
  }
  m
}

## ---- cv.glmnet ---------------------------------------------------------------------

#' @export
as_cv_model.cv.glmnet <- function(object, data, name = NULL, env = parent.frame(), s = "lambda.1se", outcome = NULL, ...) {
  .need("glmnet")
  cl <- object$call; .no_row_args(cl, "The lasso")
  vars <- rownames(object$glmnet.fit$beta); if (is.list(object$glmnet.fit$beta)) vars <- rownames(object$glmnet.fit$beta[[1]])
  if (is.null(outcome)) {
    cand <- setdiff(names(data), vars)
    outcome <- if (length(cand) == 1L) cand else stop("Name the outcome column of `data` with `outcome =`.", call. = FALSE)
  }
  miss <- setdiff(vars, names(data)); if (length(miss)) stop("The columns of the lasso's x (", paste(utils::head(miss, 5), collapse = ", "), ") are not columns of `data`. ",
                                                          "Give haven() a data frame whose columns are those of x, or use a cv_model().", call. = FALSE)
  oc <- .make_outcome(data[[outcome]])
  cl <- .freeze_call(cl, env, drop = c("x", "y"))
  P <- .gnet_params(cl, oc, s)
  m <- if (is.null(P)) .glmnet_model(cl, vars, oc, s) else .gnet_model(vars, P)
  m$name <- if (is.null(name)) "lasso" else name
  m$outcome <- outcome; m$deterministic <- FALSE; m$s <- s
  if (inherits(object$glmnet.fit, "fishnet")) m$outcome_type <- "count"
  ob <- object; ob$call <- cl; m$object <- ob
  m
}
## cv.glmnet in C++ (src/glmnet_cv.cpp: glmnet's own solver with cv.glmnet's R code done step for step): used when the
## call's arguments are among those ported, for dense x and the gaussian, binomial or poisson family, with glmnet's
## internal parameters at their factory values. Otherwise the call is refit by glmnet in R. Same fits and predictions.
.gnet_params <- function(cl, oc, s) {
  if (isFALSE(getOption("cvvar.cpp_glmnet")) || !identical(cl[[1]], glmnet::cv.glmnet)) return(NULL)   # option FALSE: R's refit, for checking
  a <- as.list(cl)[-1]
  ok_names <- c("family", "alpha", "nlambda", "lambda.min.ratio", "lambda", "standardize", "intercept", "thresh", "dfmax", "pmax", "exclude",
                "penalty.factor", "maxit", "type.gaussian", "type.logistic", "type.measure", "nfolds", "grouped", "keep", "parallel", "alignment",
                "trace.it", "relax", "lower.limits", "upper.limits", "standardize.response", "type.multinomial", "gamma")
  if (length(a) && (is.null(names(a)) || any(!nzchar(names(a))) || any(!names(a) %in% ok_names))) return(NULL)
  ctl <- glmnet::glmnet.control()
  fac <- list(fdev = 1e-05, eps = 1e-06, big = 9.9e+35, mnlam = 5, devmax = 0.999, pmin = 1e-09, exmx = 250, itrace = 0, prec = 1e-10, mxit = 100, epsnr = 1e-06, mxitnr = 25)
  if (!all(vapply(names(fac), function(k) isTRUE(all.equal(as.numeric(ctl[[k]]), fac[[k]])), TRUE))) return(NULL)
  pick <- function(v, ch) { if (!is.character(v) || length(v) < 1L) return(NA_character_); i <- pmatch(v[1], ch); if (is.na(i)) NA_character_ else ch[i] }
  fam <- if (is.null(a$family)) "gaussian" else pick(a$family, c("gaussian", "binomial", "poisson", "multinomial", "cox", "mgaussian"))
  if (!fam %in% c("gaussian", "binomial", "poisson")) return(NULL)
  if ((fam == "binomial") != (oc$type == "binary") || (fam == "binomial" && length(oc$levels) != 2L)) return(NULL)
  num1 <- function(v, d) if (is.null(v)) d else if (is.numeric(v) && length(v) == 1L && is.finite(v)) as.numeric(v) else NA_real_
  lgl1 <- function(v, d) if (is.null(v)) d else if (is.logical(v) && length(v) == 1L && !is.na(v)) v else NA
  if (!isFALSE(lgl1(a$parallel, FALSE)) || !isFALSE(lgl1(a$relax, FALSE)) || !identical(num1(a$trace.it, 0), 0)) return(NULL)
  if (!is.null(a$alignment) && !identical(pick(a$alignment, c("lambda", "fraction")), "lambda")) return(NULL)
  if (!is.null(a$lower.limits) && !(is.numeric(a$lower.limits) && all(a$lower.limits == -Inf))) return(NULL)
  if (!is.null(a$upper.limits) && !(is.numeric(a$upper.limits) && all(a$upper.limits == Inf))) return(NULL)
  tm <- if (is.null(a$type.measure)) "default" else pick(a$type.measure, c("default", "mse", "deviance", "class", "auc", "mae", "C"))
  if (is.na(tm) || tm == "auc") return(NULL)                     # the AUC measure (survival::concordance) is refit in R
  tg <- if (is.null(a$type.gaussian)) 0L else match(pick(a$type.gaussian, c("covariance", "naive")), c("covariance", "naive"))
  tl <- if (is.null(a$type.logistic)) 0L else match(pick(a$type.logistic, c("Newton", "modified.Newton")), c("Newton", "modified.Newton")) - 1L
  ex <- a$exclude; if (!is.null(ex) && !(is.numeric(ex) && all(is.finite(ex)))) return(NULL)
  pf <- a$penalty.factor; if (!is.null(pf) && !is.numeric(pf)) return(NULL)
  lam <- a$lambda; if (!is.null(lam) && !is.numeric(lam)) return(NULL)
  sk <- if (identical(s, "lambda.1se")) 0L else if (identical(s, "lambda.min")) 1L else if (is.numeric(s) && length(s) == 1L && is.finite(s)) 2L else NA_integer_
  P <- list(family = match(fam, c("gaussian", "binomial", "poisson")) - 1L, alpha = num1(a$alpha, 1), nlambda = num1(a$nlambda, 100),
            lmr = num1(a$lambda.min.ratio, -1), lambda = if (is.null(lam)) numeric(0) else as.numeric(lam),
            standardize = lgl1(a$standardize, TRUE), intercept = lgl1(a$intercept, TRUE), thresh = num1(a$thresh, 1e-7),
            dfmax = num1(a$dfmax, -1), pmax = num1(a$pmax, -1), pf = if (is.null(pf)) numeric(0) else as.numeric(pf),
            exclude = if (is.null(ex)) integer(0) else as.integer(ex), maxit = num1(a$maxit, 100000), type_gaussian = tg, kopt = tl,
            type_measure = match(tm, c("default", "mse", "deviance", "class", "auc", "mae", "C")) - 1L, nfolds = num1(a$nfolds, 10),
            grouped = lgl1(a$grouped, TRUE), s_kind = sk, s_value = if (identical(sk, 2L)) as.numeric(s) else 0,
            stop_after = .lasso_stop())
  if (anyNA(unlist(P[c("alpha", "nlambda", "lmr", "thresh", "dfmax", "pmax", "maxit", "type_gaussian", "kopt", "nfolds", "s_kind")])) ||
      is.na(P$standardize) || is.na(P$intercept) || is.na(P$grouped)) return(NULL)
  for (k in c("nlambda", "dfmax", "pmax", "maxit", "nfolds")) P[[k]] <- as.integer(P[[k]])
  P
}
## How far past the CV minimum the refits' lasso paths run: options(cvvar.lasso_stop = W) stops the paths of a
## refit once W penalties have passed the lowest CV value without a lower one (default 20); < 0 runs them to their
## ends, as glmnet does.
.lasso_stop <- function() {
  v <- getOption("cvvar.lasso_stop", 20L)
  if (!is.numeric(v) || length(v) != 1L || is.na(v)) stop("options(cvvar.lasso_stop =) takes one whole number.", call. = FALSE)
  as.integer(v)
}
.gnet_model <- function(vars, P) {
  fam <- P$family
  m <- cv_model(
    fit = function(x, y, seed) {
      r <- .gnet_cv_cpp(x, as.numeric(y), P, as.integer(seed), integer(0))
      for (w in seq_len(r$n_warn)) warning("glmnet warning")
      if (!isTRUE(r$ok)) stop("the fit failed")
      r
    },
    predict = function(object, newx) .gnet_predict_cpp(object, object$s, fam, newx),
    prepare = function(X) { M <- as.matrix(X[, vars, drop = FALSE]); storage.mode(M) <- "double"; M })
  m$run <- function(x, y, folds, K, seed = NULL) .gnet_run_cpp(x, as.numeric(y), as.integer(folds), as.integer(K), P, as.integer(seed))
  m$vars <- vars; m$fast <- TRUE; m$gnet <- P
  m$cpp <- list(kind = 3L, params = P)                                  # for the block engine (the model seed is added there)
  m$prepare_num <- function(M, codec) .decode_numeric(codec, M, vars)
  m
}
.glmnet_model <- function(cl, vars, oc, s) {
  m <- cv_model(
    fit = function(x, y, seed) .eval_call(cl, x = x, y = .decode_outcome(oc, y)),
    predict = function(object, newx) as.numeric(stats::predict(object, newx = newx, s = s, type = "response")),
    prepare = function(X) { M <- as.matrix(X[, vars, drop = FALSE]); storage.mode(M) <- "double"; M })
  m$vars <- vars
  m$prepare_num <- function(M, codec) .decode_numeric(codec, M, vars)
  m
}
