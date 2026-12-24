## The runs of HAVEN: every model fit, nothing scored ------------------------------
##
## haven_runs() fits every model HAVEN needs and returns the raw output of
## every run. haven_score() computes every statistic from that output and fits
## nothing. Runs are tasks: each starts from its own seed (R/seeds.R), so the
## output does not depend on the number of workers or on the order in which
## tasks finish. Parallelism is future.apply over tasks, with the plan set by
## the caller (future::plan()).

#' Run every model fit HAVEN needs
#'
#' @param models A [cv_model()] or a list of them, all evaluated on the same
#'   runs and sharing one working model.
#' @param x Predictors: a data frame or a numeric matrix.
#' @param y Outcome: two values (binary) or numeric (continuous).
#' @param design The CV procedure, [cv_design()].
#' @param metric Metric names or [cv_metric()] objects.
#' @param R Number of runs of K-fold CV, with independent partitions, that make
#'   up the CV procedure; the reported estimate is their mean, and the variance
#'   HAVEN returns is the variance of that mean. 1 under leave-one-out.
#' @param aux_runs Number of runs of K-fold CV, with independent partitions,
#'   made on each half of a split, each lower-layer block and each synthetic
#'   dataset and its halves. 2 by default when `R` is 2 or more: the squares of
#'   their means are corrected by `1 / aux_runs - 1 / R` times their sample
#'   variance, which gives the second moment of the mean of `R` runs without
#'   running all `R`. `aux_runs = R` runs the whole procedure on every block
#'   (nothing is corrected) at `R / 2` times the cost. 1 when `R` is 1.
#' @param B Number of half-sample splits.
#' @param RQ Number of synthetic datasets.
#' @param layers Optional block sizes below the half, for depth beyond 2.
#' @param S Number of sweeps at each of `layers`.
#' @param wm The working model, [wm_haven()] by default.
#' @param seed The dataset's seed. Every task's seed is derived from it.
#' @param parallel `FALSE`, `TRUE` (every available core) or a number of cores;
#'   see [haven()].
#' @param outcome_type `"real"`, `"positive"` or `"count"`; see [haven()].
#'   Drawn from R's generator when `NULL`.
#' @param model_seed The seed every fit starts from. Derived from `seed` when
#'   `NULL`.
#' @param partitions Optional list of fold-label vectors for the first runs on
#'   the full data, to use partitions already drawn.
#' @param keep_first Number of top-layer sweeps whose runs keep every
#'   observation's held-out contributions.
#' @param layer_runs Runs of K-fold CV on each block of the layers below the
#'   half, on the data and inside each synthetic dataset: `aux_runs` by
#'   default, or fewer (at least 2). With `aux_runs = R` and `layer_runs = 2`
#'   the halves and synthetic datasets carry the whole procedure and the lower
#'   layers two runs, so that `haven_score(aux_runs = 2, depth = 4)` scores the
#'   Cross-run depth-4 estimate from the same runs. A block's runs are the
#'   first `layer_runs` of the runs it would get with more.
#' @param working_model The fitted working model of an earlier call on the same
#'   data, seed and `wm` (that call's `$working_model`), to skip fitting and
#'   calibrating it again when several sets of models are run on one dataset.
#' @param fold_seed Optional `function(stage, N, i, j)` or
#'   `function(stage, N, i, j, r)` giving the seed of the fold draw of a run,
#'   or `NULL` to keep the default. `stage` is `"full"` (run `i`), `"half"`
#'   (split `i`, half `j`), `"layer"`, `"syn_full"` (synthetic dataset `i`),
#'   `"syn_half"` or `"syn_layer"`; `N` is the size of the run; `r` is which of
#'   the procedure's `R` runs on that block it is. A function without `r` gives
#'   the seeds of the first of the `R` runs, and the others keep their
#'   defaults. Used to reproduce partitions drawn by earlier code.
#' @return An object of class `haven_runs`.
#' @export
haven_runs <- function(models, x, y, design = cv_design(10L), metric, R = 1L, aux_runs = NULL, B = 50L, RQ = 100L,
                       layers = NULL, S = NULL, wm = wm_haven(), seed = NULL, model_seed = NULL,
                       partitions = NULL, keep_first = 50L, fold_seed = NULL, parallel = FALSE, outcome_type = NULL, working_model = NULL, layer_runs = NULL) {
  t_start <- proc.time()[["elapsed"]]
  .with_parallel(parallel)
  if (inherits(models, "cv_model")) models <- list(models)
  if (!length(models) || !all(vapply(models, inherits, TRUE, "cv_model"))) stop("`models` must be a cv_model or a list of them.", call. = FALSE)
  mn <- vapply(models, `[[`, "", "name"); if (anyDuplicated(mn)) stop("Model names must be distinct: ", paste(mn[duplicated(mn)], collapse = ", "), call. = FALSE)
  names(models) <- mn
  models <- lapply(models, function(m) { m$object <- NULL; m })     # the fitted objects stay with the caller
  X <- if (is.matrix(x)) as.data.frame(x, stringsAsFactors = FALSE) else x
  if (!is.data.frame(X)) stop("`x` must be a data frame or a matrix.", call. = FALSE)
  n <- nrow(X); if (length(y) != n) stop("`x` and `y` have different numbers of observations.", call. = FALSE)
  oc <- .make_outcome(y); binary <- oc$type == "binary"
  metrics <- .as_metrics(metric, oc$type)
  oc$kind <- .outcome_kind(oc, models, outcome_type, metrics, wm)
  if (!inherits(design, "cv_design")) stop("`design` must be a cv_design().", call. = FALSE)
  if (design$stratified && !binary) stop("Stratified folds need a binary outcome.", call. = FALSE)
  R <- as.integer(R); B <- as.integer(B); RQ <- as.integer(RQ)
  if (design$type == "loo" && R != 1L) stop("Leave-one-out has one partition: R must be 1.", call. = FALSE)
  Lr <- .aux_runs(R, aux_runs, design); Lk <- .layer_runs(layer_runs, Lr)                               # runs on each half, lower-layer block and synthetic dataset
  h <- .half_size(design, n)
  lay <- .check_layers(layers, S, design, n, h)
  codec <- .make_codec(X); Xnum <- .encode(codec, X)
  restore <- .save_rng(); on.exit(restore(), add = TRUE)
  if (is.null(seed)) seed <- sample.int(.Machine$integer.max - 1L, 1L)
  seed <- as.double(seed)
  if (is.null(model_seed)) model_seed <- task_seed(seed, "model")
  model_seed <- as.integer(model_seed)

  ctx <- list(X = X, y = oc$y01, binary = binary, models = models, metrics = metrics, design = design, n = n, h = h,
              codec = codec, outcome = oc, seed = seed, model_seed = model_seed, layers = lay, fold_seed = fold_seed, R = R, Lr = Lr, Lk = Lk)
  ctx$xs <- lapply(models, function(m) m$prepare(X))
  ## the block engine (src/engine.cpp): every sweep block run in C++ when every model's fits are in C++ and every
  ## metric is built in, under K-fold CV; identical results to the R path, which is used otherwise
  ctx$codes <- vapply(metrics, function(m) if (is.null(m$code)) 0L else as.integer(m$code), 0L)
  ctx$params <- vapply(metrics, function(m) if (is.null(m$param) || is.na(m$param)) 0 else as.numeric(m$param), 0)
  ## mixed sets: the models with C++ fits run in the engine, the others in the R path, on the same partitions and
  ## synthetic datasets (every model's runs are its own), and the results are merged in the models' order
  cpp <- vapply(models, function(m) is.list(m$cpp), TRUE)
  eng_ok <- design$type %in% c("kfold", "loo") && all(ctx$codes > 0L) && !isFALSE(getOption("cvvar.engine"))   # option FALSE: the R path, for checking
  ctx$engine <- eng_ok && all(cpp)
  ctx$specs <- if (ctx$engine) unname(lapply(models, function(m) c(m$cpp, list(seed = model_seed)))) else NULL
  ctx$keep_first <- keep_first
  ## options(cvvar.syn_cross = TRUE) (experimental): on every synthetic dataset, half and full, keep the mean product of
  ## the centered held-out contributions of two different runs (see .syn_cross()); nothing else in the output changes
  ctx$syn_cross <- isTRUE(getOption("cvvar.syn_cross"))

  ## permutations of the observed rows: the half and each lower layer
  ## (R's generator in C++: identical to set.seed(); replicate(B, sample.int(n)))
  P <- .rrng_perms(task_seed(seed, "split_perm"), n, B)
  perms <- c(list(P), lapply(seq_along(lay$a), function(k) .rrng_perms(task_seed(seed, "layer_perm", k + 1L), n, lay$S[k])))
  ctx$perms <- perms; ctx$blocks <- c(h, lay$a); ctx$nblocks <- c(2L, lay$B)

  ## phase 1: the working model alongside the runs on the observed data
  t1 <- proc.time()[["elapsed"]]
  seq_plan <- inherits(future::plan(), "sequential")
  reuse <- .reusable_wm(working_model, wm, n, seed, oc$kind)             # a working model fitted by an earlier call on these data
  wm_fut <- if (seq_plan || !is.null(reuse)) NULL else future::future(.wm_fit(wm, Xnum, oc$y01, binary, seed, calibrate = FALSE, kind = oc$kind), seed = NULL, packages = "cvvar",
                           globals = list(.wm_fit = .wm_fit, wm = wm, Xnum = Xnum, oc = oc, binary = binary, seed = seed))
  ctx$partitions <- partitions
  parts <- if (eng_ok && any(cpp) && !all(cpp)) list(E = .ctx_part(ctx, cpp, TRUE, model_seed), N = .ctx_part(ctx, !cpp, FALSE, model_seed)) else list(A = ctx)
  tasks <- unlist(lapply(names(parts), function(pn) lapply(.obs_tasks(parts[[pn]], perms, R), function(t) { t$part <- pn; t })), recursive = FALSE)
  res <- .par_lapply(tasks, .run_part_task, parts = parts)
  fw <- if (!is.null(reuse)) reuse else if (seq_plan) .wm_fit(wm, Xnum, oc$y01, binary, seed, calibrate = FALSE, kind = oc$kind) else future::value(wm_fut)
  ## the binary working model's calibration: one task per calibration dataset, at every slope factor, then at the root
  if (!is.null(fw$cal_setup)) {
    tc <- proc.time()[["elapsed"]]
    st <- fw$cal_setup; fw$cal_setup <- NULL
    if (identical(st$kind, "count")) {
      if (st$ok) st <- .wm_count_root(st, fw, do.call(rbind, .par_lapply(seq_len(wm$Rc), .count_task, st = st, out = fw)))
      fw <- .wm_count_finish(fw, st)
    } else {
    if (st$ok) {
      G <- do.call(rbind, .par_lapply(seq_len(wm$Rc), .cal_task, st = st, out = fw, s_values = wm$s_grid))
      st <- .wm_cal_root(st, fw, G)
      if (is.finite(st$cal$s) && st$need_hat) st$hat <- unlist(.par_lapply(seq_len(wm$Rc), .cal_task, st = st, out = fw, s_values = st$cal$s))
    }
    fw <- .wm_cal_finish(fw, st, map = .par_lapply)
    }
    fw$seconds[["calibration"]] <- proc.time()[["elapsed"]] - tc
  }
  t2 <- proc.time()[["elapsed"]]

  ## phase 2: the synthetic datasets
  parts2 <- lapply(parts, function(cx) { c2 <- cx[c("binary", "models", "metrics", "design", "n", "h", "codec", "outcome", "seed", "model_seed", "layers", "blocks",
                                                   "nblocks", "fold_seed", "engine", "specs", "codes", "params", "R", "Lr", "Lk", "syn_cross")]; c2$fw <- fw; c2 })
  syn_tasks <- unlist(lapply(names(parts2), function(pn) lapply(seq_len(RQ), function(r) list(type = "syn", r = r, part = pn))), recursive = FALSE)
  syn_res <- .par_lapply(syn_tasks, .run_part_task, parts = parts2)
  t3 <- proc.time()[["elapsed"]]
  ## collect each part, then merge the parts in the models' order
  tn <- names(metrics); pnames <- lapply(parts, function(cx) names(cx$models))
  coll <- lapply(names(parts), function(pn) {
    cx <- parts[[pn]]; sel <- vapply(tasks, `[[`, "", "part") == pn; tk <- tasks[sel]; rs <- res[sel]; ty <- vapply(tk, `[[`, "", "type"); pm <- names(cx$models)
    list(full = if (cx$engine) .collect_full_engine(rs[[which(ty == "fullchunk")]], R, pm, tn, n) else .collect_full(rs[ty == "full"], R, pm, tn, n),
         sweeps = if (cx$engine) .collect_chunks(rs[ty == "chunk"], tk[ty == "chunk"], cx, keep_first) else .collect_sweeps(rs[ty == "sweep"], tk[ty == "sweep"], cx, keep_first),
         synthetic = .collect_syn(syn_res[vapply(syn_tasks, `[[`, "", "part") == pn], RQ, pm, tn, length(lay$a), Lr, Lk))
  })
  merged <- if (length(coll) == 1L) coll[[1]] else .merge_models(coll, unname(pnames), mn)

  out <- list(n = n, h = h, design = design, metrics = names(metrics), models = mn,
              metric_range = lapply(metrics, function(m) if (is.null(m$range)) .metric_range(m$name) else m$range), metric_scale = lapply(metrics, function(m) if (is.null(m$scale)) .metric_scale(m$name) else m$scale), outcome = oc[c("type", "levels", "positive", "class", "kind")],
              R = R, aux_runs = Lr, layer_runs = Lk, B = B, RQ = RQ, layers = lay, seed = seed, model_seed = model_seed, wm = wm$name, keep_first = keep_first,
              n_coef = lapply(models, function(m) if (is.null(m$n_coef)) NA_real_ else m$n_coef(ctx$xs[[m$name]])),
              full = merged$full, sweeps = merged$sweeps,
              working_model = c(fw[setdiff(names(fw), "wm")], list(fitted_for = list(seed = seed, n = n, wm = wm$name, kind = oc$kind))),
              synthetic = merged$synthetic,
              seconds = c(setup = t1 - t_start, observed_and_working_model = t2 - t1, synthetic = t3 - t2, total = t3 - t_start,
                          working_model = fw$seconds),
              version = .cvvar_version())
  class(out) <- "haven_runs"
  out
}

## A working model handed over from an earlier haven_runs() call is used again only if it was fitted to the same
## data (same seed and size), with the same working model and outcome type, and still holds its fitted covariate law.
.reusable_wm <- function(fw, wm, n, seed, kind) {
  if (is.null(fw)) return(NULL)
  f <- fw$fitted_for
  if (is.null(f) || !identical(as.double(f$seed), as.double(seed)) || !identical(as.integer(f$n), as.integer(n)) || !identical(f$wm, wm$name) ||
      !identical(f$kind, kind) || is.null(fw$xgen$X))
    stop("`working_model` was not fitted by haven_runs() to these data with this seed and working model.", call. = FALSE)
  fw$wm <- wm; fw$cal_setup <- NULL; fw$fitted_for <- NULL
  fw
}
.cal_task <- function(r, st, out, s_values) .wm_cal_r(st, out, r, s_values)
.run_part_task <- function(task, parts) .run_task(task, parts[[task$part]])

## The runs on the observed data as tasks: engine chunks, or one task per run and per sweep in the R path.
.obs_tasks <- function(ctx, perms, R) {
  sweep_tasks <- if (ctx$engine) unlist(lapply(seq_along(perms), function(k) { S <- ncol(perms[[k]]); st <- seq(1L, S, by = .CHUNK)
                     lapply(st, function(a) list(type = "chunk", k = k, from = a, to = min(S, a + .CHUNK - 1L))) }), recursive = FALSE)
                 else unlist(lapply(seq_along(perms), function(k) lapply(seq_len(ncol(perms[[k]])), function(s) list(type = "sweep", k = k, s = s))), recursive = FALSE)
  full_tasks <- if (ctx$engine) list(list(type = "fullchunk", r = seq_len(R))) else lapply(seq_len(R), function(r) list(type = "full", r = r))
  c(full_tasks, sweep_tasks)
}

## The context for the models in sel, run in the engine or in the R path.
.ctx_part <- function(ctx, sel, engine, model_seed) {
  cx <- ctx; cx$models <- ctx$models[sel]; cx$xs <- ctx$xs[sel]; cx$engine <- engine
  cx$specs <- if (engine) unname(lapply(cx$models, function(m) c(m$cpp, list(seed = model_seed)))) else NULL
  cx
}

## Merge the results of model subsets: every array with a dimension named by a part's models is bound along it and
## put in the models' order; anything else is the same in every part and is taken from the first.
.merge_models <- function(xs, nms, mn) {
  x1 <- xs[[1]]
  if (is.null(x1)) return(NULL)
  if (is.list(x1)) {
    out <- x1
    ## fields by name where the list is named (the engine and the R path do not build them in the same order)
    key <- if (!is.null(names(x1)) && all(nzchar(names(x1))) && !anyDuplicated(names(x1))) names(x1) else seq_along(x1)
    for (i in key) { v <- .merge_models(lapply(xs, function(x) x[[i]]), nms, mn); if (is.null(v)) out[i] <- list(NULL) else out[[i]] <- v }
    return(out)
  }
  dn <- dimnames(x1); if (is.null(dn)) return(x1)
  d <- which(vapply(dn, function(v) identical(v, nms[[1]]), TRUE)); if (!length(d)) return(x1)
  d <- d[1]; nd <- length(dim(x1)); perm <- c(setdiff(seq_len(nd), d), d)
  pieces <- lapply(xs, function(x) aperm(x, perm))
  dm <- dim(pieces[[1]]); dm[nd] <- sum(vapply(pieces, function(p) dim(p)[nd], 0L))
  dnm <- dimnames(pieces[[1]]); dnm[[nd]] <- unlist(nms)
  y <- .reorder_last(array(unlist(lapply(pieces, function(p) as.vector(p)), use.names = FALSE), dm, dnm), match(mn, unlist(nms)))
  storage.mode(y) <- storage.mode(x1)
  aperm(y, order(perm))
}
## put the slices of the last dimension of y in the order idx
.reorder_last <- function(y, idx) {
  dm <- dim(y); nd <- length(dm); slab <- prod(dm[-nd])
  v <- as.vector(y); out <- v
  for (t in seq_along(idx)) out[(t - 1) * slab + seq_len(slab)] <- v[(idx[t] - 1) * slab + seq_len(slab)]
  dn <- dimnames(y); if (!is.null(dn)) dn[[nd]] <- dn[[nd]][idx]
  array(out, dm, dn)
}
.count_task <- function(r, st, out) .wm_count_r(st, out, r)

## The outcome's type for the working model: "binary" (detected from the values, as always), else outcome_type as
## given, else as the adapters set it from the fitted family, else "real". Never inferred from the values of y.
.outcome_kind <- function(oc, models, outcome_type, metrics, wm) {
  if (oc$type == "binary") {
    if (!is.null(outcome_type) && !identical(outcome_type, "binary"))
      stop("The outcome has two values, so it is binary; `outcome_type` is for numeric outcomes with more than two values.", call. = FALSE)
    return("binary")
  }
  if (is.null(outcome_type)) {
    t <- unique(unlist(lapply(models, `[[`, "outcome_type")))
    if (length(t) > 1L) stop("The models' families imply different outcome types (", paste(t, collapse = ", "), "). Set `outcome_type`.", call. = FALSE)
    outcome_type <- if (length(t)) t else "real"
  }
  if (!(length(outcome_type) == 1L && outcome_type %in% c("real", "positive", "count")))
    stop("`outcome_type` must be \"real\", \"positive\" or \"count\".", call. = FALSE)
  y <- oc$y01
  if (outcome_type == "positive" && any(y <= 0)) stop("`outcome_type = \"positive\"` needs every outcome to be greater than 0.", call. = FALSE)
  if (outcome_type == "count" && any(y < 0 | y != round(y))) stop("`outcome_type = \"count\"` needs the outcomes to be nonnegative whole numbers.", call. = FALSE)
  if (outcome_type == "count" && any(vapply(models, function(m) isTRUE(m$has_offset), TRUE)))
    stop("A model has an offset, which the count working model does not support.", call. = FALSE)
  need <- names(metrics)[vapply(metrics, function(m) isTRUE(m$positive), TRUE)]
  if (outcome_type == "real" && length(need))
    stop("Metric(s) ", paste(need, collapse = ", "), " need a positive outcome. Set `outcome_type = \"positive\"` or `\"count\"`.", call. = FALSE)
  if (outcome_type != "real" && !identical(wm$type, "haven")) stop("Positive and count outcomes need wm_haven().", call. = FALSE)
  outcome_type
}

## parallel = TRUE: every available core; a number: that many cores; FALSE: the plan already set (sequential unless
## the user set one). The plan is set for the calling function only and restored when it returns. Forked workers
## where the platform allows them (not on Windows or in RStudio), separate R sessions otherwise.
.with_parallel <- function(parallel, envir = parent.frame()) {
  if (isFALSE(parallel) || is.null(parallel)) return(invisible(NULL))
  n <- if (isTRUE(parallel)) future::availableCores() else as.integer(parallel)
  if (length(n) != 1L || is.na(n) || n < 1L) stop("`parallel` must be TRUE, FALSE or a number of cores.", call. = FALSE)
  if (n == 1L) return(invisible(NULL))
  old <- if (future::supportsMulticore()) future::plan(future::multicore, workers = n) else future::plan(future::multisession, workers = n)
  do.call(on.exit, list(substitute(future::plan(old), list(old = old)), add = TRUE), envir = envir)
  invisible(n)
}

## Under a sequential plan the tasks are run by lapply(): same results (every task sets its own seed), without
## future's search for globals on each call.
.par_lapply <- function(X, FUN, ...) {
  if (inherits(future::plan(), "sequential")) return(lapply(X, FUN, ...))
  task <- function(x, ...) { op <- options(cvvar.worker = TRUE); on.exit(options(op)); FUN(x, ...) }   # models use one thread in workers
  future.apply::future_lapply(X, task, ..., future.seed = NULL, future.packages = "cvvar", future.scheduling = 2)
}

.cvvar_version <- function() {
  v <- tryCatch(as.character(utils::packageVersion("cvvar")), error = function(e) NA_character_)
  d <- tryCatch(utils::packageDescription("cvvar"), error = function(e) NULL)
  list(version = v, commit = .cvvar_commit(d), R = R.version.string)
}

## The commit the installed package was built from: RemoteSha when installed from GitHub, else the Commit field that
## the release build writes into DESCRIPTION, else NA.
.cvvar_commit <- function(d) {
  if (is.null(d)) return(NA_character_)
  if (!is.null(d$RemoteSha)) return(d$RemoteSha)
  if (!is.null(d$Commit)) return(d$Commit)
  NA_character_
}

## The number of runs of K-fold CV on each half, lower-layer block and synthetic dataset: `aux_runs`, 2 by default when
## the procedure has two runs or more, 1 when it has one. One run when the procedure has several is refused: the
## correction of the square needs the runs' sample variance.
.aux_runs <- function(R, aux_runs, design) {
  if (design$type == "loo" || R == 1L) {
    if (!is.null(aux_runs) && !identical(as.integer(aux_runs), 1L)) stop("A procedure of one run has one run on each half: `aux_runs` must be 1.", call. = FALSE)
    return(1L)
  }
  if (is.null(aux_runs)) return(2L)
  L <- as.integer(aux_runs)
  if (length(L) != 1L || is.na(L) || L < 2L || L > R) stop("`aux_runs` must be between 2 and R (", R, ").", call. = FALSE)
  L
}

## Runs on each lower-layer block: `layer_runs`, between 2 and the runs on each half; as many as on each half by default.
.layer_runs <- function(layer_runs, Lr) {
  if (is.null(layer_runs)) return(Lr)
  L <- as.integer(layer_runs)
  if (length(L) != 1L || is.na(L) || L > Lr || L < min(2L, Lr)) stop("`layer_runs` must be between ", min(2L, Lr), " and `aux_runs` (", Lr, ").", call. = FALSE)
  L
}

## Layers below the half: sizes, blocks per sweep and sweeps.
.check_layers <- function(layers, S, design, n, h) {
  if (is.null(layers) || !length(layers)) return(list(a = integer(0), B = integer(0), S = integer(0)))
  a <- as.integer(layers); S <- as.integer(rep_len(S, length(a)))
  if (anyNA(S) || any(S < 1L)) stop("`S` must give a positive number of sweeps for every layer.", call. = FALSE)
  if (is.unsorted(rev(a), strictly = TRUE) || any(a >= h)) stop("`layers` must be decreasing block sizes below the half (", h, ").", call. = FALSE)
  if (design$type == "kfold" && any(a %% design$K != 0L)) stop("Block sizes must be multiples of K.", call. = FALSE)
  list(a = a, B = as.integer(n %/% a), S = S)
}

## The seed of a run's fold draw: the default unless the caller's fold_seed gives one. r: which of the procedure's
## R runs on the block this is. A fold_seed without an argument for r speaks for the first run only.
.fseed <- function(ctx, default, stage, N, i = 0L, j = 0L, r = 1L) {
  fs <- ctx$fold_seed
  if (is.null(fs)) return(default)
  s <- if (.takes_run(fs)) fs(stage, N, i, j, r) else if (r > 1L) NULL else fs(stage, N, i, j)
  if (is.null(s)) default else s
}
.takes_run <- function(f) { a <- names(formals(f)); length(a) >= 5L || "..." %in% a }

## The dataset seed that the fold draws of run r of the procedure start from: the dataset's seed for the first run, a
## hash of it and r for the others. Every block's default fold seed in run r is the stage's seed at this base, so the
## first run draws the partitions cvvar has always drawn and the R runs on a block have independent partitions.
.run_base <- function(seed, r) if (r <= 1L) seed else as.double(task_seed(seed, "procedure_run", r))

## One task.
.run_task <- function(task, ctx) {
  switch(task$type,
         full = {
           f <- if (!is.null(ctx$partitions) && length(ctx$partitions) >= task$r) as.integer(ctx$partitions[[task$r]]) else {
             .set_task_seed(.fseed(ctx, task_seed(ctx$seed, "full_run", task$r), "full", ctx$n, task$r)); .draw_folds(ctx$design, ctx$y) }
           .cv_run(ctx$xs, ctx$y, f, ctx$models, ctx$metrics, ctx$model_seed, ctx$binary, contrib = TRUE, loo = ctx$design$type == "loo")
         },
         sweep = {
           k <- task$k; s <- task$s; a <- ctx$blocks[k]; nb <- ctx$nblocks[k]; perm <- ctx$perms[[k]][, s]
           lapply(seq_len(nb), function(j) {
             rows <- perm[(j - 1L) * a + seq_len(a)]
             ## the block's aux_runs runs, each with its own partition
             r <- .combine_runs(lapply(seq_len(if (k == 1L) ctx$Lr else ctx$Lk), function(q) {
               b <- .run_base(ctx$seed, q)
               .set_task_seed(if (k == 1L) .fseed(ctx, task_seed(b, "half", s, j), "half", a, s, j, q)
                              else .fseed(ctx, task_seed(b, "layer_block", k, s, j), "layer", a, s, j, q))
               f <- .draw_folds(ctx$design, ctx$y[rows])
               .cv_run(lapply(ctx$xs, .rows, i = rows), ctx$y[rows], f, ctx$models, ctx$metrics, ctx$model_seed, ctx$binary, contrib = TRUE,
                       loo = ctx$design$type == "loo")
             }))
             r$rows <- rows; r
           })
         },
         fullchunk = {
           r <- task$r; R <- length(r); n <- ctx$n
           seeds <- matrix(vapply(r, function(i) as.integer(.fseed(ctx, task_seed(ctx$seed, "full_run", i), "full", n, i)), 0L), R, 1L)
           fm <- matrix(0L, n, R)
           for (i in r) if (!is.null(ctx$partitions) && length(ctx$partitions) >= i) fm[, i] <- as.integer(ctx$partitions[[i]])
           .engine_blocks(ctx, ctx$xs, ctx$y, matrix(seq_len(n), n, R), r, n, 1L, seeds, R, FALSE, fm)
         },
         chunk = {
           k <- task$k; ss <- task$from:task$to; a <- ctx$blocks[k]; nb <- ctx$nblocks[k]; stage <- if (k == 1L) "half" else "layer"
           P <- ctx$perms[[k]][, ss, drop = FALSE]
           ## run q of the procedure on every block of the chunk; contributions kept for sweeps 1..nk
           run <- function(q, nk) .engine_blocks(ctx, ctx$xs, ctx$y, P, ss, a, nb, .block_seeds(ctx, stage, k, ss, nb, a, q), nk, TRUE, NULL)
           .procedure_engine(if (k == 1L) ctx$Lr else ctx$Lk, run, P, ss, a, nb, length(ctx$models), length(ctx$metrics), ctx$n, if (k == 1L) ctx$keep_first else 0L)
         },
         syn = .run_synthetic(task$r, ctx))
}

## sweeps per engine task
.CHUNK <- 50L

## Fold seeds of the blocks of sweeps ss (rows) at a layer: the half (fixed offsets) or a lower layer (hashed), or the
## caller's fold_seed. Synthetic datasets: stage "syn_half" (i = dataset, j = half) or "syn_layer" (i = dataset).
.block_seeds <- function(ctx, stage, k, ss, nb, a, q = 1L) {
  out <- .block_seeds_cpp(as.double(.run_base(ctx$seed, q)), stage, as.integer(k), as.integer(ss), as.integer(nb))   # the default seeds of run q, in C++
  if (is.null(ctx$fold_seed)) return(out)
  for (t in seq_along(ss)) for (j in seq_len(nb)) out[t, j] <- .fseed(ctx, out[t, j], stage, a, ss[t], j, q)   # the fold seeds
  out
}
.block_seeds_r <- function(ctx, stage, k, ss, nb, a, q = 1L) {
  b <- .run_base(ctx$seed, q)
  out <- matrix(0L, length(ss), nb)
  for (t in seq_along(ss)) for (j in seq_len(nb)) {
    s <- ss[t]
    def <- switch(stage, half = task_seed(b, "half", s, j), layer = task_seed(b, "layer_block", k, s, j),
                  syn_half = task_seed(b, "syn_half", s, j), syn_layer = task_seed(b, "syn_layer_block", s, k, j))
    out[t, j] <- .fseed(ctx, def, stage, a, s, j, q)
  }
  out
}

## One engine call.
.engine_blocks <- function(ctx, xs, y, perm, ids, a, nb, seeds, nk, want_obs, fold_mat = NULL) {
  b <- ctx$binary
  if (is.null(fold_mat)) fold_mat <- matrix(0L, 0L, 0L)
  .cv_blocks_cpp(ctx$specs, unname(xs), as.numeric(y), perm, as.integer(ids), as.integer(a), as.integer(nb), seeds, as.integer(ctx$design$K),
                 isTRUE(ctx$design$stratified), ctx$codes, ctx$params, b, .P_EPS, if (b) .NULL_LO else -Inf, if (b) 1 - .NULL_LO else Inf, .ONECLASS_EPS,
                 as.integer(nk), want_obs, fold_mat, ctx$design$type == "loo")
}

## ---- the procedure's run of a block, from its R runs ----------------------------------------------------------------
##
## The CV procedure is R runs of K-fold CV with independent partitions, and its estimate on a block of data is the mean
## of the R runs' estimates. HAVEN runs the procedure on every block it uses, so a block's run is summarized as one
## K-fold run is, at the level of the procedure:
##   est       the mean of the R runs' estimates; NA unless all R are defined
##   defined   all R runs are defined
##   contrib   each observation's held-out contribution averaged over the R runs (every run holds it out once)
##   s2        the sample variance of those averaged contributions; where contributions are not kept (the synthetic
##             datasets), the mean of the R runs' s2
##   null      a null run of the CV procedure (O'Connell and Speiser, 2026): the fit on some fold has constant held-out
##             predictions, over the procedure's R x K folds
##   n_null, n_rank_deficient, n_not_converged, n_no_pred, n_warn: fold counts summed over the R runs
## With R = 1 it is the run itself, unchanged. Each of the R runs' est, s2 and n_null is kept as `rep`.

## rows of X: the sample variance of the finite values, NA with fewer than three (.vfin() by row)
.row_vfin <- function(X) {
  fin <- is.finite(X); cnt <- rowSums(fin); X0 <- X; X0[!fin] <- 0
  D <- X0 - rowSums(X0) / cnt; D[!fin] <- 0
  out <- rowSums(D * D) / (cnt - 1); out[cnt < 3L] <- NA_real_
  out
}

## rs: the output of .cv_run() for each of the runs on one block (models x metrics).
.combine_runs <- function(rs) {
  R <- length(rs); if (R == 1L) return(rs[[1]])
  out <- rs[[1]]; add <- function(f) Reduce(`+`, lapply(rs, `[[`, f))
  def <- Reduce(`&`, lapply(rs, `[[`, "defined")); est <- add("est") / R; est[!def] <- NA_real_
  nn <- add("n_null"); storage.mode(nn) <- "integer"
  out$est <- est; out$defined <- def; out$n_null <- nn; out$null <- nn > 0L
  for (f in .model_fields) { v <- add(f); storage.mode(v) <- "integer"; out[[f]] <- v }
  keep <- function(f) array(unlist(lapply(rs, `[[`, f), use.names = FALSE), c(dim(est), R), c(dimnames(est), list(NULL)))
  out$rep <- list(est = keep("est"), s2 = keep("s2"), n_null = keep("n_null"))
  if (!is.null(rs[[1]]$contrib)) {
    C <- add("contrib") / R; d <- dim(C)                                            # block size x models x metrics
    out$contrib <- C
    out$s2 <- array(.row_vfin(matrix(aperm(C, c(2L, 3L, 1L)), d[2] * d[3], d[1])), dim(est), dimnames(est))
    ## each of the first .KEEP_RUNS runs' contributions; the later runs' as sums over the null runs and over the others
    out$rep$contrib <- lapply(rs[seq_len(min(R, .KEEP_RUNS))], `[[`, "contrib")
    if (R > .KEEP_RUNS) {
      z <- list(count_fit = array(0L, d), sum_fit = array(0, d), count_null = array(0L, d), sum_null = array(0, d))
      for (q in (.KEEP_RUNS + 1L):R) {
        cb <- rs[[q]]$contrib; fin <- is.finite(cb); cb[!fin] <- 0
        nl <- rep(as.vector(rs[[q]]$n_null > 0L), each = d[1]); dim(nl) <- d
        z$count_fit <- z$count_fit + (fin & !nl); z$sum_fit <- z$sum_fit + cb * !nl
        z$count_null <- z$count_null + (fin & nl); z$sum_null <- z$sum_null + cb * nl
      }
      out$rep$rest <- z
    }
  } else out$s2 <- add("s2") / R
  out
}

## Runs of a block whose held-out contributions are kept one run at a time (the first so many).
.KEEP_RUNS <- 2L

## Per observation, the count and the sum of its held-out contributions over blocks and runs, split by whether the run
## on the block was null (some fold with constant held-out predictions). C: S x nb x a x L x M contributions of one
## run; isnull: S x nb x L x M; perm: the rows of the sweeps' blocks. Kept for the runs beyond the first .KEEP_RUNS.
.obs_rest_add <- function(acc, C, isnull, perm, a, n) {
  d <- dim(C); S <- d[1]; nb <- d[2]; LM <- d[4] * d[5]
  if (is.null(acc)) acc <- list(count_fit = matrix(0L, n, LM), sum_fit = matrix(0, n, LM), count_null = matrix(0L, n, LM), sum_null = matrix(0, n, LM))
  for (s in seq_len(S)) for (j in seq_len(nb)) {
    rows <- perm[(j - 1L) * a + seq_len(a), s]
    cb <- matrix(C[s, j, , , ], a, LM); fin <- is.finite(cb); cb[!fin] <- 0
    nl <- matrix(rep(as.vector(isnull[s, j, , ]), each = a), a, LM)
    acc$count_fit[rows, ] <- acc$count_fit[rows, ] + (fin & !nl); acc$sum_fit[rows, ] <- acc$sum_fit[rows, ] + cb * !nl
    acc$count_null[rows, ] <- acc$count_null[rows, ] + (fin & nl); acc$sum_null[rows, ] <- acc$sum_null[rows, ] + cb * nl
  }
  acc
}
.REST_FIELDS <- c("count_fit", "sum_fit", "count_null", "sum_null")

## The engine's output for the runs of every block of a chunk (S sweeps of nb blocks of a rows; perm: their rows; ids:
## their sweep numbers). run(q, nk): the engine's output of run q, contributions kept for sweeps 1..nk. With R > 1
## runs every sweep's contributions are taken from the engine and averaged over the runs one run at a time; for the
## first keep_first sweeps the first .KEEP_RUNS runs' contributions are kept run by run, their average over all the
## runs when there are more, and the later runs' as per-observation sums over the null runs and over the others.
.procedure_engine <- function(R, run, perm, ids, a, nb, L, M, n, keep_first) {
  if (R == 1L) return(run(1L, keep_first))
  S <- length(ids); SB <- S * nb; nk <- max(ids); kp <- which(ids <= keep_first); Rk <- min(R, .KEEP_RUNS)
  E <- V <- matrix(NA_real_, SB * L * M, R); NN <- matrix(NA_integer_, SB * L * M, R)
  Ck <- if (length(kp)) array(NA_real_, c(Rk, length(kp), nb, a, L, M)) else NULL; rest <- NULL
  for (q in seq_len(R)) {
    z <- run(q, nk)
    E[, q] <- z$est; V[, q] <- z$s2; NN[, q] <- z$n_null
    if (keep_first > 0L && (q > Rk || length(kp))) {                          # the top layer
      Cq <- array(z$contrib, c(S, nb, a, L, M))
      if (q <= Rk) Ck[q, , , , , ] <- Cq[kp, , , , , drop = FALSE]
      else rest <- .obs_rest_add(rest, Cq, array(z$n_null, c(S, nb, L, M)) > 0L, perm, a, n)
    }
    if (q == 1L) { est <- z$est; def <- z$defined; nn <- z$n_null; C <- z$contrib; mod <- z[.model_fields] }
    else { est <- est + z$est; def <- def & z$defined; nn <- nn + z$n_null; C <- C + z$contrib
           for (f in .model_fields) mod[[f]] <- mod[[f]] + z[[f]] }
  }
  est <- est / R; est[!def] <- NA_real_
  C <- array(C / R, c(S, nb, a, L, M))
  out <- list(est = est, defined = def, s2 = .row_vfin(matrix(aperm(C, c(1L, 2L, 4L, 5L, 3L)), SB * L * M, a)), null = nn > 0L, n_null = nn)
  for (f in .model_fields) out[[f]] <- mod[[f]]
  ## each observation's averaged contributions over the blocks that held it: count, sum and sum of squares
  oc <- matrix(0L, n, L * M); os <- oq <- matrix(0, n, L * M)
  for (s in seq_len(S)) for (j in seq_len(nb)) {
    rows <- perm[(j - 1L) * a + seq_len(a), s]
    cb <- matrix(C[s, j, , , ], a, L * M); fin <- is.finite(cb); cb[!fin] <- 0
    oc[rows, ] <- oc[rows, ] + fin; os[rows, ] <- os[rows, ] + cb; oq[rows, ] <- oq[rows, ] + cb * cb
  }
  out$obs_count <- as.integer(oc); out$obs_sum <- as.numeric(os); out$obs_sumsq <- as.numeric(oq)
  if (length(kp)) {
    out$contrib_ids <- as.integer(ids[kp]); out$run_contrib <- as.numeric(Ck)
    if (R > Rk) out$contrib <- as.numeric(C[kp, , , , , drop = FALSE])       # with R = 2 the average is that of the two kept runs
  }
  if (!is.null(rest)) out$obs_rest <- rest
  out$rep <- list(est = E, s2 = V, n_null = NN)
  out
}

## Engine output of the R0 full runs into the arrays .collect_full() builds.
.collect_full_engine <- function(z, R, mn, tn, n) {
  L <- length(mn); M <- length(tn); d3 <- list(NULL, mn, tn)
  out <- list()
  for (f in .run_fields) out[[f]] <- array(z[[f]], c(R, L, M), d3)          # [R, 1 block, L, M] with the block dropped
  for (f in .model_fields) out[[f]] <- matrix(z[[f]], R, L, dimnames = list(NULL, mn))
  out$contrib <- array(z$contrib, c(R, n, L, M), list(NULL, NULL, mn, tn))   # [R, 1, n, L, M]
  out[c("est", "defined", "s2", "null", "n_null", "contrib", .model_fields)]
}

## Engine output of the sweep chunks into the arrays .collect_sweeps() builds.
.collect_chunks <- function(res, tasks, ctx, keep_first) {
  mn <- names(ctx$models); tn <- names(ctx$metrics); L <- length(mn); M <- length(tn); n <- ctx$n
  ks <- vapply(tasks, `[[`, 1L, "k")
  lapply(seq_along(ctx$blocks), function(k) {
    idx <- which(ks == k); S <- ncol(ctx$perms[[k]]); nb <- ctx$nblocks[k]; a <- ctx$blocks[k]
    nk <- if (k == 1L) min(keep_first, S) else 0L
    d4 <- list(NULL, NULL, mn, tn); d3 <- list(NULL, mn, tn)
    o <- list(block_size = a, blocks = nb, sweeps = S)
    na_of <- list(est = NA_real_, defined = FALSE, s2 = NA_real_, null = NA, n_null = NA_integer_)
    for (f in .run_fields) o[[f]] <- array(na_of[[f]], c(S, nb, L, M), d4)
    for (f in c("obs_count", "obs_sum", "obs_sumsq")) o[[f]] <- array(if (f == "obs_count") 0L else 0, c(n, L, M), d3)
    for (f in .model_fields) o[[f]] <- array(NA_integer_, c(S, nb, L), list(NULL, NULL, mn))
    R <- if (k == 1L) ctx$Lr else ctx$Lk; d5 <- list(NULL, NULL, mn, tn, NULL)                     # each of the aux_runs runs on each block
    Rk <- min(R, .KEEP_RUNS); d6 <- list(NULL, NULL, NULL, NULL, mn, tn)
    if (nk && (R == 1L || R > Rk)) o$contrib <- array(NA_real_, c(nk, nb, a, L, M), list(NULL, NULL, NULL, mn, tn))
    if (nk && R > 1L) o$run_contrib <- array(NA_real_, c(Rk, nk, nb, a, L, M), d6)
    if (nk && R > Rk) o$obs_rest <- stats::setNames(lapply(.REST_FIELDS, function(f) array(if (startsWith(f, "count")) 0L else 0, c(n, L, M), d3)), .REST_FIELDS)
    if (R > 1L) for (f in .rep_fields) o[[paste0(f, "_runs")]] <- array(if (f == "n_null") NA_integer_ else NA_real_, c(S, nb, L, M, R), d5)
    for (t in idx) {
      z <- res[[t]]; ss <- tasks[[t]]$from:tasks[[t]]$to; Sc <- length(ss)
      if (R > 1L) for (f in .rep_fields) o[[paste0(f, "_runs")]][ss, , , , ] <- array(z$rep[[f]], c(Sc, nb, L, M, R))
      for (f in .run_fields) o[[f]][ss, , , ] <- array(z[[f]], c(Sc, nb, L, M))
      for (f in .model_fields) o[[f]][ss, , ] <- array(z[[f]], c(Sc, nb, L))
      for (f in c("obs_count", "obs_sum", "obs_sumsq")) o[[f]][] <- o[[f]] + z[[f]]
      ## (exact names: `$` would match contrib_ids for a missing contrib)
      if (nk && !is.null(z[["contrib"]])) o$contrib[z$contrib_ids, , , , ] <- array(z[["contrib"]], c(length(z$contrib_ids), nb, a, L, M))
      if (nk && !is.null(z[["run_contrib"]])) o$run_contrib[, z$contrib_ids, , , , ] <- array(z[["run_contrib"]], c(Rk, length(z$contrib_ids), nb, a, L, M))
      if (!is.null(z$obs_rest) && !is.null(o$obs_rest)) for (f in .REST_FIELDS) o$obs_rest[[f]][] <- o$obs_rest[[f]] + as.vector(z$obs_rest[[f]])
    }
    o
  })
}

## One synthetic dataset: its full run, its two halves, and one arrangement into
## blocks at each lower layer.
.run_synthetic <- function(r, ctx) {
  n <- ctx$n; h <- ctx$h; base <- ctx$seed
  d <- .wm_synthetic(ctx$fw, n, base, r)
  if (is.null(d$y)) return(list(ok = FALSE))
  y <- d$y
  xs <- lapply(ctx$models, function(m) if (is.function(m$prepare_num)) m$prepare_num(d$X, ctx$codec) else NULL)
  need <- vapply(xs, is.null, TRUE)
  if (any(need)) { Xdf <- .decode(ctx$codec, d$X); for (l in which(need)) xs[[l]] <- ctx$models[[l]]$prepare(Xdf) }
  R <- ctx$Lr; loo <- ctx$design$type == "loo"; Lk <- if (is.null(ctx$Lk)) R else ctx$Lk   # runs on each lower-layer block
  keepc <- isTRUE(ctx$syn_cross) && R >= 2L; nkc <- if (keepc) as.integer(r) else 0L; LL <- length(ctx$models); MM <- length(ctx$metrics)
  if (isTRUE(ctx$engine)) {
    ## everything in C++: the permutations and fold draws from R's generator in C++ (rrng.h), the full run, the halves
    ## and the lower-layer blocks in the engine. The procedure's R runs share the dataset, its halves and its blocks,
    ## and each has its own partitions.
    perm <- as.integer(.rrng_sample_int(task_seed(base, "syn_split", r), n)); halves <- list(perm[seq_len(h)], perm[h + seq_len(h)])
    pks <- lapply(seq_along(ctx$layers$a), function(k) as.integer(.rrng_sample_int(task_seed(base, "syn_layer_perm", r, k + 1L), n)))
    blk <- function(z, j) { L <- length(ctx$models); M <- length(ctx$metrics); dn <- list(names(ctx$models), names(ctx$metrics))
      g <- function(f) { v <- array(z[[f]], c(1L, length(z[[f]]) / (L * M), L, M))[1, j, , ]; matrix(v, L, M, dimnames = dn) }
      out <- list(est = g("est"), s2 = g("s2"), null = g("null"), n_null = g("n_null"), defined = g("defined"))
      for (mf in .model_fields) out[[mf]] <- stats::setNames(array(z[[mf]], c(1L, length(z[[mf]]) / L, L))[1, j, ], names(ctx$models))
      out }
    one <- function(q) {
      bq <- .run_base(base, q)
      hseed <- .block_seeds(ctx, "syn_half", 0L, r, 2L, h, q)
      ## the full run's partition is drawn on its own, apart from the partitions of the halves: given the synthetic
      ## dataset, its full-run estimate and its half estimates are then independent
      f <- if (loo) seq_len(n) else .rrng_draw_folds(as.integer(.fseed(ctx, task_seed(bq, "syn_run", r), "syn_full", n, r, 0L, q)), ctx$design$K, isTRUE(ctx$design$stratified), as.numeric(y))
      zf <- .engine_blocks(ctx, xs, y, matrix(seq_len(n), n, 1L), r, n, 1L, matrix(1L, 1L, 1L), nkc, FALSE, matrix(as.integer(f), n, 1L))
      zh <- .engine_blocks(ctx, xs, y, matrix(perm, ncol = 1L), r, h, 2L, hseed, nkc, FALSE)
      list(ctr = if (keepc) { ch <- array(zh$contrib, c(2L, h, LL, MM)); list(array(zf$contrib, c(n, LL, MM)), array(ch[1L, , , ], c(h, LL, MM)), array(ch[2L, , , ], c(h, LL, MM))) },
           full = blk(zf, 1L), half = lapply(1:2, function(j) blk(zh, j)),
           layers = if (q > Lk) NULL else lapply(seq_along(ctx$layers$a), function(k) {
             a <- ctx$layers$a[k]; nb <- ctx$layers$B[k]
             zk <- .engine_blocks(ctx, xs, y, matrix(pks[[k]][seq_len(a * nb)], ncol = 1L), r, a, nb, .block_seeds(ctx, "syn_layer", k + 1L, r, nb, a, q), nkc, FALSE)
             structure(lapply(seq_len(nb), function(j) blk(zk, j)), lctr = if (keepc) array(zk$contrib, c(nb, a, LL, MM)))
           }))
    }
    reps <- lapply(seq_len(R), one); cross <- if (keepc) .syn_cross(lapply(reps, `[[`, "ctr"), names(ctx$models), names(ctx$metrics))
    lcross <- if (keepc) .syn_cross_layers(reps[seq_len(Lk)], names(ctx$models), names(ctx$metrics))
    for (q in seq_len(R)) { reps[[q]]$ctr <- NULL; for (k in seq_along(reps[[q]]$layers)) attr(reps[[q]]$layers[[k]], "lctr") <- NULL }
    return(c(list(ok = TRUE), .combine_syn(reps, Lk), list(sigma_ratio_max = d$sigma_ratio_max), if (keepc) list(cross = cross, cross_layers = lcross)))
  }
  .set_task_seed(task_seed(base, "syn_split", r)); perm <- sample.int(n); halves <- list(perm[seq_len(h)], perm[h + seq_len(h)])
  pks <- lapply(seq_along(ctx$layers$a), function(k) { .set_task_seed(task_seed(base, "syn_layer_perm", r, k + 1L)); sample.int(n) })
  run <- function(rows, folds) .cv_run(if (is.null(rows)) xs else lapply(xs, .rows, i = rows), if (is.null(rows)) y else y[rows],
                                       folds, ctx$models, ctx$metrics, ctx$model_seed, ctx$binary, contrib = keepc, loo = loo)
  strip <- function(x) { x["contrib"] <- NULL; x }
  one <- function(q) {
    bq <- .run_base(base, q)
    hf <- lapply(1:2, function(j) { .set_task_seed(.fseed(ctx, task_seed(bq, "syn_half", r, j), "syn_half", h, r, j, q)); .draw_folds(ctx$design, y[halves[[j]]]) })
    .set_task_seed(.fseed(ctx, task_seed(bq, "syn_run", r), "syn_full", n, r, 0L, q)); f <- .draw_folds(ctx$design, y)   # drawn on its own, apart from the halves' partitions
    zf <- run(NULL, f); zh <- lapply(1:2, function(j) run(halves[[j]], hf[[j]]))
    list(ctr = if (keepc) list(array(zf$contrib, c(n, LL, MM)), array(zh[[1]]$contrib, c(h, LL, MM)), array(zh[[2]]$contrib, c(h, LL, MM))),
         full = strip(zf), half = lapply(zh, strip),
         layers = if (q > Lk) NULL else lapply(seq_along(ctx$layers$a), function(k) {
           a <- ctx$layers$a[k]; nb <- ctx$layers$B[k]; pk <- pks[[k]]
           res <- lapply(seq_len(nb), function(j) {
             rows <- pk[(j - 1L) * a + seq_len(a)]
             .set_task_seed(.fseed(ctx, task_seed(bq, "syn_layer_block", r, k + 1L, j), "syn_layer", a, r, j, q))
             run(rows, .draw_folds(ctx$design, y[rows]))
           })
           structure(lapply(res, strip), lctr = if (keepc) aperm(array(vapply(res, function(z) as.vector(z$contrib), numeric(a * LL * MM)), c(a, LL, MM, nb)), c(4L, 1L, 2L, 3L)))
         }))
  }
  reps <- lapply(seq_len(R), one); cross <- if (keepc) .syn_cross(lapply(reps, `[[`, "ctr"), names(ctx$models), names(ctx$metrics))
    lcross <- if (keepc) .syn_cross_layers(reps[seq_len(Lk)], names(ctx$models), names(ctx$metrics))
  for (q in seq_len(R)) { reps[[q]]$ctr <- NULL; for (k in seq_along(reps[[q]]$layers)) attr(reps[[q]]$layers[[k]], "lctr") <- NULL }
  c(list(ok = TRUE), .combine_syn(reps, Lk), list(sigma_ratio_max = d$sigma_ratio_max), if (keepc) list(cross = cross, cross_layers = lcross))
}

## For one synthetic dataset: ctr[[q]] holds run q's held-out contributions on the full dataset and on its two halves
## (each block size x models x metrics). For every block, model and metric, with each run's contributions centered at
## their mean, the mean over pairs of different runs of sum_i u_iq u_iq' / (N (N - 1)), N the block's size: once over
## all the runs (`all`) and once over the first two (`first2`). 3 (full, half 1, half 2) x models x metrics each; NA
## where a contribution of the runs it uses is not finite.
.syn_cross <- function(ctr, mn, tn) {
  R <- length(ctr); L <- length(mn); M <- length(tn); dn <- list(c("full", "half1", "half2"), mn, tn)
  out <- list(all = array(NA_real_, c(3L, L, M), dn), first2 = array(NA_real_, c(3L, L, M), dn))
  for (b in 1:3) for (l in seq_len(L)) for (m in seq_len(M)) {
    E <- vapply(ctr, function(x) x[[b]][, l, m], numeric(dim(ctr[[1]][[b]])[1])); N <- nrow(E)
    if (N < 2L) next
    ## the product of the first two runs needs those two runs only: a later run that is undefined does not remove it
    if (all(is.finite(E[, 1:2]))) { U2 <- sweep(E[, 1:2, drop = FALSE], 2L, colMeans(E[, 1:2, drop = FALSE]), "-"); out$first2[b, l, m] <- sum(U2[, 1L] * U2[, 2L]) / (as.double(N) * (N - 1)) }
    if (!all(is.finite(E))) next
    U <- sweep(E, 2L, colMeans(E), "-")
    out$all[b, l, m] <- (sum(rowSums(U)^2) - sum(U^2)) / (R * (R - 1)) / (as.double(N) * (N - 1))
  }
  out
}

## The same product on the lower-layer blocks of one synthetic dataset, over the runs made on them: reps[[q]]$layers[[k]]
## carries run q's contributions on the layer's blocks as attribute "lctr" (blocks x block size x models x metrics). For
## each layer, blocks x models x metrics; NA where a contribution is not finite. NULL without layers.
.syn_cross_layers <- function(reps, mn, tn) {
  nl <- length(reps[[1]]$layers); if (!nl) return(NULL); R <- length(reps); L <- length(mn); M <- length(tn)
  lapply(seq_len(nl), function(k) {
    C <- lapply(reps, function(x) attr(x$layers[[k]], "lctr")); d <- dim(C[[1]]); nb <- d[1]; N <- d[2]
    out <- array(NA_real_, c(nb, L, M), list(NULL, mn, tn))
    if (R < 2L || N < 2L) return(out)
    for (j in seq_len(nb)) for (l in seq_len(L)) for (m in seq_len(M)) {
      E <- vapply(C, function(a) a[j, , l, m], numeric(N)); if (!all(is.finite(E))) next
      U <- sweep(E, 2L, colMeans(E), "-")
      out[j, l, m] <- (if (R == 2L) sum(U[, 1L] * U[, 2L]) else (sum(rowSums(U)^2) - sum(U^2)) / (R * (R - 1))) / (as.double(N) * (N - 1))
    }
    out
  })
}

## The procedure's run of a synthetic dataset, of each half and of each lower-layer block, from the R runs of each.
.combine_syn <- function(reps, Lk = length(reps)) {
  if (length(reps) == 1L) return(reps[[1]])
  r1 <- reps[[1]]; rl <- reps[seq_len(min(Lk, length(reps)))]            # the runs that were made on the lower-layer blocks
  list(full = .combine_runs(lapply(reps, `[[`, "full")),
       half = lapply(1:2, function(j) .combine_runs(lapply(reps, function(x) x$half[[j]]))),
       layers = lapply(seq_along(r1$layers), function(k) lapply(seq_along(r1$layers[[k]]), function(j) .combine_runs(lapply(rl, function(x) x$layers[[k]][[j]])))))
}

## ---- collecting task output into arrays ---------------------------------------

.run_fields <- c("est", "defined", "s2", "null", "n_null")
.model_fields <- c("n_rank_deficient", "n_not_converged", "n_no_pred", "n_warn")
.rep_fields <- c("est", "s2", "n_null")                 # kept for each of the procedure's R runs on a block

.collect_full <- function(res, R, mn, tn, n) {
  L <- length(mn); M <- length(tn)
  out <- list(est = array(NA_real_, c(R, L, M), list(NULL, mn, tn)), defined = array(FALSE, c(R, L, M), list(NULL, mn, tn)),
              s2 = array(NA_real_, c(R, L, M), list(NULL, mn, tn)), null = array(NA, c(R, L, M), list(NULL, mn, tn)),
              n_null = array(NA_integer_, c(R, L, M), list(NULL, mn, tn)), contrib = array(NA_real_, c(R, n, L, M), list(NULL, NULL, mn, tn)))
  for (f in .model_fields) out[[f]] <- matrix(NA_integer_, R, L, dimnames = list(NULL, mn))
  for (r in seq_len(R)) {
    x <- res[[r]]
    for (f in .run_fields) out[[f]][r, , ] <- x[[f]]
    for (f in .model_fields) out[[f]][r, ] <- x[[f]]
    out$contrib[r, , , ] <- x$contrib
  }
  out
}

## Sweeps at every layer. For each layer: per sweep and block the run's
## estimates, flags and counts; per observation the count, sum and sum of
## squares of its held-out contributions over the runs that contained it; and,
## for the first keep_first sweeps of the top layer, every run's contributions.
.collect_sweeps <- function(res, tasks, ctx, keep_first) {
  mn <- names(ctx$models); tn <- names(ctx$metrics); L <- length(mn); M <- length(tn); n <- ctx$n
  ks <- vapply(tasks, `[[`, 1L, "k")
  lapply(seq_along(ctx$blocks), function(k) {
    idx <- which(ks == k); S <- length(idx); nb <- ctx$nblocks[k]; a <- ctx$blocks[k]
    nk <- if (k == 1L) min(keep_first, S) else 0L
    sidx <- vapply(tasks[idx], `[[`, 1L, "s")
    z <- .collect_sweeps_cpp(res[idx], as.integer(sidx), as.integer(S), as.integer(nb), as.integer(L), as.integer(M), as.integer(n), as.integer(nk), as.integer(a))
    d4 <- list(NULL, NULL, mn, tn); d3 <- list(NULL, mn, tn)
    o <- list(block_size = a, blocks = nb, sweeps = S)
    for (f in .run_fields) o[[f]] <- array(z[[f]], c(S, nb, L, M), d4)
    for (f in c("obs_count", "obs_sum", "obs_sumsq")) o[[f]] <- array(z[[f]], c(n, L, M), d3)
    for (f in .model_fields) o[[f]] <- array(z[[f]], c(S, nb, L), list(NULL, NULL, mn))
    R <- if (k == 1L) ctx$Lr else ctx$Lk; Rk <- min(R, .KEEP_RUNS)                                  # each of the aux_runs runs on each block
    if (nk && (R == 1L || R > Rk)) o$contrib <- array(z$contrib, c(nk, nb, a, L, M), list(NULL, NULL, NULL, mn, tn))
    if (R > 1L) for (f in .rep_fields) {
      A <- array(if (f == "n_null") NA_integer_ else NA_real_, c(S, nb, L, M, R), list(NULL, NULL, mn, tn, NULL))
      for (t in seq_along(idx)) for (j in seq_len(nb)) A[sidx[t], j, , , ] <- res[[idx[t]]][[j]]$rep[[f]]
      o[[paste0(f, "_runs")]] <- A
    }
    if (nk && R > 1L) {                                                    # the first runs' contributions, run by run
      Cr <- array(NA_real_, c(Rk, nk, nb, a, L, M), list(NULL, NULL, NULL, NULL, mn, tn))
      for (t in seq_along(idx)) if (sidx[t] <= nk) for (j in seq_len(nb)) for (q in seq_len(Rk)) Cr[q, sidx[t], j, , , ] <- res[[idx[t]]][[j]]$rep$contrib[[q]]
      o$run_contrib <- Cr
    }
    if (nk && R > Rk) {                                                    # the later runs' contributions, summed per observation
      rest <- stats::setNames(lapply(.REST_FIELDS, function(f) array(if (startsWith(f, "count")) 0L else 0, c(n, L, M), list(NULL, mn, tn))), .REST_FIELDS)
      for (t in seq_along(idx)) for (j in seq_len(nb)) { b <- res[[idx[t]]][[j]]
        for (f in .REST_FIELDS) rest[[f]][b$rows, , ] <- as.vector(rest[[f]][b$rows, , , drop = FALSE]) + as.vector(b$rep$rest[[f]]) }
      o$obs_rest <- rest
    }
    o
  })
}

.collect_syn <- function(syn, RQ, mn, tn, nlay, R = 1L, Rl = R) {
  L <- length(mn); M <- length(tn)
  nbl <- vapply(seq_len(nlay), function(k) max(0L, vapply(syn, function(z) if (isTRUE(z$ok)) length(z$layers[[k]]) else 0L, 0L)), 0L)
  z <- .collect_syn_cpp(syn, as.integer(RQ), as.integer(L), as.integer(M), as.integer(nbl))
  d3 <- list(NULL, mn, tn); d4 <- list(NULL, NULL, mn, tn)
  o <- list(ok = z$ok,
            full_est = array(z$full_est, c(RQ, L, M), d3), half_est = array(z$half_est, c(RQ, 2L, L, M), d4),
            full_s2 = array(z$full_s2, c(RQ, L, M), d3), half_s2 = array(z$half_s2, c(RQ, 2L, L, M), d4),
            full_null = array(z$full_null, c(RQ, L, M), d3), half_null = array(z$half_null, c(RQ, 2L, L, M), d4),
            full_n_null = array(z$full_n_null, c(RQ, L, M), d3), half_n_null = array(z$half_n_null, c(RQ, 2L, L, M), d4),
            sigma_ratio_max = z$sigma_ratio_max,
            layers = lapply(seq_len(nlay), function(k) list(est = array(z$layers[[k]]$est, c(RQ, nbl[k], L, M), d4),
                                                           null = array(z$layers[[k]]$null, c(RQ, nbl[k], L, M), d4))))
  if (R > 1L) {                                                           # each of the procedure's R runs: full run and halves
    for (f in c("est", "n_null")) {
      na <- if (f == "n_null") NA_integer_ else NA_real_
      Fr <- array(na, c(RQ, L, M, R), list(NULL, mn, tn, NULL)); Hr <- array(na, c(RQ, 2L, L, M, R), list(NULL, NULL, mn, tn, NULL))
      for (r in seq_len(RQ)) { x <- syn[[r]]; if (!isTRUE(x$ok)) next
        Fr[r, , , ] <- x$full$rep[[f]]; for (j in 1:2) Hr[r, j, , , ] <- x$half[[j]]$rep[[f]] }
      o[[paste0("full_", f, "_runs")]] <- Fr; o[[paste0("half_", f, "_runs")]] <- Hr
    }
    ## and each run's estimate on the lower-layer blocks, for depth beyond 2 from fewer runs than R on each block
    for (k in seq_len(nlay)) if (nbl[k] > 0L && Rl > 1L) {
      Er <- array(NA_real_, c(RQ, nbl[k], L, M, Rl), list(NULL, NULL, mn, tn, NULL))
      for (r in seq_len(RQ)) { x <- syn[[r]]; if (!isTRUE(x$ok)) next
        for (j in seq_along(x$layers[[k]])) Er[r, j, , , ] <- x$layers[[k]][[j]]$rep$est }
      o$layers[[k]]$est_runs <- Er
    }
  }
  ## options(cvvar.syn_cross = TRUE): the cross-run products of contributions (.syn_cross()), over all runs and the first two
  if (any(vapply(syn, function(x) !is.null(x$cross), TRUE))) for (v in c("all", "first2")) {
    Fc <- array(NA_real_, c(RQ, L, M), d3); Hc <- array(NA_real_, c(RQ, 2L, L, M), d4)
    for (r in seq_len(RQ)) { x <- syn[[r]]; if (!isTRUE(x$ok) || is.null(x$cross)) next
      Fc[r, , ] <- x$cross[[v]][1L, , ]; Hc[r, 1L, , ] <- x$cross[[v]][2L, , ]; Hc[r, 2L, , ] <- x$cross[[v]][3L, , ] }
    o[[paste0("full_cross_", v)]] <- Fc; o[[paste0("half_cross_", v)]] <- Hc
  }
  ## and on the lower-layer blocks, over the runs made on them
  if (any(vapply(syn, function(x) !is.null(x$cross_layers), TRUE))) for (k in seq_len(nlay)) if (nbl[k] > 0L) {
    Lc <- array(NA_real_, c(RQ, nbl[k], L, M), d4)
    for (r in seq_len(RQ)) { x <- syn[[r]]; if (!isTRUE(x$ok) || is.null(x$cross_layers)) next; Lc[r, , , ] <- x$cross_layers[[k]] }
    o$layers[[k]]$cross <- Lc
  }
  o
}

#' One run of the CV procedure
#'
#' Runs every model on the same partition and computes every metric on its own
#' from the same held-out predictions, with the model's random numbers held
#' fixed. Useful for the true variance in a simulation.
#'
#' @inheritParams haven_runs
#' @param folds Fold labels, or `NULL` to draw them from `seed`.
#' @param contrib Keep every observation's held-out contributions.
#' @return A list: `est`, `defined`, `s2`, `null` and `n_null` (models x
#'   metrics), fold counts per model, and `contrib` if requested.
#' @export
cv_run <- function(models, x, y, design, metric, folds = NULL, seed = NULL, model_seed, contrib = FALSE) {
  if (inherits(models, "cv_model")) models <- list(models)
  X <- if (is.matrix(x)) as.data.frame(x, stringsAsFactors = FALSE) else x
  oc <- .make_outcome(y); metrics <- .as_metrics(metric, oc$type)
  restore <- .save_rng(); on.exit(restore(), add = TRUE)
  if (is.null(folds)) { if (is.null(seed)) stop("Give `folds` or `seed`.", call. = FALSE); .set_task_seed(seed); folds <- .draw_folds(design, oc$y01) }
  .cv_run(lapply(models, function(m) m$prepare(X)), oc$y01, as.integer(folds), models, metrics, as.integer(model_seed),
          oc$type == "binary", contrib = contrib, loo = design$type == "loo")
}
