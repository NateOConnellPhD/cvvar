## =================================================================================================
## Jobs of the simulations of the HAVEN paper (O'Connell and Speiser, 2026, Efficient estimation of cross-validation variance):
## the truth stage, one dataset, and the queue that runs them.
## Every number comes from exported functions of cvvar; this file only organizes the runs and the files.
## =================================================================================================

SIM_MODEL_SEED <- 20261208L       # the seed every model fit starts from, for the whole analysis
SIM_TRUTH_BATCH <- 25L

sim_design <- function(cell) if (cell$K >= cell$n) cvvar::cv_design_loo() else cvvar::cv_design(cell$K, stratified = cell$fold_rule == "stratified")
sim_half <- function(cell) if (cell$K >= cell$n) cell$n %/% 2L else as.integer(cell$K * (cell$n %/% (2L * cell$K)))
sim_metrics <- function(part) if (part == "binary") c("brier", "logloss", "auc") else c("mse", "mae", "r2")
## The working model of every haven() call: wm_haven(), or the one set with options(cvvar.sim_wm = ...) before sourcing
## a driver, e.g. options(cvvar.sim_wm = cvvar::wm_haven(expand = TRUE)). Its name is kept in every dataset file.
sim_wm <- function() { w <- getOption("cvvar.sim_wm"); if (is.null(w)) cvvar::wm_haven() else w }

## ---- the procedure of each model, and which models get direct HAVEN -------------------------------
## The reported estimate of a model is the mean of R0 runs of K-fold CV (one run under leave-one-out):
##   R0 = 20 runs, except R0_large = 10 at n >= R0_large_n = 500 for the models not in R0_keep ("cart": the tree
##   reports 20 runs at every n, since its split noise does not shrink with n).
## Two-repetition HAVEN (aux_runs = 2: two runs on each half and synthetic dataset) is evaluated for every model in
## every cell. Direct HAVEN (aux_runs = R0: the whole procedure on each half and synthetic dataset) is evaluated as
## well for the models in direct_always at every n, and for the other models when n < direct_below_n. Where both are
## evaluated they share every fit: the R0 runs are made once and the two-run estimate is scored from the first two.
## Where only the two-run estimate is evaluated, two runs are made.
## Change any of these with options(cvvar.sim_design = list(direct_below_n = 500L)), before sourcing the driver.
SIM_DESIGN_DEFAULTS <- list(R0 = 20L, R0_large = 10L, R0_large_n = 500L, R0_keep = "cart",
                            direct_always = c("glm", "lm", "knn", "cart"), direct_below_n = 250L)
sim_design_settings <- function() utils::modifyList(SIM_DESIGN_DEFAULTS, as.list(getOption("cvvar.sim_design")))
sim_R0 <- function(cell, model, st = sim_design_settings()) {
  if (cell$K >= cell$n) return(1L)
  as.integer(if (cell$n >= st$R0_large_n && !(model %in% st$R0_keep)) st$R0_large else st$R0)
}
sim_direct <- function(cell, model, st = sim_design_settings()) cell$K < cell$n && (model %in% st$direct_always || cell$n < st$direct_below_n)
sim_aux_runs <- function(cell, model, st = sim_design_settings()) { R0 <- sim_R0(cell, model, st); if (sim_direct(cell, model, st)) R0 else min(2L, R0) }
## The cell's models grouped by procedure and number of runs on each half: one haven() call per group.
sim_groups <- function(cell, st = sim_design_settings()) {
  R0 <- vapply(cell$models, function(m) sim_R0(cell, m, st), 1L); ax <- vapply(cell$models, function(m) sim_aux_runs(cell, m, st), 1L)
  key <- paste0("R", R0, "_L", ax)
  lapply(split(seq_along(cell$models), factor(key, unique(key))), function(i) list(models = cell$models[i], R0 = R0[i[1]], aux_runs = ax[i[1]]))
}

## The models of a cell as cv_models, built from fits on a template dataset. The cv_model is the procedure, so
## it does not depend on which dataset it was built from.
## The template is drawn at a size at least 1000, where every model's fit exists.
sim_cell_models <- function(cell, models = cell$models) {
  do.call(RNGkind, as.list(SIM_RNG_KIND)); set.seed(1L); d <- sim_gen_data(cell, n = max(cell$n, 1000L)); df <- sim_frame(d, cell$part)
  fits <- sim_fit_models(df, cell$part, models)
  stats::setNames(lapply(names(fits), function(nm) cvvar::as_cv_model(sim_as_model(fits[[nm]], df, nm), df, name = nm)), names(fits))
}

## ---- truth stage --------------------------------------------------------------------------------
## The CV procedure is R0 runs of K-fold CV, reported as their mean, and HAVEN runs that procedure at every size. By the
## identity of O'Connell and Speiser (2026) the variance of the procedure at size N is V_N - (1 - 1 / R0) N_N, with V_N
## the variance of one run and N_N the split noise of one run, so the truth needs both at every size HAVEN uses.
## V_n: the variance of one run over truth datasets at n, one run each; the target is its mean.
## V_h: the same at the half.
## N_n, N_h (and N at each lower-layer size): over M_noise further datasets of that size, half the squared difference
## of two runs with independent partitions.
## V_{n,R0} = V_n - (1 - 1 / R0) N_n is the variance HAVEN estimates; V_{h,R0} the same at the half; the true ratio is
## kappa(P) = V_{n,R0} / V_{h,R0}. R0 is each model's own (sim_R0()), so the truth file holds it by model, and V_n and
## N_n are kept, so the variance of the procedure with any other number of runs follows from the same file.
## Product population: V_n and V_h from Mx covariate samples with Ry outcome vectors each (nested truth).
sim_truth_tasks <- function(cell) {
  ## 25 replicates a task; 40 tasks per quantity when there are 10,000 or more (the depth study), since a replicate there
  ## takes milliseconds. Each replicate has its own seed, so the batches do not change the truth.
  batches <- function(what, M) { bs <- if (M >= 10000L) as.integer(ceiling(M / 40)) else SIM_TRUTH_BATCH; st <- seq.int(1L, M, by = bs)
    lapply(st, function(a) list(type = "truth", key = cell$key, what = what, first = a, last = min(a + bs - 1L, M))) }
  kf <- cell$K < cell$n                                                        # K-fold: partitions vary, so there is split noise
  extra <- unlist(lapply(cell$truth_sizes, function(N) c(batches(paste0("Vsize", N), cell$Mtruth), if (kf) batches(paste0("noiseSize", N), cell$M_noise))),
                  recursive = FALSE)                                                                                       # lower layers (depth)
  noise <- if (kf) c(batches("noise", cell$M_noise), batches("noise_h", cell$M_noise))
  if (cell$truth_kind == "nested") c(batches("nested_n", cell$Mx), batches("nested_h", cell$Mx), noise, extra)
  else c(batches("Vn", cell$Mtruth), batches("Vh", cell$Mtruth), noise, extra)
}
sim_truth_file <- function(dir, key) file.path(dir, "truth", paste0(key, ".rds"))
sim_truth_batch_file <- function(dir, t) file.path(dir, "truth_batches", sprintf("%s__%s__%04d_%04d.rds", t$key, t$what, t$first, t$last))

## fold labels of a truth run: the fixed assignment, or stratified folds drawn from the
## generator's state after the data, or leave-one-out
sim_truth_folds <- function(cell, y, N) {
  if (cell$K >= N) return(seq_len(N))
  if (cell$fold_rule == "fixed") return(sim_fixed_folds(N, cell$K))
  if (cell$fold_rule == "random") return(sample(rep(seq_len(cell$K), length.out = N)))
  f <- integer(N); for (cl in unique(y)) { ii <- which(y == cl); f[ii] <- suppressWarnings(sample(rep(sample(seq_len(cell$K)), length.out = length(ii)))) }; f
}

sim_truth_batch <- function(cell, t) {
  do.call(RNGkind, as.list(SIM_RNG_KIND))
  models <- sim_cell_models(cell); design <- sim_design(cell); mt <- sim_metrics(cell$part); ts <- as.double(sim_truth_seed(cell))
  N_of <- function(what) if (what %in% c("Vh", "nested_h")) sim_half(cell) else cell$n
  run <- function(df, folds = NULL, seed = NULL) cvvar::cv_run(models, df[, setdiff(names(df), "y"), drop = FALSE], df$y, design, mt, folds = folds,
                                                                 seed = seed, model_seed = SIM_MODEL_SEED)$est
  ids <- seq.int(t$first, t$last)
  out <- lapply(ids, function(a) {
    if (t$what %in% c("Vn", "Vh") || startsWith(t$what, "Vsize")) {
      N <- if (startsWith(t$what, "Vsize")) as.integer(sub("Vsize", "", t$what, fixed = TRUE)) else N_of(t$what)
      off <- if (t$what == "Vh") 100000 else if (startsWith(t$what, "Vsize")) 300000 + 100000 * match(N, cell$truth_sizes) else 0
      set.seed(sim_safe_seed(ts + 104729 * (a + off))); d <- sim_gen_data(cell, n = N); f <- sim_truth_folds(cell, d$y, N)
      run(sim_frame(d, cell$part), folds = f)
    } else if (t$what == "noise") {
      s0 <- ts + 104729 * (a + 200000); set.seed(sim_safe_seed(s0)); df <- sim_frame(sim_gen_data(cell), cell$part)
      r1 <- run(df, seed = sim_safe_seed(s0 + 1)); r2 <- run(df, seed = sim_safe_seed(s0 + 2)); (r1 - r2)^2 / 2
    } else if (t$what == "noise_h" || startsWith(t$what, "noiseSize")) {                       # the split noise at the half and at lower-layer sizes
      N <- if (t$what == "noise_h") sim_half(cell) else as.integer(sub("noiseSize", "", t$what, fixed = TRUE))
      off <- if (t$what == "noise_h") 5000000 else 6000000 + 100000 * match(N, cell$truth_sizes)
      s0 <- ts + 104729 * (a + off); set.seed(sim_safe_seed(s0)); df <- sim_frame(sim_gen_data(cell, n = N), cell$part)
      r1 <- run(df, seed = sim_safe_seed(s0 + 1)); r2 <- run(df, seed = sim_safe_seed(s0 + 2)); (r1 - r2)^2 / 2
    } else {                                                                                   # nested: one covariate sample, Ry outcome vectors
      N <- N_of(t$what); off <- if (t$what == "nested_h") 100000 else 0
      set.seed(sim_safe_seed(ts + 104729 * (a + off))); X <- sim_make_X(N, cell$xlaw, cell$p_noise); f <- sim_truth_folds(list(K = cell$K, fold_rule = "fixed", n = cell$n), NULL, N)
      if (cell$part == "binary") p <- sim_clamp_prob(sim_p_from_X(cell$dgm, X), eps = 1e-8) else { m <- sim_m_from_X(cell$dgm, X); s <- sim_sigma_from_X(cell$dgm, X) }
      R <- lapply(seq_len(cell$Ry), function(r) {
        y <- if (cell$part == "binary") sim_draw_y(p, max_tries = 1000L) else m + s * sim_draw_eps(N, cell$elaw, X)
        if (is.null(y)) stop("The true law could not produce enough of each class.")
        run(sim_frame(list(X = X, y = y), cell$part), folds = f) })
      simplify2array(R)
    }
  })
  list(task = t, values = out)
}

## Aggregate a cell's truth batches into its truth file.
sim_truth_aggregate <- function(cell, dir) {
  tasks <- sim_truth_tasks(cell); files <- vapply(tasks, function(t) sim_truth_batch_file(dir, t), "")
  if (!all(file.exists(files))) return(NULL)
  B <- lapply(files, readRDS); what <- vapply(B, function(b) b$task$what, "")
  stack <- function(w) do.call(c, lapply(B[what == w], `[[`, "values"))
  arr <- function(v) simplify2array(v)                                         # models x metrics x datasets
  vr <- function(A) apply(A, c(1, 2), stats::var, na.rm = TRUE); mn <- function(A) apply(A, c(1, 2), mean, na.rm = TRUE)
  nested <- function(v) {                                                      # v: list of models x metrics x Ry arrays
    A <- simplify2array(v); mx <- apply(A, c(1, 2, 4), mean, na.rm = TRUE); vx <- apply(A, c(1, 2, 4), stats::var, na.rm = TRUE)
    EV <- apply(vx, c(1, 2), mean, na.rm = TRUE); Q <- apply(mx, c(1, 2), stats::var, na.rm = TRUE) - EV / cell$Ry
    list(V = EV + Q, mean = apply(A, c(1, 2), mean, na.rm = TRUE), EV = EV, Q = Q)
  }
  if (cell$truth_kind == "nested") { tn <- nested(stack("nested_n")); th <- nested(stack("nested_h")); Vn <- tn$V; Vh <- th$V; target <- tn$mean }
  else { An <- arr(stack("Vn")); Ah <- arr(stack("Vh")); Vn <- vr(An); Vh <- vr(Ah); target <- mn(An) }
  kf <- cell$K < cell$n
  Nn <- if (kf) mn(arr(stack("noise"))) else Vn * 0
  Nh <- if (kf) mn(arr(stack("noise_h"))) else Vh * 0
  R0 <- vapply(rownames(Vn), function(m) sim_R0(cell, m), 1L); f0 <- 1 - 1 / R0     # by model (a row of every matrix below)
  V_at <- lapply(cell$truth_sizes, function(N) vr(arr(stack(paste0("Vsize", N))))); names(V_at) <- as.character(cell$truth_sizes)
  N_at <- lapply(cell$truth_sizes, function(N) if (kf) mn(arr(stack(paste0("noiseSize", N)))) else V_at[[as.character(N)]] * 0); names(N_at) <- names(V_at)
  V_at_R0 <- lapply(names(V_at), function(N) V_at[[N]] - f0 * N_at[[N]]); names(V_at_R0) <- names(V_at)
  ## V_nR0, V_hR0, V_at_R0: the variance of the procedure (the mean of R0 runs) at n, at the half and at the lower-layer
  ## sizes; kappa_P: the procedure's ratio, which HAVEN's working model estimates; kappa_one_run: that of a single run.
  tr <- list(key = cell$key, cell = cell, V_n = Vn, V_h = Vh, V_at = V_at, N_n = Nn, N_h = Nh, N_at = N_at, R0 = R0,
             V_nR0 = Vn - f0 * Nn, V_hR0 = Vh - f0 * Nh, V_at_R0 = V_at_R0, target = target,
             kappa_P = (Vn - f0 * Nn) / (Vh - f0 * Nh), kappa_one_run = Vn / Vh, model_seed = SIM_MODEL_SEED, version = as.character(utils::packageVersion("cvvar")))
  dir.create(file.path(dir, "truth"), showWarnings = FALSE, recursive = TRUE)
  sim_put(tr, sim_truth_file(dir, cell$key)); tr
}

## ---- one dataset --------------------------------------------------------------------------------
sim_dataset_file <- function(dir, key, index) file.path(dir, "datasets", sprintf("%s__i%03d.rds", key, index))

## Fit the cell's models to dataset `index` as a user would, then call haven() on the fits, one call for each group of
## models with the same procedure (R0 runs of K-fold CV) and the same number of runs on each half and synthetic
## dataset (sim_groups()). A group evaluated by direct HAVEN makes all R0 runs on every half and synthetic dataset and
## is scored twice from those fits: with all R0 runs (direct HAVEN) and with the first two (two-repetition HAVEN). A
## group evaluated by two-repetition HAVEN alone makes two runs. The groups share the dataset's half-sample splits,
## synthetic datasets and working model (fitted once). The stored file holds, for each group, the raw runs (every
## run's estimate and null-fold count on the data, on each half and on each synthetic dataset and its halves; every
## observation's contributions on each half for the first two runs, run by run, and for the later runs as
## per-observation sums over null runs and over the others), the scored lines, and the versions that made them.
sim_run_dataset <- function(cell, index, dir, B = 100L, RQ = 50L, layers = NULL, S = NULL, check = FALSE, versions = NULL) {
  f <- sim_dataset_file(dir, cell$key, index); if (file.exists(f)) return(TRUE)
  t0 <- proc.time()[["elapsed"]]
  ds <- sim_dataset(cell, index)
  fits <- sim_fit_models(ds$df, cell$part, cell$models, quiet = TRUE)
  ## A model whose fit to this dataset fails (e.g. the lasso's inner folds with a single case) is still a procedure HAVEN
  ## evaluates: it is passed as the cv_model of the same call built on a template dataset, and its failed fits on training
  ## sets leave those runs undefined.
  failed <- names(fits)[vapply(fits, inherits, TRUE, "sim_failed_fit")]
  if (length(failed)) { tm <- sim_cell_models(cell, failed); for (m in failed) fits[[m]] <- tm[[m]] }
  fits <- stats::setNames(lapply(names(fits), function(nm) sim_as_model(fits[[nm]], ds$df, nm)), names(fits))
  wm <- NULL
  groups <- lapply(sim_groups(cell), function(g) {
    tg <- proc.time()[["elapsed"]]
    hv <- cvvar::haven(fits[g$models], ds$df, design = sim_design(cell), R = g$R0, aux_runs = g$aux_runs, metric = sim_metrics(cell$part), B = B, RQ = RQ,
                       wm = sim_wm(), seed = ds$seed, model_seed = SIM_MODEL_SEED, partitions = if (is.null(ds$folds)) NULL else list(ds$folds),
                       fold_seed = sim_fold_seed(cell), layers = layers, S = S, check = check, keep_runs = TRUE, outcome = "y", keep_first = B,
                       working_model = wm)
    if (is.null(wm)) wm <<- hv$runs$working_model                              # fitted by the first group, used by the others
    ## the two-run estimate from the first two of the R0 runs of a direct group
    two <- if (g$aux_runs > 2L) cvvar::haven_score(hv$runs, aux_runs = 2L) else NULL
    ## versions scored at other budgets from the same runs (depth study, second layer), in the job that made the runs
    scored <- lapply(versions, function(v) do.call(cvvar::haven_score, c(list(runs = hv$runs), v)))
    list(models = g$models, R0 = g$R0, aux_runs = g$aux_runs, haven = hv, two_run = two, versions = scored, minutes = (proc.time()[["elapsed"]] - tg) / 60)
  })
  for (g in names(groups)) {
    groups[[g]]$haven$runs$working_model$xgen$X <- NULL; groups[[g]]$haven$runs$working_model$xgen$D <- NULL   # regenerated from the dataset's seed
    ## a direct group's contributions averaged over all its runs are kept sweep by sweep (sweeps[[1]][["contrib"]]):
    ## an interval's sampling term computed from the observations' contributions needs them for the direct estimate
  }
  pkg <- utils::packageDescription("cvvar")
  rg <- if (requireNamespace("ranger", quietly = TRUE)) utils::packageDescription("ranger") else list(Version = NA_character_)
  rf <- if (requireNamespace("rangerfast", quietly = TRUE)) utils::packageDescription("rangerfast") else list(Version = NA_character_)
  sim_put(list(key = cell$key, index = index, cell = cell, groups = groups, design = sim_design_settings(), B = B, RQ = RQ,
               minutes = (proc.time()[["elapsed"]] - t0) / 60, full_data_fit_failed = failed, wm = sim_wm()$name,
               cvvar_version = pkg$Version, cvvar_commit = cvvar:::.cvvar_commit(pkg),
               ranger_version = rg$Version, ranger_commit = if (is.null(rg$RemoteSha)) NA_character_ else rg$RemoteSha,
               rangerfast_version = rf$Version, rangerfast_commit = if (is.null(rf$RemoteSha)) NA_character_ else rf$RemoteSha,
               rpart_version = if (requireNamespace("rpart", quietly = TRUE)) as.character(utils::packageVersion("rpart")) else NA_character_,
               rpart_code = sim_rpart_code(), created = format(Sys.time())), f)
  TRUE
}

## How CART refits grow their trees in this session, for the record in every dataset file: "cvvar" (cvvar's own rpart
## code, after it reproduced the installed rpart on generated data at first use) or "rpart" (the installed rpart's
## routine), for the anova and class methods. The trees are the installed rpart's either way.
sim_rpart_code <- function() {
  if (!requireNamespace("rpart", quietly = TRUE)) return(c(anova = NA_character_, class = NA_character_))
  st <- cvvar:::.rpart_own_state_cpp()
  stats::setNames(ifelse(st > 0L & !isFALSE(getOption("cvvar.rpart_own")), "cvvar", "rpart"), names(st))
}
sim_put <- function(obj, f) { dir.create(dirname(f), showWarnings = FALSE, recursive = TRUE); tmp <- paste0(f, ".tmp", Sys.getpid()); saveRDS(obj, tmp); file.rename(tmp, f) }

## Workers: forked copies of this R session on Mac and Linux (inside RStudio too), separate R sessions on Windows.
## sim_plan() first shuts down any workers an earlier run left in this R session, then loads the packages the
## models use, once, so that the forked copies do not load them in every task. sim_stop_workers() returns to
## plan(sequential) and ends every forked worker that is still running (one in the middle of a task when the run
## was stopped). The drivers call it when the queue is done and when the run is stopped or fails.
sim_plan <- function(workers) {
  sim_stop_workers()
  for (p in c("ranger", "rangerfast", "glmnet", "rpart", "Matrix")) suppressMessages(requireNamespace(p, quietly = TRUE))
  sim_rpart_code()                                         # the comparison with the installed rpart, made once, before the workers are forked
  if (.Platform$OS.type == "unix") { options(future.fork.enable = TRUE); future::plan(future::multicore, workers = workers) }
  else future::plan(future::multisession, workers = workers)
  invisible(workers)
}
sim_stop_workers <- function() {
  future::plan(future::sequential)
  if (.Platform$OS.type != "unix") return(invisible(0L))
  kids <- tryCatch(get("children", envir = asNamespace("parallel"))(), error = function(e) list())
  pids <- unlist(lapply(kids, function(k) k$pid))
  alive <- function(p) isTRUE(tryCatch(tools::pskill(p, 0L), error = function(e) FALSE))
  if (length(pids)) suppressWarnings({
    for (p in pids) if (alive(p)) tools::pskill(p, tools::SIGTERM)
    Sys.sleep(1); for (p in pids) if (alive(p)) tools::pskill(p, tools::SIGKILL)
    try(parallel::mccollect(kids, wait = FALSE), silent = TRUE)                # the ended workers are cleared from R's list of forked processes
    ## and from future's list of running forked tasks, where that list exists under this name (it is internal to
    ## future; if it is not there, nothing is done and a later task may warn that a child no longer exists)
    tryCatch({ ns <- asNamespace("future"); ns$FutureRegistry(sprintf("multicore-%s", ns$session_uuid()), action = "reset") }, error = function(e) NULL)
  })
  invisible(length(pids))
}

## ---- the queue ----------------------------------------------------------------------------------
## One future per task, at most `workers` at a time. A line is printed when each task finishes and a status line
## every `heartbeat` minutes when none has. Three failures before any success stop the run. A task that fails is
## not saved; running the driver again retries it.
sim_execute <- function(task, cells, dir, opts) {
  for (v in c("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")) do.call(Sys.setenv, stats::setNames(list("1"), v))
  op <- options(cvvar.worker = TRUE, cvvar.sim_design = opts$design); on.exit(options(op))     # one thread per model fit (ranger), as in cvvar's own workers; the design as the driver set it
  if (!is.null(opts$syn_cross)) { oc <- options(cvvar.syn_cross = opts$syn_cross); on.exit(options(oc), add = TRUE) }   # keep the synthetic cross-run products (haven_runs())
  if (!is.null(opts$wm)) { ow <- options(cvvar.sim_wm = opts$wm); on.exit(options(ow), add = TRUE) }   # the working model as the driver set it (workers that are separate sessions do not have the driver's options)

  src <- system.file("simulations", package = "cvvar")
  for (f in c("populations.R", "models.R", "jobs.R")) sys.source(file.path(src, f), envir = environment())
  cell <- cells[[task$key]]
  if (task$type == "truth") { f <- sim_truth_batch_file(dir, task); if (file.exists(f)) return(TRUE); sim_put(sim_truth_batch(cell, task), f); return(TRUE) }
  pick <- function(v) if (is.list(v)) v[[task$key]] else v
  sim_run_dataset(cell, task$index, dir, B = pick(opts$B), RQ = pick(opts$RQ), layers = opts$layers[[task$key]], S = opts$S[[task$key]],
                  check = isTRUE(opts$check), versions = opts$versions[[task$key]])
}

sim_dispatch <- function(queue, cells, dir, opts, workers, heartbeat = 5) {
  run <- list(); done <- 0L; bad <- character(0); t0 <- Sys.time(); last <- Sys.time(); n_todo <- length(queue)
  id <- function(j) if (j$type == "truth") sprintf("%s truth %s %d-%d", j$key, j$what, j$first, j$last) else sprintf("%s #%03d", j$key, j$index)
  stamp <- function() format(Sys.time(), "%m-%d %H:%M:%S")
  while (length(queue) || length(run)) {
    while (length(queue) && length(run) < workers) {
      j <- queue[[1]]; queue <- queue[-1]
      run[[id(j)]] <- future::future(tryCatch(sim_execute(task, cells, dir, opts), error = function(e) paste0(id, ": ", conditionMessage(e))),
                                     seed = NULL, packages = "cvvar",
                                     globals = list(sim_execute = sim_execute, task = j, cells = cells, dir = dir, opts = opts, id = id(j)))
    }
    fin <- names(run)[vapply(run, function(x) tryCatch(future::resolved(x), error = function(e) TRUE), TRUE)]
    for (f in fin) {
      st <- tryCatch(future::value(run[[f]]), error = function(e) paste0(f, ": ", conditionMessage(e))); run[[f]] <- NULL; done <- done + 1L
      if (isTRUE(st)) cat(sprintf("  [%s] finished %s (%d of %d; %s)\n", stamp(), f, done, n_todo, format(round(Sys.time() - t0, 1))))
      else { bad <- c(bad, as.character(st)[1]); cat(sprintf("  [%s] FAILED %s\n", stamp(), as.character(st)[1])) }
      utils::flush.console(); last <- Sys.time()
      if (length(bad) >= 3L && done == length(bad)) stop("The first three tasks failed. First error: ", bad[1], call. = FALSE)
    }
    if (!length(fin)) {
      if (as.numeric(difftime(Sys.time(), last, units = "mins")) >= heartbeat) {
        cat(sprintf("  [%s] running %d, waiting %d, finished %d of %d\n", stamp(), length(run), length(queue), done, n_todo)); utils::flush.console(); last <- Sys.time() }
      Sys.sleep(1)
    }
  }
  bad
}

## The simulations fit their forests with ranger and refit them with rangerfast (github.com/NateOConnellPhD/ranger,
## branch rangerfast), which grows the forests of the ranger version it reproduces, bit for bit, faster. Every dataset
## file records the ranger and rangerfast versions and rangerfast's commit. Stop here unless rangerfast is installed and
## reproduces the installed ranger.
sim_check_ranger <- function() {
  if (isTRUE(getOption("cvvar.sim_any_ranger"))) return(invisible(TRUE))
  rg <- tryCatch(as.character(utils::packageVersion("ranger")), error = function(e) "none")
  rf <- suppressWarnings(utils::packageDescription("rangerfast"))
  rep <- if (is.list(rf)) rf[["Config/rangerfast/reproduces"]] else NULL
  if (is.null(rep) || !identical(rg, rep))
    stop("The simulations refit their forests with rangerfast, which grows the forests of ranger ", if (is.null(rep)) "0.18.0" else rep,
         ". Install both with\n  install.packages(\"ranger\")\n  remotes::install_github(\"NateOConnellPhD/ranger@rangerfast\")\n",
         "then restart R. Installed now: ranger ", rg, ", rangerfast ", if (is.list(rf)) rf$Version else "none", call. = FALSE)
  invisible(TRUE)
}
sim_check_ranger()
