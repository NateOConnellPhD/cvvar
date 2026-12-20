## =================================================================================================
## Simulations of the HAVEN paper (O'Connell and Speiser, 2026, Efficient estimation of cross-validation variance):
## the main grid, the cells outside it, their truth, and the tables of the simulation section.
##
## Run in RStudio: Session > Restart R, then
##     source(system.file("simulations", "main_grid.R", package = "cvvar"))
## It is resumable: finished truth batches and datasets are skipped, so running it again continues where it stopped.
## A line prints when each task finishes, and a status line every 5 minutes otherwise.
##
## What it runs, for each grid (binary, continuous), through the cvvar package only:
##   - truth of every cell: V_n and V_h of one run, the split noise N_n and N_h, the target, and the variance of each
##     model's procedure (the mean of its R0 runs) at n and at the half
##   - HAVEN on datasets 1 to 100 of the 44 grid cells and 1 to 50 of the cells outside the grid (complexity gap,
##     leave-one-out, lasso at n = 1000 with 1200 noise columns), each model fit to the dataset as a user fits it and
##     passed to haven() with B = 100 half-sample splits and R_Q = 50 synthetic datasets.
##   The procedure of a model is R0 runs of 5-fold CV reported as their mean: 20 runs, except 10 at n >= 500 for every
##   model but the tree (which reports 20 at every n). Two-repetition HAVEN (two runs on each half and synthetic
##   dataset) is evaluated for every model in every cell. Direct HAVEN (all R0 runs on each half and synthetic dataset)
##   is evaluated too for logistic/linear regression, 7-NN and the tree at every n, and for the lasso and the forest
##   at n < 250, from the same fits: the R0 runs are made once and the two-run estimate uses the first two.
##   Every interval uses the derived critical value (for direct HAVEN at no run share), and its coverage is tabled next
##   to the coverage of the same line at the t quantile of its working degrees of freedom. Datasets run with an earlier
##   cvvar hold that version's interval: score them again from their stored runs with
##   options(cvvar.sim_run = FALSE, cvvar.sim_rescore = TRUE), which fits nothing.
##   Change the rules before sourcing, e.g. options(cvvar.sim_design = list(direct_below_n = 500L)); see jobs.R.
## What it writes, in OUT_DIR inside SIM_DIR: truth_batches/, truth/ (one file per cell), datasets/ (one file per dataset,
## with the raw runs of each group of models, the scored lines of each estimator and the cvvar version and commit), and
## the tables at the end (RESULTS_FILE).
## =================================================================================================

SIM_DIR      <- getOption("cvvar.sim_dir", file.path(getwd(), "cvvar_simulations"))   # set with options(cvvar.sim_dir = ...)
dir.create(SIM_DIR, showWarnings = FALSE, recursive = TRUE)
OUT_DIR      <- file.path(SIM_DIR, "cvvar_main_grid")
RESULTS_FILE <- getOption("cvvar.sim_results_file", file.path(SIM_DIR, "cvvar_main_grid_results.rds"))   # where the tables and every line are saved
PARTS        <- getOption("cvvar.sim_parts", c("binary", "continuous"))   # one grid on this machine: options(cvvar.sim_parts = "binary")
GRID_INDEX   <- 1:100                     # datasets of every grid cell
NEW_INDEX    <- 1:50                      # datasets of the cells outside the grid
NEW_ARMS     <- c("pm", "loo", "hdlarge")
B            <- getOption("cvvar.sim_B", 100L)          # half-sample splits
RQ           <- getOption("cvvar.sim_RQ", 50L)          # synthetic datasets
WORKERS      <- getOption("cvvar.sim_workers", max(1L, parallel::detectCores() - 1L))
RUN          <- getOption("cvvar.sim_run", TRUE)        # FALSE: only compile the tables from what is stored
RESCORE      <- getOption("cvvar.sim_rescore", FALSE)   # TRUE: the tables score every dataset again with the installed cvvar

suppressPackageStartupMessages({ library(cvvar); library(future) })
for (f in c("populations.R", "models.R", "jobs.R", "tables.R")) source(system.file("simulations", f, package = "cvvar"))
sha <- utils::packageDescription("cvvar")$RemoteSha; cat("cvvar", as.character(packageVersion("cvvar")), "commit", if (is.null(sha)) "unknown (install from GitHub to record it)" else sha, "\n")

cells <- list(); index <- list()
for (part in PARTS) {
  g <- sim_build_cells(part); nw <- sim_build_cells(part, Filter(function(a) a$arm %in% NEW_ARMS, sim_new_arms(part)), datasets = length(NEW_INDEX))
  for (k in names(g)) { cells[[k]] <- g[[k]]; index[[k]] <- GRID_INDEX }
  for (k in names(nw)) { cells[[k]] <- nw[[k]]; index[[k]] <- NEW_INDEX }
}
cat(length(cells), "cells:", paste(names(table(vapply(cells, function(c) paste(c$part, c$arm), ""))), table(vapply(cells, function(c) paste(c$part, c$arm), "")), sep = " ", collapse = "; "), "\n")
## the design: each model's runs R0 and the runs on each half (2: two-repetition HAVEN alone; R0: direct HAVEN and
## the two-run estimate from the same fits), by n
DESIGN <- sim_design_settings()
dz <- unique(do.call(rbind, lapply(cells, function(c) data.frame(n = c$n, K = c$K_label, model = c$models, R0 = vapply(c$models, function(m) sim_R0(c, m), 1L),
                                                                  runs_per_half = vapply(c$models, function(m) sim_aux_runs(c, m), 1L), stringsAsFactors = FALSE))))
dz <- dz[order(dz$n, dz$model), ]; rownames(dz) <- NULL
cat(sprintf("Design: B = %d half-sample splits, R_Q = %d synthetic datasets. Runs of the procedure (R0) and runs on each half, by n and model:\n", B, RQ)); print(dz, row.names = FALSE)
cat("Working model:", sim_wm()$name, "\n")

if (RUN) {
  queue <- list()
  for (k in names(cells)) {                                  # by cell: its truth batches, then its datasets
    c0 <- cells[[k]]
    if (!file.exists(sim_truth_file(OUT_DIR, k))) for (t in sim_truth_tasks(c0)) if (!file.exists(sim_truth_batch_file(OUT_DIR, t))) queue[[length(queue) + 1L]] <- t
    for (i in index[[k]]) if (!file.exists(sim_dataset_file(OUT_DIR, k, i))) queue[[length(queue) + 1L]] <- list(type = "dataset", key = k, index = i)
  }
  ## smallest n first; the lasso cells at n = 1000 with 1200 noise columns last
  nn <- vapply(queue, function(t) cells[[t$key]]$n, 1L); late <- vapply(queue, function(t) cells[[t$key]]$arm %in% "hdlarge", TRUE)
  queue <- queue[order(late, nn)]
  cat(length(queue), "tasks to run on", WORKERS, "workers.\n")
  if (length(queue)) {
    sim_plan(WORKERS)
    bad <- tryCatch(sim_dispatch(queue, cells, OUT_DIR, list(B = B, RQ = RQ, design = DESIGN, wm = getOption("cvvar.sim_wm")), WORKERS), finally = sim_stop_workers())   # the workers are shut down when the queue is done, and when the run is stopped or fails
    if (length(bad)) cat(length(bad), "task(s) failed and were not saved; run the script again to retry them. First:", bad[1], "\n")
  }
}
## the truth file of every cell whose truth batches are all there (also with RUN = FALSE, for tables while a run is going)
for (k in names(cells)) if (!file.exists(sim_truth_file(OUT_DIR, k))) invisible(sim_truth_aggregate(cells[[k]], OUT_DIR))

## tables, from what is stored. Every table is printed and saved; a table that fails is reported and the others go on.
D <- sim_collect(OUT_DIR, rescore = RESCORE, workers = if (RESCORE) WORKERS else 1L)
if (is.null(D)) { cat("No finished dataset yet.\n") } else {
  TB <- list(); tab <- function(expr, what) tryCatch(expr, error = function(e) { cat("\nTable not made (", what, "): ", conditionMessage(e), "\n", sep = ""); NULL })
  show <- function(tb, caption) if (!is.null(tb) && nrow(tb)) sim_show(tb, caption)
  for (part in PARTS) {
    Dp <- D[D$part == part, ]; if (!nrow(Dp)) next
    Dg <- Dp[!(Dp$arm %in% NEW_ARMS), ]; D2 <- Dp[Dp$estimator != "direct", ]            # D2: two-repetition HAVEN (and leave-one-out)
    TB[[part]] <- list(rows = tab(sim_rows(Dp), "rows"), scenarios = tab(sim_table_scenarios(Dg), "scenarios"), paired = tab(sim_table_paired(Dp), "paired"),
                       critical = tab(sim_table_critical(Dp), "critical value"), critical_summary = tab(sim_table_critical_summary(Dp), "critical value by model"),
                       null_fit = tab(sim_table_null_fit(Dp), "null fit"), null_fit_metric = tab(sim_table_null_fit(Dp, by_n = FALSE), "null fit by metric"),
                       scaling = tab(sim_table_scaling(D2), "scaling"), complexity = tab(sim_table_complexity(D2), "complexity"),
                       new_cells = tab(sim_rows(Dp[Dp$arm %in% NEW_ARMS, ]), "cells outside the grid"), wm_check = tab(sim_table_wm_check(D2), "working-model check"),
                       hs_no_null = tab(sim_table_hs(D2, FALSE), "HS"), hs_null = tab(sim_table_hs(D2, TRUE), "HS, null runs"), template = tab(sim_table_template(Dp), "template"))
    T <- TB[[part]]
    show(T$scenarios, paste(part, "grid: coverage and variance ratios by estimator, lines with and without a null fit in the reported cross-validation"))
    show(T$null_fit_metric, paste(part, ": null fits in the reported cross-validation by estimator and metric: share of lines flagged, coverage of unflagged, flagged and all lines"))
    show(T$null_fit, paste(part, ": the same by model, metric and n, where some line is flagged"))
    show(T$paired, paste(part, ": direct against two-repetition HAVEN on the same datasets and fits, by row"))
    show(T$critical_summary, paste(part, ": coverage at the derived critical value and at the t quantile, by estimator, model and metric over their rows (lines with no null fit)"))
    show(T$critical, paste(part, ": coverage at the derived critical value and at the t quantile, by row and estimator"))
    un <- if (!is.null(T$rows)) T$rows[T$rows$unavailable > 0, c("row", "estimator", "n", "model", "metric", "split_share", "datasets", "unavailable", "unavailable_reason"), drop = FALSE]
    show(un, paste(part, ": rows with lines that have no variance, by row and estimator"))
    show(T$scaling, paste(part, ": the working model's ratio against h/n, two-repetition HAVEN (rows without null runs, >= 30 datasets)"))
    show(T$complexity, paste(part, ": scaling variance ratio for unpenalized regression by p / m_h"))
    if (!is.null(T$new_cells) && nrow(T$new_cells))
      show(T$new_cells[, c("row", "estimator", "datasets", "coverage", "miss_low", "miss_high", "vr_mean", "se_ratio_mean", "ivr_median", "true_var_coverage", "unavailable", "mark")],
           paste(part, ": cells outside the grid"))
    show(T$wm_check, paste(part, ": working-model check (estimate more than 3 SDs from the synthetic datasets' full runs), over every line"))
    mk <- if (!is.null(T$rows)) T$rows[T$rows$mark != "", c("row", "estimator", "datasets", "coverage", "vr_mean", "ivr_median", "wm_flag_share", "ridge_null_share", "mark"), drop = FALSE]
    show(mk, paste(part, ": rows marked by the working-model check"))
    tt <- if (!is.null(T$template)) T$template[T$template$template_fits > 0, , drop = FALSE]
    if (!is.null(tt) && nrow(tt)) sim_show(tt, paste(part, ": datasets whose full-data fit failed, so the template cv_model was used, by cell and model"))
    else cat("\n", part, ": no full-data fit failed; no template cv_model was used.\n", sep = "")
  }
  saveRDS(list(created = format(Sys.time()), cvvar = as.character(packageVersion("cvvar")), design = DESIGN, B = B, RQ = RQ, lines = D, tables = TB), RESULTS_FILE)
  cat("\nSaved:", RESULTS_FILE, "\n")
}
