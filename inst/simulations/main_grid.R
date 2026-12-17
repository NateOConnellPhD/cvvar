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
##   - truth of every cell: V_n, V_h, the split noise N_n, the target, V_{n,20}
##   - HAVEN on datasets 1 to 100 of the 44 grid cells and 1 to 50 of the cells outside the grid
##     (complexity gap, leave-one-out, lasso at n = 1000 and 2000), each model fit to the dataset as a user fits it
##     and passed to haven() with R = 20 runs, B = 50 splits and R_Q = 100 synthetic datasets
## What it writes, in OUT_DIR inside SIM_DIR: truth_batches/, truth/ (one file per cell), datasets/ (one file per dataset, with the raw
## runs, the scored result and the cvvar version and commit), and the tables at the end (RESULTS_FILE).
## =================================================================================================

SIM_DIR      <- getOption("cvvar.sim_dir", file.path(getwd(), "cvvar_simulations"))   # set with options(cvvar.sim_dir = ...)
dir.create(SIM_DIR, showWarnings = FALSE, recursive = TRUE)
OUT_DIR      <- file.path(SIM_DIR, "cvvar_main_grid")
RESULTS_FILE <- file.path(SIM_DIR, "cvvar_main_grid_results.rds")
PARTS        <- c("binary", "continuous")
GRID_INDEX   <- 1:100                     # datasets of every grid cell
NEW_INDEX    <- 1:50                      # datasets of the cells outside the grid
NEW_ARMS     <- c("pm", "loo", "hdlarge", "hdlarge2k")
B            <- 50L
RQ           <- 100L
WORKERS      <- max(1L, parallel::detectCores() - 1L)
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

if (RUN) {
  queue <- list()
  for (k in names(cells)) {                                  # by cell: its truth batches, then its datasets, smallest n first
    c0 <- cells[[k]]
    if (!file.exists(sim_truth_file(OUT_DIR, k))) for (t in sim_truth_tasks(c0)) if (!file.exists(sim_truth_batch_file(OUT_DIR, t))) queue[[length(queue) + 1L]] <- t
    for (i in index[[k]]) if (!file.exists(sim_dataset_file(OUT_DIR, k, i))) queue[[length(queue) + 1L]] <- list(type = "dataset", key = k, index = i)
  }
  nn <- vapply(queue, function(t) cells[[t$key]]$n, 1L); queue <- queue[order(nn)]
  cat(length(queue), "tasks to run on", WORKERS, "workers.\n")
  if (length(queue)) {
    plan(multisession, workers = WORKERS); on.exit(plan(sequential), add = TRUE)
    bad <- sim_dispatch(queue, cells, OUT_DIR, list(B = B, RQ = RQ), WORKERS)
    if (length(bad)) cat(length(bad), "task(s) failed and were not saved; run the script again to retry them. First:", bad[1], "\n")
    plan(sequential)
  }
  for (k in names(cells)) if (!file.exists(sim_truth_file(OUT_DIR, k))) invisible(sim_truth_aggregate(cells[[k]], OUT_DIR))
}

## tables, from what is stored
D <- sim_collect(OUT_DIR, rescore = RESCORE, workers = if (RESCORE) WORKERS else 1L)
if (is.null(D)) { cat("No finished dataset yet.\n") } else {
  TB <- list()
  for (part in PARTS) {
    Dp <- D[D$part == part, ]; if (!nrow(Dp)) next
    Dg <- Dp[!(Dp$arm %in% NEW_ARMS), ]
    TB[[part]] <- list(rows = sim_rows(Dp), scenarios = sim_table_scenarios(Dg), scaling = sim_table_scaling(Dp), complexity = sim_table_complexity(Dp),
                       new_cells = sim_rows(Dp[Dp$arm %in% NEW_ARMS, ]), wm_check = sim_table_wm_check(Dp),
                       hs_no_null = sim_table_hs(Dp, FALSE), hs_null = sim_table_hs(Dp, TRUE))
    sim_show(TB[[part]]$scenarios, paste(part, "grid: coverage by scenario class"))
    sim_show(TB[[part]]$scaling, paste(part, ": the working model's ratio against h/n (rows without null runs, >= 30 datasets)"))
    sim_show(TB[[part]]$complexity, paste(part, ": scaling variance ratio for unpenalized regression by p / m_h"))
    sim_show(TB[[part]]$new_cells[, c("row", "datasets", "coverage", "miss_low", "miss_high", "vr_median", "ivr_median", "true_var_coverage", "mark")],
             paste(part, ": cells outside the grid"))
    sim_show(TB[[part]]$hs_no_null, paste(part, ": HS against HAVEN, lines without null runs"))
    sim_show(TB[[part]]$hs_null, paste(part, ": HS against HAVEN, lines with null runs"))
    sim_show(TB[[part]]$wm_check, paste(part, ": working-model check (estimate more than 3 SDs from the synthetic datasets' full runs), over every line"))
    mk <- TB[[part]]$rows[TB[[part]]$rows$mark != "", c("row", "datasets", "coverage", "vr_median", "ivr_median", "wm_flag_share", "ridge_null_share", "mark"), drop = FALSE]
    if (nrow(mk)) sim_show(mk, paste(part, ": rows marked by the working-model check"))
    TB[[part]]$template <- sim_table_template(Dp); tt <- TB[[part]]$template[TB[[part]]$template$template_fits > 0, , drop = FALSE]
    if (nrow(tt)) sim_show(tt, paste(part, ": datasets whose full-data fit failed, so the template cv_model was used, by cell and model"))
    else cat("\n", part, ": no full-data fit failed; no template cv_model was used.\n", sep = "")
  }
  saveRDS(list(created = format(Sys.time()), cvvar = as.character(packageVersion("cvvar")), lines = D, tables = TB), RESULTS_FILE)
  cat("\nSaved:", RESULTS_FILE, "\n")
}
