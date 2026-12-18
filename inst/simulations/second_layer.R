## =================================================================================================
## Simulations of the HAVEN paper (O'Connell and Speiser, 2026, Efficient estimation of cross-validation variance):
## grid cells with a second layer, for the check of depth two.
##
## Run in RStudio: Session > Restart R, then
##     source(system.file("simulations", "second_layer.R", package = "cvvar"))
##
## Cells: the complexity-gap cells (n = 250 with 5, 10 and 15 noise columns, so 0.20, 0.25 and 0.30 coefficients per
## training observation of a half) and the cells with twenty noise columns at n = 250 and 1000, additive and
## interaction populations, both grids. Logistic regression (binary) and linear regression (continuous) only.
## Datasets 1 to 50, the same datasets as the main grid. Layers h and K floor(n / 4K); 500 sweeps at each; 1,000
## synthetic datasets. Scored in the job: original HAVEN (50 splits, 100 synthetic datasets), depth 2 with every run,
## and the check at the two budgets.
## =================================================================================================

## Not yet updated to cvvar 0.0.0.9004: this driver was written for the runs of 0.0.0.9003 (all R runs on every block,
## one haven() call per dataset). Depth beyond 2 needs each run of the lower-layer blocks of the synthetic datasets and
## the dataset files of 0.0.0.9004 hold one set of runs per group of models; both are to be brought in before it is run.
stop("This driver has not been updated to cvvar 0.0.0.9004 yet. Run the main grid (main_grid.R).", call. = FALSE)

SIM_DIR      <- getOption("cvvar.sim_dir", file.path(getwd(), "cvvar_simulations"))   # set with options(cvvar.sim_dir = ...)
dir.create(SIM_DIR, showWarnings = FALSE, recursive = TRUE)
OUT_DIR      <- file.path(SIM_DIR, "cvvar_second_layer")
RESULTS_FILE <- file.path(SIM_DIR, "cvvar_second_layer_results.rds")
DATASETS     <- 1:50
SWEEPS       <- 500L
RQ           <- 1000L
WORKERS      <- max(1L, parallel::detectCores() - 1L)

suppressPackageStartupMessages({ library(cvvar); library(future) })
for (f in c("populations.R", "models.R", "jobs.R", "tables.R")) source(system.file("simulations", f, package = "cvvar"))

cells <- list(); opts <- list(B = SWEEPS, RQ = RQ, layers = list(), S = list(), versions = list(), check = TRUE)
for (part in c("binary", "continuous")) {
  pm <- sim_build_cells(part, Filter(function(a) a$arm == "pm", sim_new_arms(part)), datasets = length(DATASETS))
  nz <- Filter(function(c) c$arm == "noise" && c$n %in% c(250L, 1000L), sim_build_cells(part))
  for (c0 in c(pm, nz)) {
    c0$models <- if (part == "binary") "glm" else "lm"
    a2 <- as.integer(c0$K * (c0$n %/% (4L * c0$K))); c0$truth_sizes <- a2
    cells[[c0$key]] <- c0; opts$layers[[c0$key]] <- a2; opts$S[[c0$key]] <- SWEEPS
    opts$versions[[c0$key]] <- list(original = list(B = 50L, RQ = 100L), depth2_large = list(),
                                    check_original = list(B = 50L, S = 50L, RQ = 100L, check = TRUE), check_large = list(check = TRUE))
  }
}
cat(length(cells), "cells\n")

queue <- list()
for (k in names(cells)) {
  if (!file.exists(sim_truth_file(OUT_DIR, k))) for (t in sim_truth_tasks(cells[[k]])) if (!file.exists(sim_truth_batch_file(OUT_DIR, t))) queue[[length(queue) + 1L]] <- t
  for (i in DATASETS) if (!file.exists(sim_dataset_file(OUT_DIR, k, i))) queue[[length(queue) + 1L]] <- list(type = "dataset", key = k, index = i)
}
cat(length(queue), "tasks to run on", WORKERS, "workers.\n")
if (length(queue)) { sim_plan(WORKERS); bad <- sim_dispatch(queue, cells, OUT_DIR, opts, WORKERS); plan(sequential)
  if (length(bad)) cat(length(bad), "task(s) failed and were not saved; run the script again to retry them. First:", bad[1], "\n") }
for (k in names(cells)) if (!file.exists(sim_truth_file(OUT_DIR, k))) invisible(sim_truth_aggregate(cells[[k]], OUT_DIR))

## tables: the check per row against the truth V_{n,R0}, the variance of the procedure, and original HAVEN and depth 2 with every run
fs <- list.files(file.path(OUT_DIR, "datasets"), pattern = "\\.rds$", full.names = TRUE)
if (length(fs)) {
  C <- list(); H <- list()
  for (f in fs) { x <- readRDS(f); tr <- readRDS(sim_truth_file(OUT_DIR, x$key))
    for (v in names(x$versions)) { L <- x$versions[[v]]$lines
      for (i in seq_len(nrow(L))) { l <- L$model[i]; m <- L$metric[i]; d <- x$versions[[v]]$details[[paste(l, m, sep = "_")]]; Vn <- tr$V_nR0[l, m]
        if (startsWith(v, "check")) { ck <- d[["depth"]]$check; if (is.null(ck$L)) next
          C[[length(C) + 1L]] <- data.frame(row = paste(x$key, l, m), budget = sub("check_", "", v), index = x$index, flag = ck$flag, A1 = ck$bracket[1] / Vn, end2 = ck$bracket[2] / Vn,
                                            toward = sign(ck$L) == sign(ck$bracket[1] - Vn)) }
        else H[[length(H) + 1L]] <- data.frame(row = paste(x$key, l, m), version = v, index = x$index, ratio = L$variance[i] / tr$V_nR0[l, m],
                                               cover = L$lower[i] <= tr$target[l, m] & tr$target[l, m] <= L$upper[i],
                                               ivr = ((L$upper[i] - L$lower[i]) / (2 * SIM_Z))^2 / tr$V_nR0[l, m]) } } }
  C <- do.call(rbind, C); H <- do.call(rbind, H)
  TC <- do.call(rbind, lapply(split(C, C[, c("row", "budget")], drop = TRUE), function(z) data.frame(row = z$row[1], budget = z$budget[1], datasets = nrow(z), flag_rate = mean(z$flag),
    mean_A1_over_Vn = mean(z$A1), mean_end2_over_Vn = mean(z$end2), toward_truth_among_flagged = if (any(z$flag)) mean(z$toward[z$flag]) else NA)))
  TH <- do.call(rbind, lapply(split(H, H[, c("row", "version")], drop = TRUE), function(z) data.frame(row = z$row[1], version = z$version[1], datasets = nrow(z), median_ratio = stats::median(z$ratio),
    coverage = mean(z$cover), ivr = stats::median(z$ivr))))
  sim_show(TC, "Grid cells with a second layer: the check of depth two"); sim_show(TH, "Grid cells with a second layer: original HAVEN and depth 2 with every run")
  saveRDS(list(created = format(Sys.time()), check = TC, haven = TH), RESULTS_FILE); cat("\nSaved:", RESULTS_FILE, "\n")
}
