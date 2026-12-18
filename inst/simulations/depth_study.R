## =================================================================================================
## Simulations of the HAVEN paper (O'Connell and Speiser, 2026, Efficient estimation of cross-validation variance):
## the depth study.
##
## Run in RStudio: Session > Restart R, then
##     source(system.file("simulations", "depth_study.R", package = "cvvar"))
## Resumable, with a line per finished task and a status line every 5 minutes. With options(cvvar.sim_timing_only = TRUE)
## it runs two datasets of I-4-90 at n = 1000 and prints the minutes per dataset, to plan the full run.
##
## Populations: d independent standard normal covariates, standard normal errors; the seven-nearest-neighbor rule,
## five-fold CV, R0 = 20, n = 250, 500, 1000, 200 datasets per population and size. Per dataset: the 20 full runs,
## independent sweeps at three layers, 1,000 synthetic datasets,
## each with its full run, its halves and one arrangement into blocks at layers 2 and 3. Scored in the same job at the
## four versions of the estimate and the check of depth two at two budgets. The procedure is 20 x 5-fold CV, run on the
## data, on every block of every layer and on every synthetic dataset. Truth: the variance of one run at n and at the
## three layer sizes from 20,000 datasets each, the split noise at each of those sizes from 500 datasets each, and so
## the variance of the procedure at each size, and the target.
## =================================================================================================

## Not yet updated to cvvar 0.0.0.9004: this driver was written for the runs of 0.0.0.9003 (all R runs on every block,
## one haven() call per dataset). Depth beyond 2 needs each run of the lower-layer blocks of the synthetic datasets and
## the dataset files of 0.0.0.9004 hold one set of runs per group of models; both are to be brought in before it is run.
stop("This driver has not been updated to cvvar 0.0.0.9004 yet. Run the main grid (main_grid.R).", call. = FALSE)

SIM_DIR      <- getOption("cvvar.sim_dir", file.path(getwd(), "cvvar_simulations"))   # set with options(cvvar.sim_dir = ...)
dir.create(SIM_DIR, showWarnings = FALSE, recursive = TRUE)
OUT_DIR      <- file.path(SIM_DIR, "cvvar_depth_study")
RESULTS_FILE <- file.path(SIM_DIR, "cvvar_depth_study_results.rds")
DATASETS     <- 1:200
WORKERS      <- max(1L, parallel::detectCores() - 1L)
TIMING_ONLY  <- isTRUE(getOption("cvvar.sim_timing_only", FALSE))   # TRUE: two datasets of I-4-90 at n = 1000, then stop and print minutes per dataset
RUN          <- TRUE

suppressPackageStartupMessages({ library(cvvar); library(future) })
for (f in c("populations.R", "models.R", "jobs.R", "tables.R")) source(system.file("simulations", f, package = "cvvar"))

## ---- populations --------------------------------------------------------------------------------
## Each generator is built by a function of its own, so it carries nothing but its constants to the workers.
depth_gen <- function(d, beta, product, binary) {
  force(d); force(beta); force(product); force(binary)
  function(n) {
    X <- matrix(rnorm(n * d), n, d, dimnames = list(NULL, paste0("x", seq_len(d))))
    eta <- if (product) beta * rowSums(X[, seq(1, d, by = 2), drop = FALSE] * X[, seq(2, d, by = 2), drop = FALSE]) else beta * rowSums(X)
    if (binary) {
      p <- stats::plogis(eta)
      for (t in 1:1000) { y <- rbinom(n, 1L, p); if (min(sum(y), n - sum(y)) >= 2L) return(list(X = X, y = y)) }
      stop("Could not draw two of each class.")
    }
    list(X = X, y = eta + rnorm(n))
  }
}
## the slope of B-4 for a Bayes AUC of 0.90, from 10^6 draws (the Bayes AUC is that of x1 x2 + x3 x4, with case weights p)
depth_b4_slope <- function() {
  st <- if (exists(".Random.seed", envir = globalenv())) get(".Random.seed", envir = globalenv()) else NULL
  set.seed(20261207L); X <- matrix(rnorm(4e6), 1e6, 4); s <- X[, 1] * X[, 2] + X[, 3] * X[, 4]; o <- order(s); s <- s[o]
  if (!is.null(st)) assign(".Random.seed", st, envir = globalenv())
  auc <- function(a) { p <- stats::plogis(a * s); q <- 1 - p; sum(p * (cumsum(q) - q / 2)) / (sum(p) * sum(q)) }
  stats::uniroot(function(a) auc(a) - 0.90, c(0.1, 10), tol = 1e-10)$root
}
s2 <- function(R2) R2 / (1 - R2)
DEPTH_POPS <- list(
  `I-2-90` = list(d = 2, beta = sqrt(s2(0.9)),     product = TRUE,  binary = FALSE),
  `I-4-90` = list(d = 4, beta = sqrt(s2(0.9) / 2), product = TRUE,  binary = FALSE),
  `I-8-90` = list(d = 8, beta = sqrt(s2(0.9) / 4), product = TRUE,  binary = FALSE),
  `I-4-50` = list(d = 4, beta = sqrt(s2(0.5) / 2), product = TRUE,  binary = FALSE),
  `L-4-90` = list(d = 4, beta = sqrt(s2(0.9) / 4), product = FALSE, binary = FALSE),
  `B-4`    = list(d = 4, beta = NA,                product = TRUE,  binary = TRUE))
DEPTH_POPS[["B-4"]]$beta <- depth_b4_slope()

## ---- layers and sweeps ---------------------------------------------------------------------------
DEPTH_LAYOUT <- list(`250` = list(blocks = c(125L, 70L, 40L), sweeps = c(12210L, 9580L, 2140L)),
                     `500` = list(blocks = c(250L, 125L, 60L), sweeps = c(7410L, 4160L, 860L)),
                     `1000` = list(blocks = c(500L, 250L, 125L), sweeps = c(7670L, 4430L, 970L)))
DEPTH_RQ <- 1000L

cells <- list(); opts <- list(B = list(), RQ = DEPTH_RQ, layers = list(), S = list(), versions = list(), check = TRUE)
for (pi in seq_along(DEPTH_POPS)) for (n in c(250L, 500L, 1000L)) {
  pop <- DEPTH_POPS[[pi]]; lay <- DEPTH_LAYOUT[[as.character(n)]]; key <- sprintf("depth__%s__n%d", names(DEPTH_POPS)[pi], n)
  cells[[key]] <- list(part = if (pop$binary) "binary" else "continuous", arm = "depth", population = names(DEPTH_POPS)[pi], dgm = names(DEPTH_POPS)[pi],
                       key = key, n = n, K = 5L, K_label = "5", fold_rule = "random", p_noise = 0L, models = "knn", datasets = length(DATASETS),
                       truth_kind = "plain", Mtruth = 20000L, M_noise = 500L, truth_sizes = lay$blocks[2:3],
                       gen = do.call(depth_gen, pop), seed_base = 20261207 + 1009 * pi)
  first <- function(S) as.integer(ceiling(S / 10))
  opts$B[[key]] <- lay$sweeps[1]; opts$layers[[key]] <- lay$blocks[2:3]; opts$S[[key]] <- lay$sweeps[2:3]
  opts$versions[[key]] <- list(
    original    = list(B = 50L, RQ = 100L),
    depth2_large = list(),
    depth4_original = list(B = first(lay$sweeps[1]), S = first(lay$sweeps[2:3]), RQ = 100L, depth = 4L, check = TRUE),
    depth4_large    = list(depth = 4L, check = TRUE))
}

if (TIMING_ONLY) {
  key <- "depth__I-4-90__n1000"
  plan(sequential); for (i in 1:2) { t0 <- proc.time()[["elapsed"]]
    sim_run_dataset(cells[[key]], i, file.path(tempdir(), "depth_timing"), B = opts$B[[key]], RQ = DEPTH_RQ, layers = opts$layers[[key]], S = opts$S[[key]],
                    check = TRUE, versions = opts$versions[[key]])
    cat(sprintf("I-4-90, n = 1000, dataset %d: %.1f minutes on one core\n", i, (proc.time()[["elapsed"]] - t0) / 60)) }
  stop("Timing done. Run again with options(cvvar.sim_timing_only = FALSE) for the full study.", call. = FALSE)
}

if (RUN) {
  queue <- list()
  for (k in names(cells)) {
    if (!file.exists(sim_truth_file(OUT_DIR, k))) for (t in sim_truth_tasks(cells[[k]])) if (!file.exists(sim_truth_batch_file(OUT_DIR, t))) queue[[length(queue) + 1L]] <- t
    for (i in DATASETS) if (!file.exists(sim_dataset_file(OUT_DIR, k, i))) queue[[length(queue) + 1L]] <- list(type = "dataset", key = k, index = i)
  }
  cat(length(queue), "tasks to run on", WORKERS, "workers.\n")
  if (length(queue)) { sim_plan(WORKERS); bad <- sim_dispatch(queue, cells, OUT_DIR, opts, WORKERS); plan(sequential)
    if (length(bad)) cat(length(bad), "task(s) failed and were not saved; run the script again to retry them. First:", bad[1], "\n") }
  for (k in names(cells)) if (!file.exists(sim_truth_file(OUT_DIR, k))) invisible(sim_truth_aggregate(cells[[k]], OUT_DIR))
}

## ---- tables, by population and sample size, never pooled -------------------
depth_tables <- function(dir) {
  fs <- list.files(file.path(dir, "datasets"), pattern = "\\.rds$", full.names = TRUE); if (!length(fs)) return(NULL)
  rows <- list(); chk <- list(); lay <- list()
  for (f in fs) {
    x <- readRDS(f); tr <- readRDS(sim_truth_file(dir, x$key)); n <- x$cell$n
    for (v in names(x$versions)) { L <- x$versions[[v]]$lines; det <- x$versions[[v]]$details
      for (i in seq_len(nrow(L))) { nm <- paste(L$model[i], L$metric[i], sep = "_"); d <- det[[nm]]; m <- L$metric[i]; l <- L$model[i]
        V <- tr$V_nR0[l, m]; Rt <- tr$target[l, m]
        if (grepl("depth4", v) && !is.null(d[["depth"]]$depth4)) { Vh <- d[["depth"]]$depth4$V_haven; lo <- d[["depth"]]$depth4$lower; up <- d[["depth"]]$depth4$upper; dfv <- d[["depth"]]$depth4$df; mc <- d[["depth"]]$depth4$monte_carlo }
        else { Vh <- L$variance[i]; lo <- L$lower[i]; up <- L$upper[i]; dfv <- L$df[i]; mc <- d$df_terms[["monte_carlo_W"]] + d$df_terms[["monte_carlo_kappa"]] }
        rows[[length(rows) + 1L]] <- data.frame(population = x$cell$population, n = n, metric = m, version = v, index = x$index, ratio = Vh / V, mc = mc, df = dfv,
                                                cover = lo <= Rt & Rt <= up, low = up < Rt, high = lo > Rt, ivr = ((up - lo) / (2 * SIM_Z))^2 / V)
        ck <- d[["depth"]]$check
        if (!is.null(ck$L)) chk[[length(chk) + 1L]] <- data.frame(population = x$cell$population, n = n, metric = m, version = v, index = x$index, flag = ck$flag, L = ck$L,
                                                                  A1 = ck$bracket[1] / tr$V_nR0[l, m], end2 = ck$bracket[2] / tr$V_nR0[l, m], toward = sign(ck$L) == sign(ck$bracket[1] - tr$V_nR0[l, m]))
        if (v == "depth4_large" && !is.null(d[["depth"]]$A)) { sz <- n / d[["depth"]]$x
          Vtr <- c(tr$V_hR0[l, m], tr$V_at_R0[[as.character(sz[2])]][l, m], tr$V_at_R0[[as.character(sz[3])]][l, m])      # the procedure's variance at each layer's size
          lay[[length(lay) + 1L]] <- data.frame(population = x$cell$population, n = n, metric = m, layer = 1:3, x = d[["depth"]]$x, W_over_V = d[["depth"]]$W / Vtr, A_over_Vn = d[["depth"]]$A / tr$V_nR0[l, m]) }
      } }
  }
  R <- do.call(rbind, rows); C <- if (length(chk)) do.call(rbind, chk) else NULL; Ly <- if (length(lay)) do.call(rbind, lay) else NULL
  by <- function(D, f) do.call(rbind, lapply(split(D, D[, c("population", "n", "metric", "version")], drop = TRUE), f))
  list(versions = by(R, function(z) data.frame(z[1, c("population", "n", "metric", "version")], datasets = nrow(z), mean_ratio = mean(z$ratio), median_ratio = stats::median(z$ratio),
                                               var_ratio = stats::var(z$ratio), mean_mc = mean(z$mc), mean_df = mean(z$df), coverage = mean(z$cover), miss_low = mean(z$low), miss_high = mean(z$high),
                                               ivr = stats::median(z$ivr), row.names = NULL)),
       check = if (!is.null(C)) by(C, function(z) data.frame(z[1, c("population", "n", "metric", "version")], datasets = nrow(z), flag_rate = mean(z$flag), mean_A1_over_Vn = mean(z$A1),
                                                             mean_end2_over_Vn = mean(z$end2), toward_truth_among_flagged = if (any(z$flag)) mean(z$toward[z$flag]) else NA, row.names = NULL)),
       layers = if (!is.null(Ly)) do.call(rbind, lapply(split(Ly, Ly[, c("population", "n", "metric", "layer")], drop = TRUE), function(z)
         data.frame(z[1, c("population", "n", "metric", "layer")], x = mean(z$x), mean_W_over_V = mean(z$W_over_V), mean_A_over_Vn = mean(z$A_over_Vn), row.names = NULL))))
}
TB <- depth_tables(OUT_DIR)
if (!is.null(TB)) {
  sim_show(TB$versions, "Depth study: the four versions of the estimate, by population, n and metric")
  if (!is.null(TB$check)) sim_show(TB$check, "Depth study: the check of depth two")
  if (!is.null(TB$layers)) sim_show(TB$layers, "Depth study: each layer statistic over the variance at its size, and A_k over V_n")
  saveRDS(list(created = format(Sys.time()), cvvar = as.character(packageVersion("cvvar")), tables = TB), RESULTS_FILE); cat("\nSaved:", RESULTS_FILE, "\n")
}
