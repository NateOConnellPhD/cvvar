## =================================================================================================
## Tables of the simulation section of the HAVEN paper (O'Connell and Speiser, 2026, Efficient estimation of cross-validation variance),
## compiled from the dataset files and truth files in the output folder.
## Every row is a cell, a model and a metric, and is reported on its own, never pooled.
## Quantities scored against the truth:
##   variance ratio          V_HAVEN / V_{n,R0}
##   coverage                of the target R by the interval, with both miss rates
##   interval variance ratio {(U - L) / (2 * 1.96)}^2 / V_{n,R0}
##   scaling variance ratio  kappa-hat / kappa(P), and the naive (h / n) / kappa(P)
##   HS                      (h / n) W through HAVEN's split-noise step, degrees of freedom and interval (cvvar:::.hs_line()):
##                           coverage, miss rates and interval variance ratio next to HAVEN's, on the same datasets
##   true-variance interval  the reported estimate +- 1.96 sqrt(V_{n,R0})
## =================================================================================================

SIM_Z <- stats::qnorm(0.975)
## Rows with a dataset whose working-model check fired (|wm_z| > 3) with the working model's ridge at the null end of its
## path are kept and marked (Nate, December 9).
SIM_WM_Z <- 3
SIM_NOTE <- "\u2020 at a selection threshold; working model at the null"

## One line per dataset, model and metric. With rescore = TRUE every dataset is scored again from its stored runs with the
## installed cvvar (haven_score() at the dataset's B and R_Q), instead of read from the lines stored when it ran; on
## `workers` forked copies of this R session where the system has them (Mac, Linux), else in this session.
sim_collect <- function(dir, rescore = FALSE, workers = 1L) {
  fs <- list.files(file.path(dir, "datasets"), pattern = "\\.rds$", full.names = TRUE)
  if (!length(fs)) return(NULL)
  truth <- new.env()
  one_file <- function(f) {
    x <- readRDS(f); key <- x$key
    if (is.null(truth[[key]])) { tf <- sim_truth_file(dir, key); assign(key, if (file.exists(tf)) readRDS(tf) else NA, envir = truth) }
    tr <- truth[[key]]; L <- x$haven$lines; det <- x$haven$details
    if (rescore) { rr <- x$haven$runs; sc <- suppressWarnings(cvvar::haven_score(rr, B = if (is.null(x$haven$B)) rr$B else x$haven$B, RQ = if (is.null(x$haven$RQ)) rr$RQ else x$haven$RQ))
      L <- sc$lines; det <- sc$details }
    ## the working-model check (haven()'s wm_z), recomputed from the stored runs for files made before it existed
    rr <- x$haven$runs; RQ <- if (is.null(x$haven$RQ)) dim(rr$synthetic$full_est)[1] else x$haven$RQ
    wz <- if (!is.null(L$wm_z)) L$wm_z else vapply(seq_len(nrow(L)), function(i) cvvar:::.wm_check(L$estimate[i], rr$synthetic$full_est[seq_len(RQ), L$model[i], L$metric[i]])$z, 0)
    edge <- rr$working_model$ridge$edge
    nulls <- vapply(seq_len(nrow(L)), function(i) { r <- x$haven$runs; l <- L$model[i]; m <- L$metric[i]
      any(r$full$null[, l, m] %in% TRUE) || any(r$sweeps[[1]]$null[, , l, m] %in% TRUE) }, TRUE)
    d <- data.frame(key = key, arm = x$cell$arm, part = x$cell$part, n = x$cell$n, h = x$haven$runs$h, index = x$index, model = L$model, metric = L$metric,
                    row = paste(key, L$model, L$metric), estimate = L$estimate, V = L$variance, lower = L$lower, upper = L$upper, df = L$df,
                    regimes = L$regimes, exists = L$exists, withheld = if (is.null(L$withheld)) FALSE else L$withheld,
                    reason = if (is.null(L$reason)) "" else L$reason, null_runs = nulls, kappa = L$kappa, coef_ratio = L$coef_ratio,
                    hs = vapply(det, function(z) if (is.null(z$hs)) NA_real_ else z$hs, 0), minutes = x$minutes,
                    template = L$model %in% x$full_data_fit_failed, wm_z = wz, ridge_null = identical(edge, "null"), stringsAsFactors = FALSE)
    hsl <- lapply(det, function(z) cvvar:::.hs_line(x$haven$runs, z))
    hsf <- function(f) vapply(hsl, function(z) if (is.null(z)) NA_real_ else z[[f]], 0)
    d$hs <- hsf("variance"); d$hs_df <- hsf("df"); d$hs_lower <- hsf("lower"); d$hs_upper <- hsf("upper")
    d$hs_scale <- vapply(hsl, function(z) if (is.null(z)) NA_character_ else z$scale, "")
    if (is.list(tr)) {
      ij <- cbind(d$model, d$metric)
      d$truth_V <- tr$V_nR0[ij]; d$target <- tr$target[ij]; d$kappa_P <- tr$kappa_P[ij]
    } else d$truth_V <- d$target <- d$kappa_P <- NA_real_
    d
  }
  out <- if (workers > 1L && .Platform$OS.type == "unix") {
    options(future.fork.enable = TRUE); old <- future::plan(future::multicore, workers = workers); on.exit(future::plan(old), add = TRUE)
    future.apply::future_lapply(fs, one_file, future.seed = NULL, future.chunk.size = 20L)
  } else lapply(fs, one_file)
  do.call(rbind, out)
}

## chance that a row of d datasets shows coverage below 0.90 when the true coverage is 0.95
sim_chance <- function(d) stats::pbinom(ceiling(0.9 * d) - 1, d, 0.95)

## Per row: coverage, miss rates, variance ratios.
sim_rows <- function(D, min_datasets = 1L) {
  wh <- if (is.null(D$withheld)) integer(0) else tapply(D$withheld %in% TRUE, D$row, sum)      # datasets withheld per row
  D <- D[D$exists & is.finite(D$truth_V) & D$truth_V > 0, , drop = FALSE]
  sp <- split(D, D$row)
  one <- function(x) {
    cover <- x$lower <= x$target & x$target <= x$upper
    tv <- abs(x$estimate - x$target) <= SIM_Z * sqrt(x$truth_V)
    ivr <- ((x$upper - x$lower) / (2 * SIM_Z))^2 / x$truth_V
    hivr <- ((x$hs_upper - x$hs_lower) / (2 * SIM_Z))^2 / x$truth_V
    data.frame(row = x$row[1], key = x$key[1], arm = x$arm[1], part = x$part[1], n = x$n[1], model = x$model[1], metric = x$metric[1],
               datasets = nrow(x), coverage = mean(cover), miss_low = mean(x$upper < x$target), miss_high = mean(x$lower > x$target),
               vr_mean = mean(x$V / x$truth_V), vr_median = stats::median(x$V / x$truth_V), ivr_median = stats::median(ivr[is.finite(ivr)]),
               hs_vr_median = stats::median(x$hs / x$truth_V), true_var_coverage = mean(tv),
               hs_coverage = mean(x$hs_lower <= x$target & x$target <= x$hs_upper), hs_miss_low = mean(x$hs_upper < x$target),
               hs_miss_high = mean(x$hs_lower > x$target), hs_ivr_median = stats::median(hivr[is.finite(hivr)]),
               scaling_vr_median = stats::median(x$kappa / x$kappa_P), naive_scaling_vr = (x$h[1] / x$n[1]) / x$kappa_P[1],
               two_regime_share = mean(x$regimes == "two"), null_share = mean(x$null_runs), template_datasets = sum(x$template), coef_ratio = x$coef_ratio[1],
               chance = sim_chance(nrow(x)), wm_flag_share = mean(is.finite(x$wm_z) & abs(x$wm_z) > SIM_WM_Z), ridge_null_share = mean(x$ridge_null),
               mark = if (any(is.finite(x$wm_z) & abs(x$wm_z) > SIM_WM_Z & x$ridge_null)) "\u2020" else "", stringsAsFactors = FALSE)
  }
  if (!length(sp)) { z <- one(D)[0, , drop = FALSE]; z$withheld <- integer(0); return(z) }   # no line: a table of no rows, with every column
  R <- do.call(rbind, lapply(sp, one))
  R$withheld <- if (length(wh)) as.integer(wh[R$row]) else 0L; R$withheld[is.na(R$withheld)] <- 0L
  R[R$datasets >= min_datasets, , drop = FALSE]
}

## Coverage by scenario class. A line is one dataset of a row. A row enters
## a subset when at least ten of its datasets fall in it.
sim_table_scenarios <- function(D) {
  D <- D[D$exists & is.finite(D$truth_V) & D$truth_V > 0, , drop = FALSE]
  cls <- list(`one-class, no null runs` = !D$null_runs, `two-class lines` = D$regimes == "two",
              `one-class with null runs` = D$null_runs & D$regimes == "one", `all lines` = rep(TRUE, nrow(D)))
  do.call(rbind, lapply(names(cls), function(nm) {
    R <- sim_rows(D[cls[[nm]], , drop = FALSE], min_datasets = 10L)      # a subset with no row gives a row of 0 and NA
    data.frame(subset = nm, rows = nrow(R), `HAVEN rows < 0.90` = sum(R$coverage < 0.9 - 1e-9), chance = round(sum(R$chance), 1),
               `median interval VR` = round(stats::median(R$ivr_median), 3), `median VR` = round(stats::median(R$vr_median), 3),
               `true-variance rows < 0.90` = sum(R$true_var_coverage < 0.9 - 1e-9), check.names = FALSE)
  }))
}

## The working model's ratio against h/n, rows without null runs and at least 30 datasets.
sim_table_scaling <- function(D) {
  R <- sim_rows(D[!D$null_runs, , drop = FALSE], min_datasets = 30L)
  if (!nrow(R)) return(data.frame(note = "no row"))
  unp <- R$model %in% c("glm", "lm") & is.finite(R$coef_ratio) & R$coef_ratio > 0.3
  tb <- function(s, lab) data.frame(rows = lab, n = sum(s), `HAVEN closer than naive (%)` = round(100 * mean(abs(log(R$scaling_vr_median[s])) < abs(log(R$naive_scaling_vr[s]))), 0),
                                    `median abs log VR, HAVEN` = round(stats::median(abs(log(R$scaling_vr_median[s]))), 3),
                                    `median abs log VR, naive` = round(stats::median(abs(log(R$naive_scaling_vr[s]))), 3),
                                    `h/n > kappa(P) (%)` = round(100 * mean(R$naive_scaling_vr[s] > 1), 0), check.names = FALSE)
  rbind(tb(rep(TRUE, nrow(R)), "all"), tb(unp, "unpenalized, p/m_h > 0.3"), tb(!unp, "the rest"))
}

## HS against HAVEN, per row, on the same datasets: lines without null runs (null_runs = FALSE) or with them (TRUE).
## "target < L" is the share of datasets whose target lies below the interval's lower end, "target > U" above its upper end;
## IVR is the interval variance ratio against the same truth.
sim_table_hs <- function(D, null_runs) {
  R <- sim_rows(D[D$null_runs == null_runs, , drop = FALSE])
  if (!nrow(R)) return(data.frame(note = "no row"))
  r3 <- function(v) round(v, 3)
  data.frame(row = R$row, datasets = R$datasets,
             `HAVEN coverage` = r3(R$coverage), `HAVEN target < L` = r3(R$miss_high), `HAVEN target > U` = r3(R$miss_low), `HAVEN median IVR` = r3(R$ivr_median),
             `HS coverage` = r3(R$hs_coverage), `HS target < L` = r3(R$hs_miss_high), `HS target > U` = r3(R$hs_miss_low), `HS median IVR` = r3(R$hs_ivr_median),
             mark = R$mark, check.names = FALSE, stringsAsFactors = FALSE)
}

## Scaling variance ratio for unpenalized regression by p / m_h.
sim_table_complexity <- function(D) {
  R <- sim_rows(D[!D$null_runs & D$model %in% c("glm", "lm"), , drop = FALSE])
  if (!nrow(R)) return(data.frame(note = "no row"))
  R$band <- cut(R$coef_ratio, c(0, 0.1, 0.2, 0.25, 0.3, 0.5, Inf), right = TRUE)
  do.call(rbind, lapply(split(R, list(R$band, R$metric), drop = TRUE), function(x)
    data.frame(`p / m_h` = as.character(x$band[1]), metric = x$metric[1], rows = nrow(x), `median scaling VR` = round(stats::median(x$scaling_vr_median), 3),
               `median naive (h/n) / kappa(P)` = round(stats::median(x$naive_scaling_vr), 3), check.names = FALSE)))
}

## The working-model check over every line (one dataset, model and metric): lines whose estimate is more than 3 SDs from
## the synthetic datasets' full runs, lines whose working model's ridge sat at the null end of its path, and both.
sim_table_wm_check <- function(D) {
  D <- D[is.finite(D$estimate), , drop = FALSE]; f <- is.finite(D$wm_z) & abs(D$wm_z) > SIM_WM_Z
  data.frame(lines = nrow(D), `|z| > 3` = sum(f), `share |z| > 3` = round(mean(f), 4), `ridge at the null edge` = sum(D$ridge_null),
             `both` = sum(f & D$ridge_null), `rows marked` = length(unique(D$row[f & D$ridge_null])), check.names = FALSE)
}

## Datasets on which a model's fit to the full data failed, so that the cv_model of the same call built on the
## cell's template dataset was passed to haven() instead (sim_run_dataset()), per cell and model; every dataset of
## the cell counts, whether or not its lines exist.
sim_table_template <- function(D) {
  x <- unique(D[, c("key", "model", "index", "template")])
  sp <- split(x, paste(x$key, x$model))
  tb <- do.call(rbind, lapply(sp, function(z) data.frame(cell = z$key[1], model = z$model[1], datasets = nrow(z), template_fits = sum(z$template),
                                                         share = mean(z$template), stringsAsFactors = FALSE)))
  tb <- tb[order(tb$cell, tb$model), , drop = FALSE]; rownames(tb) <- NULL
  tb
}

## Print a table so it can be copied with its formatting (kableExtra in RStudio), plain text otherwise.
## A table with marked rows (column mark) gets the footnote.
sim_show <- function(tb, caption) {
  marked <- "mark" %in% names(tb) && any(tb$mark != "")
  if (interactive() && requireNamespace("kableExtra", quietly = TRUE)) {
    k <- kableExtra::kable_styling(kableExtra::kbl(tb, caption = caption, row.names = FALSE), full_width = FALSE)
    if (marked) k <- kableExtra::footnote(k, general = SIM_NOTE, general_title = "")
    print(k)
  } else { cat("\n==", caption, "==\n"); print(tb, row.names = FALSE); if (marked) cat(SIM_NOTE, "\n") }
  invisible(tb)
}
