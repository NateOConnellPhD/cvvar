## =================================================================================================
## Tables of the simulation section of the HAVEN paper (O'Connell and Speiser, 2026, Efficient estimation of cross-validation variance),
## compiled from the dataset files and truth files in the output folder.
## Every row is a cell, a model, a metric and an estimator, and is reported on its own, never pooled.
## The procedure of a model in a cell is R0 runs of K-fold CV (sim_R0()). V_{n,R0} and V_{h,R0} are the true variances
## of that procedure at n and at the half. Estimators:
##   two-run   two-repetition HAVEN: two runs on each half and synthetic dataset, squares corrected (every cell)
##   direct    direct HAVEN: all R0 runs on each half and synthetic dataset (the models and sizes of sim_direct()),
##             from the same fits as the two-run estimate on those datasets
##   one run   leave-one-out: the procedure has one run, and the two coincide
## Quantities scored against the truth:
##   variance ratio          V_HAVEN / V_{n,R0}: its mean, its median, the mean of its square root (the SE ratio) and
##                           the relative root mean squared error of the variance estimate
##   coverage                of the target R by the interval, with both miss rates. The interval uses the derived
##                           critical value (cvvar 0.0.0.9011: every estimator; 0.0.0.9010: the two-run lines);
##                           coverage_t is the coverage of the same line's interval at the t quantile of its working
##                           degrees of freedom.
##   interval variance ratio {(U - L) / (2 * 1.96)}^2 / V_{n,R0}
##   scaling variance ratio  kappa-hat / kappa(P) with kappa(P) = V_{n,R0} / V_{h,R0}, and the naive (h / n) / kappa(P)
##   HS                      (h / n) W with HAVEN's degrees of freedom and interval (cvvar:::.hs_line()):
##                           coverage, miss rates and interval variance ratio next to HAVEN's, on the same datasets
##   true-variance interval  the reported estimate +- 1.96 sqrt(V_{n,R0})
## A line with no variance (W or the working model's variance not positive, or an undefined run) is counted per row as
## unavailable, with its reason; it is never dropped silently. null_runs marks a line with a null run (some fold with
## constant held-out predictions) on the full data or on a half; such fits enter the estimate like any other.
## =================================================================================================

SIM_Z <- stats::qnorm(0.975)
## Rows with a dataset whose working-model check fired (|wm_z| > 3) with the working model's ridge at the null end of its
## path are kept and marked (Nate, December 9).
SIM_WM_Z <- 3
SIM_NOTE <- "\u2020 at a selection threshold; working model at the null"

## One line per dataset, model, metric and estimator. With rescore = TRUE every dataset is scored again from its stored
## runs with the installed cvvar (haven_score() at the dataset's B and R_Q), instead of read from the lines stored when
## it ran; on `workers` forked copies of this R session where the system has them (Mac, Linux), else in this session.
sim_collect <- function(dir, rescore = FALSE, workers = 1L) {
  fs <- list.files(file.path(dir, "datasets"), pattern = "\\.rds$", full.names = TRUE)
  if (!length(fs)) return(NULL)
  truth <- new.env()
  one_file <- function(f) {
    x <- readRDS(f); key <- x$key
    if (is.null(x$groups)) stop("The dataset file ", basename(f), " was made before cvvar 0.0.0.9004. Use a new output folder.", call. = FALSE)
    if (is.null(truth[[key]])) { tf <- sim_truth_file(dir, key); assign(key, if (file.exists(tf)) readRDS(tf) else NA, envir = truth) }
    tr <- truth[[key]]
    do.call(rbind, lapply(x$groups, function(g) {
      rr <- g$haven$runs; edge <- rr$working_model$ridge$edge
      if (is.list(tr) && !all(tr$R0[g$models] == g$R0)) stop("The truth file of ", key, " was made for other numbers of runs than its datasets. ",
                                                              "Delete the folder `truth` (keep `truth_batches`) and run the driver again.", call. = FALSE)
      sc <- function(L) if (rescore) suppressWarnings(cvvar::haven_score(rr, B = x$B, RQ = x$RQ, aux_runs = L)) else NULL
      scores <- list()
      scores[[if (g$R0 == 1L) "one run" else if (g$aux_runs > 2L) "direct" else "two-run"]] <- if (rescore) sc(NULL) else g$haven[c("lines", "details")]
      if (g$aux_runs > 2L) scores[["two-run"]] <- if (rescore) sc(2L) else g$two_run[c("lines", "details")]
      do.call(rbind, lapply(names(scores), function(est) {
        L <- scores[[est]]$lines; det <- scores[[est]]$details
        term <- function(nm) vapply(det, function(z) if (is.null(z$df_terms)) NA_real_ else z$df_terms[[nm]], 0)
        d <- data.frame(key = key, arm = x$cell$arm, part = x$cell$part, n = x$cell$n, h = rr$h, index = x$index, model = L$model, metric = L$metric,
                        estimator = est, R0 = g$R0, aux_runs = L$aux_runs, row = paste(key, L$model, L$metric), estimate = L$estimate, V = L$variance,
                        lower = sim_issued_or_flagged(L$lower, L$lower_flagged), upper = sim_issued_or_flagged(L$upper, L$upper_flagged), df = L$df, scale = L$scale,
                        theta = if (is.null(L$theta)) NA_real_ else L$theta, exists = L$exists, reason = L$reason, null_runs = L$null_runs %in% TRUE,
                        null_fit = sim_null_fit(rr, L), withheld = if (is.null(L$interval)) FALSE else L$interval %in% "withheld",
                        ## the interval at the t quantile, the critical value and the share of the mean squared half difference
                        ## removed by the run correction; lines stored before cvvar 0.0.0.9010 hold the t interval alone
                        lower_t = if (is.null(L$lower_t)) L$lower else L$lower_t, upper_t = if (is.null(L$upper_t)) L$upper else L$upper_t,
                        crit = if (is.null(L$crit)) NA_real_ else L$crit, interval = if (is.null(L$interval)) "t" else L$interval,
                        run_share = if (is.null(L$run_share)) NA_real_ else L$run_share,
                        W = L$W, kappa = L$kappa, split_noise = L$split_noise, coef_ratio = L$coef_ratio,
                        mc_W = term("monte_carlo_W"), mc_kappa = term("monte_carlo_kappa"), sampling = term("sampling_W"),
                        minutes = x$minutes, group_minutes = g$minutes, template = L$model %in% x$full_data_fit_failed, wm_z = L$wm_z,
                        ridge_null = identical(edge, "null"), stringsAsFactors = FALSE)
        ## the working model that made the line, and the products its mean holds (wm_haven(expand = TRUE))
        ex <- rr$working_model$expand
        d$wm <- if (is.null(x$wm)) "haven" else x$wm; d$wm_terms <- if (is.null(ex)) NA_integer_ else nrow(ex$pairs); d$wm_search <- if (is.null(ex)) NA_character_ else ex$status
        ## and the covariance mixture of its covariates (wm_haven(mixture = TRUE)): pairs entered, amplitude, status
        mx <- rr$working_model$xgen$mix
        d$wm_mix_pairs <- if (is.null(mx)) NA_integer_ else if (is.null(mx$steps)) 0L else nrow(mx$steps)
        d$wm_mix_amplitude <- if (is.null(mx) || is.null(mx$amplitude)) NA_real_ else mx$amplitude; d$wm_mix <- if (is.null(mx)) NA_character_ else mx$status
        hsl <- lapply(det, function(z) cvvar:::.hs_line(rr, z))
        hsf <- function(f) vapply(hsl, function(z) if (is.null(z)) NA_real_ else z[[f]], 0)
        d$hs <- hsf("variance"); d$hs_df <- hsf("df"); d$hs_lower <- hsf("lower"); d$hs_upper <- hsf("upper")
        d$hs_scale <- vapply(hsl, function(z) if (is.null(z)) NA_character_ else z$scale, "")
        if (is.list(tr)) {
          ij <- cbind(d$model, d$metric)
          d$truth_V <- tr$V_nR0[ij]; d$target <- tr$target[ij]; d$kappa_P <- tr$kappa_P[ij]; d$truth_V1 <- tr$V_n[ij]; d$truth_N <- tr$N_n[ij]
        } else d$truth_V <- d$target <- d$kappa_P <- d$truth_V1 <- d$truth_N <- NA_real_
        d
      }))
    }))
  }
  out <- if (workers > 1L && .Platform$OS.type == "unix") {
    options(future.fork.enable = TRUE); old <- future::plan(future::multicore, workers = workers); on.exit(future::plan(old), add = TRUE)
    future.apply::future_lapply(fs, one_file, future.seed = NULL, future.chunk.size = 20L)
  } else lapply(fs, one_file)
  D <- do.call(rbind, out); rownames(D) <- NULL
  D
}

## chance that a row of d datasets shows coverage below 0.90 when the true coverage is 0.95
sim_chance <- function(d) stats::pbinom(ceiling(0.9 * d) - 1, d, 0.95)

## Null fits. A line is flagged (null_fit) when some fold of its reported cross-validation had constant held-out
## predictions; it is read from the stored runs, so it is there for lines scored by any version. Coverage is reported
## over the unflagged lines, with the share flagged and the coverage of the flagged lines beside it; variance ratios are
## over every line with a variance. Where a flagged line's interval is withheld (R squared, see ?haven_score) the
## interval that was not issued is kept as lower_flagged and upper_flagged, and the tables use it for the flagged lines.
sim_issued_or_flagged <- function(issued, flagged) if (is.null(flagged)) issued else ifelse(is.na(issued) & !is.na(flagged), flagged, issued)
sim_null_fit <- function(rr, L) {
  nf <- rr$full$null
  if (is.null(nf)) return(rep(FALSE, nrow(L)))
  vapply(seq_len(nrow(L)), function(i) any(nf[, L$model[i], L$metric[i]] %in% TRUE), NA)
}

## Per row and estimator: coverage, miss rates, variance ratios (mean, median, SE ratio, relative RMSE), degrees of
## freedom, and the lines with no variance.
sim_rows <- function(D, min_datasets = 1L, unflagged_only = TRUE) {
  id <- paste(D$row, D$estimator, sep = " | ")
  un <- tapply(!D$exists, id, sum)                                             # lines with no variance, per row and estimator
  why <- tapply(seq_len(nrow(D)), id, function(i) { r <- D$reason[i][!D$exists[i]]; if (length(r)) names(sort(table(r), decreasing = TRUE))[1] else "" })
  D <- D[D$exists & is.finite(D$truth_V) & D$truth_V > 0, , drop = FALSE]; id <- paste(D$row, D$estimator, sep = " | ")
  sp <- split(D, factor(id, unique(id)))
  one <- function(x) {
    nf <- x$null_fit %in% TRUE; u <- if (unflagged_only) !nf else rep(TRUE, nrow(x))        # u: the lines whose coverage is reported
    cover <- x$lower <= x$target & x$target <= x$upper
    tv <- abs(x$estimate - x$target) <= SIM_Z * sqrt(x$truth_V)
    vr <- x$V / x$truth_V
    ivr <- ((x$upper - x$lower) / (2 * SIM_Z))^2 / x$truth_V
    cover_t <- x$lower_t <= x$target & x$target <= x$upper_t
    hivr <- ((x$hs_upper - x$hs_lower) / (2 * SIM_Z))^2 / x$truth_V
    data.frame(row = x$row[1], estimator = x$estimator[1], key = x$key[1], arm = x$arm[1], part = x$part[1], n = x$n[1], model = x$model[1], metric = x$metric[1],
               R0 = x$R0[1], aux_runs = x$aux_runs[1], split_share = x$truth_N[1] / x$truth_V1[1],
               datasets = nrow(x), unflagged = sum(!nf), flagged_share = mean(nf), coverage = mean(cover[u]), coverage_flagged = if (any(nf)) mean(cover[nf]) else NA_real_, coverage_all = mean(cover),
               miss_low = mean((x$upper < x$target)[u]), miss_high = mean((x$lower > x$target)[u]),
               coverage_t = mean(cover_t[u], na.rm = TRUE), width_ratio = stats::median(((x$upper - x$lower) / (x$upper_t - x$lower_t))[u], na.rm = TRUE),
               crit_median = stats::median(x$crit, na.rm = TRUE), run_share_median = stats::median(x$run_share, na.rm = TRUE),
               derived_lines = sum(x$interval %in% c("derived", "cross-run")),
               vr_mean = mean(vr), vr_median = stats::median(vr), se_ratio_mean = mean(sqrt(vr)), rel_rmse = sqrt(mean((vr - 1)^2)),
               ivr_median = stats::median(ivr[is.finite(ivr)]), df_mean = mean(x$df), df_median = stats::median(x$df),
               hs_vr_median = stats::median(x$hs / x$truth_V), true_var_coverage = mean(tv),
               hs_coverage = mean(x$hs_lower <= x$target & x$target <= x$hs_upper), hs_miss_low = mean(x$hs_upper < x$target),
               hs_miss_high = mean(x$hs_lower > x$target), hs_ivr_median = stats::median(hivr[is.finite(hivr)]),
               scaling_vr_median = stats::median(x$kappa / x$kappa_P), naive_scaling_vr = (x$h[1] / x$n[1]) / x$kappa_P[1],
               null_share = mean(x$null_runs), template_datasets = sum(x$template), coef_ratio = x$coef_ratio[1],
               chance = sim_chance(sum(u)), wm_flag_share = mean(is.finite(x$wm_z) & abs(x$wm_z) > SIM_WM_Z), ridge_null_share = mean(x$ridge_null),
               mark = if (any(is.finite(x$wm_z) & abs(x$wm_z) > SIM_WM_Z & x$ridge_null)) "\u2020" else "", stringsAsFactors = FALSE)
  }
  if (!length(sp)) { z <- one(D)[0, , drop = FALSE]; z$unavailable <- integer(0); z$unavailable_reason <- character(0); return(z) }   # no line: a table of no rows, with every column
  R <- do.call(rbind, lapply(sp, one)); k <- paste(R$row, R$estimator, sep = " | ")
  R$unavailable <- as.integer(un[k]); R$unavailable_reason <- as.character(why[k]); rownames(R) <- NULL
  R <- R[R$datasets >= min_datasets, , drop = FALSE]
  ## a row's coverage is reported when at least min_datasets of its lines enter it (its unflagged lines, by default)
  few <- (if (unflagged_only) R$unflagged else R$datasets) < min_datasets
  R[few, c("coverage", "miss_low", "miss_high", "coverage_t", "width_ratio")] <- NA_real_; R$chance[few] <- 0
  R
}

## Coverage and variance ratios by estimator and by whether the line has a null fit (each subset over its own lines). A line is one dataset of a row. A
## row enters a subset when at least ten of its datasets fall in it. The ratios are averaged over the subset's rows.
sim_table_scenarios <- function(D) {
  D <- D[D$exists & is.finite(D$truth_V) & D$truth_V > 0, , drop = FALSE]
  do.call(rbind, lapply(unique(D$estimator), function(est) {
    De <- D[D$estimator == est, , drop = FALSE]
    cls <- list(`no null fit` = !De$null_fit, `null fit` = De$null_fit, `all lines` = rep(TRUE, nrow(De)))
    do.call(rbind, lapply(names(cls), function(nm) {
      R <- sim_rows(De[cls[[nm]], , drop = FALSE], min_datasets = 10L, unflagged_only = FALSE)      # a subset with no row gives a row of 0 and NA
      data.frame(estimator = est, subset = nm, rows = nrow(R), `rows < 0.90` = sum(R$coverage < 0.9 - 1e-9, na.rm = TRUE), chance = round(sum(R$chance), 1),
                 `mean coverage` = round(mean(R$coverage, na.rm = TRUE), 3), `mean VR` = round(mean(R$vr_mean), 3), `mean SE ratio` = round(mean(R$se_ratio_mean), 3),
                 `median interval VR` = round(stats::median(R$ivr_median), 3), `true-variance rows < 0.90` = sum(R$true_var_coverage < 0.9 - 1e-9), check.names = FALSE)
    }))
  }))
}

## Direct HAVEN against two-repetition HAVEN, row by row, on the datasets where both have a variance: the same fits,
## the first two runs of each half and synthetic dataset against all R0. Lines with no variance are counted for each.
## Coverage is over the lines with no null fit; `flagged` counts the others.
sim_table_paired <- function(D) {
  both <- intersect(unique(D$row[D$estimator == "direct"]), unique(D$row[D$estimator == "two-run"]))
  if (!length(both)) return(data.frame(note = "no row has both estimators"))
  D <- D[D$row %in% both & is.finite(D$truth_V) & D$truth_V > 0, , drop = FALSE]
  r3 <- function(v) round(v, 3)
  do.call(rbind, lapply(split(D, factor(D$row, unique(D$row))), function(x) {
    a <- x[x$estimator == "direct", ]; b <- x[x$estimator == "two-run", ]; b <- b[match(a$index, b$index), ]
    ok <- a$exists & b$exists; if (!any(ok)) return(NULL)
    st <- function(z) { vr <- z$V[ok] / z$truth_V[ok]; c(mean(vr), mean(sqrt(vr)), sqrt(mean((vr - 1)^2)), mean((z$lower <= z$target & z$target <= z$upper)[ok & !(a$null_fit %in% TRUE)]), stats::median(z$df[ok]),
                          mean((z$lower_t <= z$target & z$target <= z$upper_t)[ok & !(a$null_fit %in% TRUE)])) }
    sa <- st(a); sb <- st(b)
    data.frame(row = x$row[1], n = x$n[1], model = x$model[1], metric = x$metric[1], R0 = a$R0[1], split_share = r3(x$truth_N[1] / x$truth_V1[1]), datasets = sum(ok), flagged = sum(ok & a$null_fit %in% TRUE),
               `direct mean VR` = r3(sa[1]), `two-run mean VR` = r3(sb[1]), `direct SE ratio` = r3(sa[2]), `two-run SE ratio` = r3(sb[2]),
               `direct rel RMSE` = r3(sa[3]), `two-run rel RMSE` = r3(sb[3]), `direct coverage` = r3(sa[4]), `two-run coverage` = r3(sb[4]),
               `direct coverage, t` = r3(sa[6]), `two-run coverage, t` = r3(sb[6]),
               `direct median df` = round(sa[5], 1), `two-run median df` = round(sb[5], 1),
               `direct unavailable` = sum(!a$exists), `two-run unavailable` = sum(!b$exists), check.names = FALSE, stringsAsFactors = FALSE)
  }))
}

## The derived critical value against the t quantile, row by row and estimator: coverage of the same lines under
## each, the median ratio of the two interval widths, the median critical value and the median share of the mean
## squared half difference that the run correction removes (0 for direct HAVEN). A row is a cell, a model and a metric;
## its n, its procedure's runs and its split share (one run's split noise over its variance, from the truth) come with
## it. Lines with no variance are counted. Lines stored by an earlier cvvar and not scored again hold the interval of
## that version: `lines at the derived value` counts the lines whose interval is at the derived value.
sim_table_critical <- function(D) {
  R <- sim_rows(D)
  if (!nrow(R)) return(data.frame(note = "no row"))
  r3 <- function(v) round(v, 3)
  R <- R[order(R$part, R$estimator, R$n, R$model, R$metric, R$key), , drop = FALSE]
  data.frame(row = R$row, estimator = R$estimator, n = R$n, model = R$model, metric = R$metric, R0 = R$R0, split_share = r3(R$split_share), datasets = R$datasets, unflagged = R$unflagged, `flagged share` = r3(R$flagged_share),
             `lines at the derived value` = R$derived_lines, `coverage, derived` = r3(R$coverage), `coverage, t` = r3(R$coverage_t), `coverage, flagged` = r3(R$coverage_flagged),
             `target < L` = r3(R$miss_high), `target > U` = r3(R$miss_low), `median width ratio` = r3(R$width_ratio),
             `median critical value` = r3(R$crit_median), `median run share u` = r3(R$run_share_median), `mean VR` = r3(R$vr_mean),
             unavailable = R$unavailable, mark = R$mark, check.names = FALSE, stringsAsFactors = FALSE)
}
## The same comparison by estimator, model and metric over the rows of a table of rows (sim_rows()): the mean over rows
## of each coverage, the rows below 0.90 and the rows above 0.985 under each. Rows are never pooled into one number
## across models.
sim_table_critical_summary <- function(D) {
  R <- sim_rows(D, min_datasets = 10L)
  if (!nrow(R)) return(data.frame(note = "no row"))
  r3 <- function(v) round(v, 3); mn <- function(v) if (all(is.na(v))) NA_real_ else min(v, na.rm = TRUE)
  R <- R[order(R$estimator), , drop = FALSE]; id <- paste(R$estimator, R$model, R$metric)
  sp <- split(R, factor(id, unique(id)))
  out <- do.call(rbind, lapply(sp, function(x) data.frame(estimator = x$estimator[1], model = x$model[1], metric = x$metric[1], rows = nrow(x), datasets = sum(x$datasets), unflagged = sum(x$unflagged), `flagged share` = r3(1 - sum(x$unflagged) / sum(x$datasets)), `rows with coverage` = sum(!is.na(x$coverage)),
    `mean coverage, derived` = r3(mean(x$coverage, na.rm = TRUE)), `mean coverage, t` = r3(mean(x$coverage_t, na.rm = TRUE)),
    `lowest row, derived` = r3(mn(x$coverage)), `lowest row, t` = r3(mn(x$coverage_t)),
    `rows < 0.90, derived` = sum(x$coverage < 0.9 - 1e-9, na.rm = TRUE), `rows < 0.90, t` = sum(x$coverage_t < 0.9 - 1e-9, na.rm = TRUE),
    `rows > 0.985, derived` = sum(x$coverage > 0.985, na.rm = TRUE), `rows > 0.985, t` = sum(x$coverage_t > 0.985, na.rm = TRUE),
    `median width ratio` = r3(stats::median(x$width_ratio, na.rm = TRUE)), `median run share u` = r3(stats::median(x$run_share_median, na.rm = TRUE)),
    check.names = FALSE, stringsAsFactors = FALSE)))
  rownames(out) <- NULL; out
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
  R <- sim_rows(D[D$null_runs == null_runs, , drop = FALSE], unflagged_only = FALSE)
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

## Null fits in the reported cross-validation, over the lines with a variance and an interval (issued or withheld): the
## share of lines flagged, the coverage of the unflagged lines, of the flagged lines and of all lines, and the number
## of intervals withheld. By estimator, model, metric and n, listing the groups with a flagged line; with
## `by_n = FALSE`, by estimator and metric over every line.
sim_table_null_fit <- function(D, by_n = TRUE) {
  D <- D[D$exists & is.finite(D$truth_V) & D$truth_V > 0 & !is.na(D$lower) & !is.na(D$upper), , drop = FALSE]
  if (!nrow(D)) return(data.frame(note = "no line"))
  D$cover <- D$lower <= D$target & D$target <= D$upper
  id <- if (by_n) paste(D$estimator, D$model, D$metric, sprintf("%07d", D$n)) else paste(D$estimator, D$metric)
  pc <- function(v) if (length(v)) round(100 * mean(v), 1) else NA_real_
  out <- do.call(rbind, lapply(split(D, factor(id, sort(unique(id)))), function(x) {
    f <- x$null_fit %in% TRUE
    data.frame(estimator = x$estimator[1], model = x$model[1], metric = x$metric[1], n = x$n[1], lines = nrow(x), `flagged, %` = pc(f),
               `coverage unflagged, %` = pc(x$cover[!f]), `coverage flagged, %` = pc(x$cover[f]), `coverage all, %` = pc(x$cover),
               `intervals withheld` = sum(x$withheld %in% TRUE), check.names = FALSE, stringsAsFactors = FALSE)
  }))
  rownames(out) <- NULL
  if (by_n) out[out[["flagged, %"]] > 0, , drop = FALSE] else out[, setdiff(names(out), c("model", "n")), drop = FALSE]
}
