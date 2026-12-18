## One run of the CV procedure -------------------------------------------------

## bound of the null rule for a binary outcome: a prediction p is inside it when 2e-6 < p < 1 - 2e-6
.NULL_LO <- 2e-6
## A training set with one class: no model can be fit there, so every model predicts the training prevalence
## clamped at 1e-5, with no fit attempted. The value lies inside the null rule's
## bound, so such a fold is a null fold; a separated fit, whose predictions saturate at the metric clamp 1e-6, is not.
.ONECLASS_EPS <- 1e-5
.oneclass_value <- function(ytr) if (ytr[1] == 1) 1 - .ONECLASS_EPS else .ONECLASS_EPS

## Fit one model on the training rows and predict the held-out rows, with the
## model's random numbers held fixed. Returns the predictions (NULL if the fit
## or the prediction failed or returned anything but finite numbers, one per
## held-out row), the fit's flags and the number of warnings.
.fit_predict <- function(model, x, y, tr, te, model_seed, binary = FALSE) {
  if (binary && length(tr) && all(y[tr] == y[tr][1]))
    return(list(p = rep(.oneclass_value(y[tr]), length(te)), rank_deficient = FALSE, not_converged = FALSE, n_warn = 0L))
  nw <- 0L
  wh <- function(w) { nw <<- nw + 1L; invokeRestart("muffleWarning") }
  .set_task_seed(model_seed)
  obj <- tryCatch(withCallingHandlers(model$fit(.rows(x, tr), y[tr], model_seed), warning = wh),
                  error = function(e) NULL)
  p <- NULL; flags <- NULL
  if (!is.null(obj)) {
    flags <- attr(obj, "cvvar_flags")
    .set_task_seed(model_seed)
    p <- tryCatch(withCallingHandlers(as.numeric(model$predict(obj, .rows(x, te))), warning = wh),
                  error = function(e) NULL)
    if (!is.null(p) && (length(p) != length(te) || !all(is.finite(p)))) p <- NULL
  }
  list(p = p, rank_deficient = isTRUE(flags[["rank_deficient"]]), not_converged = isTRUE(flags[["not_converged"]]), n_warn = nw)
}

## Rows of a matrix, a data frame, or any object with a `[` method for rows.
.rows <- function(x, i) if (is.matrix(x) || is.data.frame(x)) x[i, , drop = FALSE] else x[i]

## One run on N observations with the fold labels `folds` (1..K), every model
## on the same folds, every metric computed on its own from the same
## predictions.
##
## xs:      list, one prepared predictor input per model (N rows each)
## y:       numeric outcomes (0/1 for a binary outcome)
## models:  list of cv_model;  metrics: named list of cv_metric
## binary:  whether the outcome is binary (predictions are clamped for the null rule)
## contrib: keep the per-observation held-out contributions
##
## Returns, with one row per model and one column per metric where it applies:
##   est      the estimate (NA where undefined)
##   defined  whether the estimate exists: every fold returned finite predictions
##            and the metric is defined on them
##   s2       sample variance of the held-out contributions
##   null     the run is null: some fold's held-out predictions are constant
##            (O'Connell and Speiser, 2026); for a binary outcome at a value strictly
##            inside the clamp, so a separated fit whose
##            predictions all saturate is not taken for a constant fit; per model
##            and metric, since under leave-one-out the AUC comes from other fits
##   n_null, n_rank_deficient, n_not_converged, n_no_pred, n_warn: counts of folds
##   contrib  N x models x metrics array (if requested)
.cv_run <- function(xs, y, folds, models, metrics, model_seed, binary, contrib = FALSE, loo = FALSE) {
  if (loo) return(.cv_run_loo(xs, y, models, metrics, model_seed, binary, contrib))
  N <- length(y); K <- max(folds); L <- length(models); M <- length(metrics)
  mn <- vapply(models, `[[`, "", "name"); tn <- names(metrics)
  P <- matrix(NA_real_, N, L)
  cnt <- matrix(0L, L, 4L, dimnames = list(mn, c("n_rank_deficient", "n_not_converged", "n_no_pred", "n_warn")))
  ## folds whose training set has one class (binary outcome): the prevalence, no fit, for every model
  one <- logical(K)
  if (binary) { nk <- tabulate(folds, K); n1k <- tabulate(folds[y == 1], K); n1 <- sum(y == 1); trn <- N - nk; tr1 <- n1 - n1k
                one <- nk > 0 & trn > 0 & (tr1 == 0 | tr1 == trn) }
  for (k in which(one)) P[folds == k, ] <- if (n1 - n1k[k] > 0) 1 - .ONECLASS_EPS else .ONECLASS_EPS
  fr <- folds; if (any(one)) fr[folds %in% which(one)] <- 0L          # rows of those folds: trained on, never held out
  whole <- vapply(models, function(m) is.function(m$run), TRUE)       # models that run all folds in one call (C++)
  for (l in which(whole)) {
    r <- models[[l]]$run(xs[[l]], y, fr, K, model_seed); keep <- fr > 0L; P[keep, l] <- r$p[keep]
    for (j in colnames(cnt)) cnt[l, j] <- r[[j]]
  }
  ## models fit fold by fold that have one call for all the folds of a run (a forest through rangerfast's
  ## ranger_folds()): the predictions of the fold-by-fold calls, to the last bit. A NULL, an error, a warning or a
  ## prediction that is not a finite number leaves the model to the fold-by-fold calls below, which count them.
  batch <- logical(L); held <- fr > 0L
  if (any(held)) for (l in which(!whole)) if (is.function(models[[l]]$cv_predict)) {
    p <- tryCatch(withCallingHandlers(models[[l]]$cv_predict(xs[[l]], y, fr, model_seed), warning = function(w) stop(w)), error = function(e) NULL)
    if (is.numeric(p) && length(p) == N && all(is.finite(p[held]))) { P[held, l] <- p[held]; batch[l] <- TRUE }
  }
  for (k in which(!one)) {
    te <- which(folds == k); if (!length(te)) next
    tr <- which(folds != k)
    for (l in which(!whole & !batch)) {
      fp <- .fit_predict(models[[l]], xs[[l]], y, tr, te, model_seed)
      if (is.null(fp$p)) cnt[l, "n_no_pred"] <- cnt[l, "n_no_pred"] + 1L else P[te, l] <- fp$p
      cnt[l, "n_rank_deficient"] <- cnt[l, "n_rank_deficient"] + fp$rank_deficient
      cnt[l, "n_not_converged"] <- cnt[l, "n_not_converged"] + fp$not_converged
      cnt[l, "n_warn"] <- cnt[l, "n_warn"] + fp$n_warn
    }
  }
  ## R's generator is left as the fold-by-fold calls leave it: in the state after the last call of the last such model
  if (any(held) && any(!whole)) { ll <- max(which(!whole)); if (batch[ll] && is.function(models[[ll]]$cv_rng_end)) models[[ll]]$cv_rng_end(model_seed) }
  .score_run(P, y, folds, K, mn, metrics, binary, cnt, contrib)
}

## Metrics, contributions and null flags from the held-out predictions P (N x models). The built-in metrics are
## scored in C++ in one pass (src/metrics.cpp); a metric you define is scored in R.
.score_run <- function(P, y, folds, K, mn, metrics, binary, cnt, contrib) {
  N <- length(y); L <- ncol(P); M <- length(metrics); tn <- names(metrics)
  codes <- vapply(metrics, function(m) if (is.null(m$code)) 0L else as.integer(m$code), 0L)
  pars <- vapply(metrics, function(m) if (is.null(m$param) || is.na(m$param)) 0 else as.numeric(m$param), 0)
  r <- .score_run_cpp(P, as.numeric(y), as.integer(folds), as.integer(K), codes, pars, binary, contrib, .P_EPS,
                      if (binary) .NULL_LO else -Inf, if (binary) 1 - .NULL_LO else Inf)
  est <- r$est; s2 <- r$s2; def <- r$defined; nul <- r$null; nnull <- r$n_null
  dimnames(est) <- dimnames(s2) <- dimnames(def) <- dimnames(nul) <- dimnames(nnull) <- list(mn, tn)
  C <- if (contrib) { a <- r$contrib; dimnames(a) <- list(NULL, mn, tn); a } else NULL
  for (m in which(codes == 0L)) for (l in seq_len(L)) {
    p <- P[, l]; if (anyNA(p)) next
    rr <- metrics[[m]]$eval(y, p, folds, K)
    if (!isTRUE(rr$defined)) next
    est[l, m] <- rr$estimate; def[l, m] <- TRUE; s2[l, m] <- .vfin(rr$contrib)
    if (contrib) C[, l, m] <- rr$contrib
  }
  cc <- function(j) stats::setNames(cnt[, j], mn)
  list(est = est, defined = def, s2 = s2, null = nul, n_null = nnull,
       n_rank_deficient = cc("n_rank_deficient"), n_not_converged = cc("n_not_converged"),
       n_no_pred = cc("n_no_pred"), n_warn = cc("n_warn"), contrib = C)
}

## sample variance of the finite values, NA with fewer than three
.vfin <- function(x) { x <- x[is.finite(x)]; if (length(x) < 3L) NA_real_ else stats::var(x) }

## Leave-one-out, with leave-pair-out for pairwise metrics. Each fit predicts
## its held-out observation(s) and its training rows; the fit is null when all
## of these predictions are equal, for a binary outcome inside the clamp.
## Models with C++ fits run in the block engine (loo_block() in src/engine.cpp), every fit and pair in C++; the others
## (and every model under options(cvvar.engine = FALSE), or with a metric you define) in .cv_run_loo_r().
.cv_run_loo <- function(xs, y, models, metrics, model_seed, binary, contrib) {
  codes <- vapply(metrics, function(m) if (is.null(m$code)) 0L else as.integer(m$code), 0L)
  cpp <- vapply(models, function(m) !is.null(m$cpp), TRUE) & all(codes > 0L) & !isFALSE(getOption("cvvar.engine"))
  if (!any(cpp)) return(.cv_run_loo_r(xs, y, models, metrics, model_seed, binary, contrib))
  a <- .cv_run_loo_engine(xs[cpp], y, models[cpp], metrics, model_seed, binary, contrib)
  if (all(cpp)) return(a)
  b <- .cv_run_loo_r(xs[!cpp], y, models[!cpp], metrics, model_seed, binary, contrib)
  ord <- order(c(which(cpp), which(!cpp))); mn <- vapply(models, `[[`, "", "name"); tn <- names(metrics)
  out <- list()
  for (f in c("est", "defined", "s2", "null", "n_null")) { v <- rbind(a[[f]], b[[f]])[ord, , drop = FALSE]; dimnames(v) <- list(mn, tn); out[[f]] <- v }
  for (f in c("n_rank_deficient", "n_not_converged", "n_no_pred", "n_warn")) out[[f]] <- stats::setNames(c(a[[f]], b[[f]])[ord], mn)
  out$contrib <- if (contrib) { C <- array(NA_real_, c(length(y), length(models), length(metrics)), list(NULL, mn, tn))
                                C[, cpp, ] <- a$contrib; C[, !cpp, ] <- b$contrib; C } else NULL
  out
}

## The engine's leave-one-out and leave-pair-out: the dataset as one block of n rows.
.cv_run_loo_engine <- function(xs, y, models, metrics, model_seed, binary, contrib) {
  N <- length(y); L <- length(models); M <- length(metrics)
  d2 <- list(vapply(models, `[[`, "", "name"), names(metrics))
  codes <- vapply(metrics, function(m) as.integer(m$code), 0L)
  params <- vapply(metrics, function(m) if (is.null(m$param) || is.na(m$param)) 0 else as.numeric(m$param), 0)
  specs <- unname(lapply(models, function(m) c(m$cpp, list(seed = model_seed))))
  z <- .cv_blocks_cpp(specs, unname(xs), as.numeric(y), matrix(seq_len(N), N, 1L), 1L, as.integer(N), 1L, matrix(1L, 1L, 1L), as.integer(N), FALSE,
                      codes, params, binary, .P_EPS, if (binary) .NULL_LO else -Inf, if (binary) 1 - .NULL_LO else Inf, .ONECLASS_EPS,
                      if (contrib) 1L else 0L, FALSE, matrix(0L, 0L, 0L), TRUE)
  out <- list()
  for (f in c("est", "defined", "s2", "null", "n_null")) out[[f]] <- matrix(z[[f]], L, M, dimnames = d2)
  for (f in c("n_rank_deficient", "n_not_converged", "n_no_pred", "n_warn")) out[[f]] <- stats::setNames(z[[f]], d2[[1]])
  out$contrib <- if (contrib) array(z$contrib, c(N, L, M), c(list(NULL), d2)) else NULL
  out
}

.cv_run_loo_r <- function(xs, y, models, metrics, model_seed, binary, contrib) {
  N <- length(y); L <- length(models); M <- length(metrics)
  mn <- vapply(models, `[[`, "", "name"); tn <- names(metrics)
  kinds <- vapply(metrics, `[[`, "", "kind")
  is_const <- function(p) { if (binary) { p <- .clamp_prob(p); length(p) > 1L && all(p == p[1]) && p[1] > .NULL_LO && p[1] < 1 - .NULL_LO } else length(p) > 1L && all(p == p[1]) }
  est <- s2 <- matrix(NA_real_, L, M, dimnames = list(mn, tn)); def <- matrix(FALSE, L, M, dimnames = list(mn, tn))
  nul <- matrix(NA, L, M, dimnames = list(mn, tn)); nnull <- matrix(NA_integer_, L, M, dimnames = list(mn, tn))
  cnt <- matrix(0L, L, 4L, dimnames = list(mn, c("n_rank_deficient", "n_not_converged", "n_no_pred", "n_warn")))
  C <- if (contrib) array(NA_real_, c(N, L, M), dimnames = list(NULL, mn, tn)) else NULL
  add <- function(l, fp) { cnt[l, "n_rank_deficient"] <<- cnt[l, "n_rank_deficient"] + fp$rank_deficient
    cnt[l, "n_not_converged"] <<- cnt[l, "n_not_converged"] + fp$not_converged; cnt[l, "n_warn"] <<- cnt[l, "n_warn"] + fp$n_warn
    if (is.null(fp$p)) cnt[l, "n_no_pred"] <<- cnt[l, "n_no_pred"] + 1L }
  for (l in seq_len(L)) {
    if (any(kinds == "unit")) {
      oof <- rep(NA_real_, N); nf <- 0L; ok <- TRUE
      for (i in seq_len(N)) {
        tr <- seq_len(N)[-i]; fp <- .fit_predict(models[[l]], xs[[l]], y, tr, c(i, tr), model_seed, binary); add(l, fp)
        if (is.null(fp$p)) { ok <- FALSE; next }
        oof[i] <- fp$p[1]; nf <- nf + is_const(fp$p)
      }
      for (m in which(kinds == "unit")) {
        nnull[l, m] <- nf; nul[l, m] <- nf > 0L
        if (!ok) next
        r <- metrics[[m]]$eval(y, oof, seq_len(N), N)
        if (!isTRUE(r$defined)) next
        est[l, m] <- r$estimate; def[l, m] <- TRUE; s2[l, m] <- .vfin(r$contrib); if (contrib) C[, l, m] <- r$contrib
      }
    }
    codes <- vapply(metrics, function(m) if (is.null(m$code)) 0L else as.integer(m$code), 0L)
    if (any(codes == 27L)) {                       # PR-AUC: a fit without case i and observation j for every such pair
      cases <- which(y == 1); cmp <- matrix(1, length(cases), N); nf <- 0L; ok <- length(cases) > 0L
      for (a in seq_along(cases)) for (j in seq_len(N)) {
        i <- cases[a]; if (j == i) next; tr <- seq_len(N)[-c(i, j)]
        fp <- .fit_predict(models[[l]], xs[[l]], y, tr, c(i, j, tr), model_seed, binary); add(l, fp)
        if (is.null(fp$p)) { ok <- FALSE; next }
        p <- .clamp_prob(fp$p[1:2]); cmp[a, j] <- as.numeric(p[2] >= p[1]); nf <- nf + is_const(fp$p)
      }
      for (m in which(codes == 27L)) {
        nnull[l, m] <- nf; nul[l, m] <- nf > 0L
        if (!ok) next
        r <- .prauc_lpo_cpp(cmp, as.integer(cases), as.numeric(y))
        est[l, m] <- r$estimate; def[l, m] <- TRUE; s2[l, m] <- .vfin(r$contrib); if (contrib) C[, l, m] <- r$contrib
      }
    }
    if (any(kinds == "pairwise" & codes != 27L)) {
      cases <- which(y == 1); controls <- which(y == 0)
      conc <- matrix(NA_real_, length(cases), length(controls)); nf <- 0L; ok <- length(cases) > 0L && length(controls) > 0L
      for (a in seq_along(cases)) for (b in seq_along(controls)) {
        i <- cases[a]; j <- controls[b]; tr <- seq_len(N)[-c(i, j)]
        fp <- .fit_predict(models[[l]], xs[[l]], y, tr, c(i, j, tr), model_seed, binary); add(l, fp)
        if (is.null(fp$p)) { ok <- FALSE; next }
        p <- .clamp_prob(fp$p[1:2]); conc[a, b] <- if (p[1] > p[2]) 1 else if (p[1] == p[2]) 0.5 else 0
        nf <- nf + is_const(fp$p)
      }
      for (m in which(kinds == "pairwise" & codes != 27L)) {
        nnull[l, m] <- nf; nul[l, m] <- nf > 0L
        if (!ok) next
        th <- mean(conc); H <- conc - th; psi <- numeric(N); psi[cases] <- rowSums(H); psi[controls] <- colSums(H)
        cm <- psi / (length(cases) * length(controls)) * N
        e <- th; if (codes[m] == 15L) { e <- 2 * th - 1; cm <- 2 * cm } else if (codes[m] == 16L) { e <- 1 - th; cm <- -cm }
        est[l, m] <- e; def[l, m] <- TRUE; s2[l, m] <- .vfin(cm); if (contrib) C[, l, m] <- cm
      }
    }
  }
  cc <- function(j) stats::setNames(cnt[, j], mn)
  list(est = est, defined = def, s2 = s2, null = nul, n_null = nnull,
       n_rank_deficient = cc("n_rank_deficient"), n_not_converged = cc("n_not_converged"),
       n_no_pred = cc("n_no_pred"), n_warn = cc("n_warn"), contrib = C)
}
