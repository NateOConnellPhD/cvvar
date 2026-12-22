## Depth beyond 2: the depth-4 estimate and the check of depth two -----------------
##
## The depth-4 estimate of O'Connell and Speiser, 2026. Layer 1 is the half (two blocks per
## sweep); layers 2 and 3 are the stored lower layers.

## Per layer: the statistic W_k, the working model's ratio and its pieces, and
## the per-sweep and per-synthetic-dataset contributions to their Monte Carlo
## error. NULL when some block or synthetic run of the layer is undefined.
##
## Scored from Lr runs on each block of a procedure of R0 runs (Cross-run), a block's estimate is the mean of its Lr
## runs, and the variance of such means over a layer's disjoint blocks overstates that of the procedure as run by
## cc = 1 / Lr - 1 / R0 times the split noise at the block size. As at the half (.line_inputs()), the sample variance
## of a block's Lr runs is unbiased for that split noise given the block: cw is cc times its mean over the blocks of
## a sweep, taken off the sweep's value; cF and cB are the same for a synthetic dataset's full-size runs and for its
## blocks at this layer, taken off the numerator and the denominator of the ratio (.ratio_jack()).
##
## null_data, null_wm: how often the stored runs on a block hold a null fit, over the data's blocks at this layer and
## over the working model's.
.layer_pieces <- function(runs, l, m, k, Sk, RQ, Lr = .aux_of(runs)) {
  sw <- runs$sweeps[[k]]; a <- sw$block_size; Bk <- sw$blocks; sy <- runs$synthetic; idx <- seq_len(RQ); s <- seq_len(Sk)
  Lg <- .aux_of(runs); cc <- if (Lg > 1L) 1 / Lr - 1 / runs$R else 0; q <- seq_len(Lr)
  lay <- if (k > 1L) sy$layers[[k - 1L]]
  cF <- cB <- numeric(0)
  if (cc == 0) {
    E <- matrix(sw$est[s, , l, m], Sk, Bk); cw <- 0
    Rs <- sy$full_est[idx, l, m]
    Bl <- if (k == 1L) matrix(sy$half_est[idx, , l, m], RQ, 2L) else matrix(lay$est[idx, , l, m], RQ, Bk)
  } else {
    Er <- array(sw$est_runs[s, , l, m, q], c(Sk, Bk, Lr)); E <- rowMeans(Er, dims = 2L)
    cw <- cc * rowMeans(matrix(.row_var_cpp(matrix(Er, Sk * Bk, Lr)), Sk, Bk))
    Fr <- matrix(sy$full_est_runs[idx, l, m, q], RQ, Lr); Rs <- rowMeans(Fr); cF <- cc * .row_var_cpp(Fr)
    Br <- if (k == 1L) array(sy$half_est_runs[idx, , l, m, q], c(RQ, 2L, Lr)) else array(lay$est_runs[idx, , l, m, q], c(RQ, Bk, Lr))
    Bl <- rowMeans(Br, dims = 2L); cB <- cc * rowMeans(matrix(.row_var_cpp(matrix(Br, RQ * Bk, Lr)), RQ, Bk))
  }
  if (any(!is.finite(E)) || any(!is.finite(cw))) return(NULL)
  wks <- .row_var_cpp(E) - cw
  ## null-run frequencies over the runs that are scored: at the top layer scored from its first Lr runs, a block is null
  ## when one of those runs is (the lower layers hold only the runs that are scored)
  top <- k == 1L && cc != 0
  nd <- if (top) mean(rowSums(array(sw$n_null_runs[s, , l, m, q], c(Sk, Bk, Lr)) > 0L, dims = 2L) > 0L, na.rm = TRUE) else mean(sw$null[s, , l, m] %in% TRUE)
  nw <- if (top) mean(rowSums(array(sy$half_n_null_runs[idx, , l, m, q], c(RQ, 2L, Lr)) > 0L, dims = 2L) > 0L, na.rm = TRUE)
        else mean((if (k == 1L) sy$half_null[idx, , l, m] else lay$null[idx, , l, m]) %in% TRUE)
  list(a = a, Bk = Bk, Sk = Sk, Wk = mean(wks), wks = wks, Rs = Rs, Bl = Bl, cF = cF, cB = cB, null_data = nd, null_wm = nw)
}

## The working model's ratio at layer k (Section 6, step 2) over the datasets `ok`, with its jackknife: src/score.cpp.
.layer_ratio <- function(Rs, Bl, Bk, cF = numeric(0), cB = numeric(0)) .ratio_jack(Rs, matrix(Bl, length(Rs), Bk), cF, cB)
.layer_kappa <- function(Rs, Bl, Bk, cF = numeric(0), cB = numeric(0)) {
  r <- .layer_ratio(Rs, Bl, Bk, cF, cB); c(r, list(khat = if (is.finite(r$khat_raw) && r$khat_raw > 0) r$khat_raw else r$kt))
}

## F(A; Gamma) of Section 6, step 5: src/score.cpp.
.depth4_F <- function(A, Gamma, x) .depth4_F_cpp(as.numeric(A), as.matrix(Gamma), as.numeric(x))

## Depth 4 and the check for one line, added to the depth-2 result d. The line is scored from the same number of runs
## on each block as its depth-2 result (d$aux_runs), with the Cross-run corrections when that is fewer than R.
##
## Null fits do not change the scoring: each layer's statistic is the variance of the report over disjoint blocks,
## which is unbiased for the variance at that block size whatever the report's distribution. A line with a null run
## is scored like any other, and the result carries the null rate at each layer on the data and under the working
## model (null_rate), the two quantities whose disagreement across sizes is what would put the working model's ratio
## off there.
.score_depth <- function(runs, l, m, d, B, RQ, S, depth, check, alpha) {
  nl <- length(runs$sweeps)
  if (!isTRUE(d$exists)) return(d)
  Lr <- d$aux_runs
  Sv <- c(B, if (is.null(S)) vapply(runs$sweeps[-1], `[[`, 1L, "sweeps") else rep_len(as.integer(S), nl - 1L))
  Sv <- pmin(Sv, vapply(runs$sweeps, `[[`, 1L, "sweeps"))
  ## the check of depth two is formed on lines without a null run on the full data or on a half
  nulls <- any(runs$full$null[, l, m] %in% TRUE) || any(runs$sweeps[[1]]$null[seq_len(B), , l, m] %in% TRUE)
  ## a line left at depth 2 carries the note in depth_note and as depth$note, so that d$depth never partially
  ## matches depth_note
  noted <- function(d, note) { d$depth_note <- note; d$depth <- list(note = note); d }
  need <- if (depth >= 4L) 3L else 2L
  if (nl < need) return(noted(d, sprintf("needs %d layers, %d stored", need, nl)))
  P <- lapply(seq_len(need), function(k) .layer_pieces(runs, l, m, k, Sv[k], RQ, Lr))
  ## the layer values, their Monte Carlo covariance and the ratios from the layers `ks`, over the synthetic datasets
  ## complete at those layers (Section 6, steps 1 to 4); a note when they cannot be formed
  layer_values <- function(ks) {
    Pk <- P[ks]
    if (any(vapply(Pk, is.null, TRUE))) return("a block is undefined at some layer: scored at depth 2")
    corr <- length(Pk[[1]]$cF) > 0L
    ok <- is.finite(Pk[[1]]$Rs) & Reduce(`&`, lapply(Pk, function(p) rowSums(!is.finite(p$Bl)) == 0))
    if (corr) ok <- ok & Reduce(`&`, lapply(Pk, function(p) is.finite(p$cF) & is.finite(p$cB)))
    if (sum(ok) < 3L) return("fewer than three complete synthetic datasets")
    K <- lapply(Pk, function(p) .layer_kappa(p$Rs[ok], p$Bl[ok, , drop = FALSE], p$Bk, if (corr) p$cF[ok] else numeric(0), if (corr) p$cB[ok] else numeric(0)))
    W <- vapply(Pk, `[[`, 0, "Wk")
    ## as at depth 2: no estimate from a layer whose statistic, or whose working-model variance at either size, is not positive
    pos <- W > 0 & vapply(K, function(r) isTRUE(r$A > 0) && isTRUE(r$D > 0) && is.finite(r$kt) && r$kt > 0, TRUE)
    if (!all(pos)) return(sprintf("the variance statistic or the working model's variance is not positive at layer %s: scored at depth 2", paste(ks[!pos], collapse = ", ")))
    nk <- length(ks); A <- vapply(seq_len(nk), function(k) W[k] * K[[k]]$khat, 0)
    Ssw <- diag(vapply(Pk, function(p) stats::var(p$wks) / (p$Sk * p$Wk^2), 0), nk)
    Esyn <- sapply(K, `[[`, "e"); Ssyn <- stats::cov(Esyn) / sum(ok)
    Sig <- Ssw + Ssyn
    list(A = A, Sig = Sig, Gam = diag(A, nk) %*% Sig %*% diag(A, nk), x = runs$n / vapply(Pk, `[[`, 1L, "a"),
         W = W, kappa = vapply(K, `[[`, 0, "khat"))
  }
  LV <- layer_values(seq_len(need))
  ## the check uses layers 1 and 2 only, so with depth 4 it is formed apart from the three-layer values
  LV2 <- if (check && need > 2L) layer_values(1:2) else LV
  if (!is.list(LV) && !(check && is.list(LV2))) return(noted(d, LV))
  out <- if (is.list(LV)) with(LV, list(A = A, x = x, Sigma = Sig, Gamma = Gam, W = W, kappa = kappa, sweeps = Sv[seq_len(need)]))
         else list(note = LV)
  if (is.list(LV)) { A <- LV$A; Sig <- LV$Sig; Gam <- LV$Gam; x <- LV$x }
  live <- !vapply(P, is.null, TRUE)
  out$null_rate <- cbind(block_size = vapply(P[live], `[[`, 1L, "a"), data = vapply(P[live], `[[`, 0, "null_data"),
                         working_model = vapply(P[live], `[[`, 0, "null_wm"))

  if (check) {
    ## check of depth two from layers 1 and 2 (Section 6a); lines without null runs only
    if (!is.list(LV2)) out$check <- list(note = LV2)
    else if (!nulls) {
      A2 <- LV2$A; Sig2 <- LV2$Sig; x2 <- LV2$x
      L <- log(A2[2] / A2[1]); mc <- Sig2[1, 1] + Sig2[2, 2] - 2 * Sig2[1, 2]
      lb <- lapply(1:2, function(k) { sw <- runs$sweeps[[k]]; c <- sw$obs_count[, l, m]; ifelse(c > 0, sw$obs_sum[, l, m] / c, NA_real_) })
      uu <- lapply(lb, function(v) { dv <- (v - mean(v, na.rm = TRUE))^2; dv / mean(dv, na.rm = TRUE) - 1 })
      samp <- stats::var(uu[[2]] - uu[[1]], na.rm = TRUE) / runs$n
      seL <- sqrt(mc + samp); tt <- log(x2[1:2]); r <- tt[1] / (tt[2] - tt[1])
      out$check <- list(L = L, se = seL, monte_carlo = mc, sampling = samp, flag = abs(L) > 1.96 * seL, bracket = c(A2[1], A2[1] - r * (A2[2] - A2[1])), r = r)
    } else out$check <- list(note = "line has null runs")
  }

  if (depth >= 4L && !is.list(LV)) d$depth_note <- LV
  if (depth >= 4L && is.list(LV)) {
    Fr <- .depth4_F(A, Gam, x)
    out$depth4 <- list(case = Fr$case, delta = Fr$delta, misfit = Fr$misfit, F = Fr$F)
    if (!(is.finite(Fr$F) && Fr$F > 0)) {
      ## as at depth 2, a value that is not positive is no variance estimate: the line keeps its depth-2 scoring
      d$depth_note <- "the depth-4 value is not positive: scored at depth 2"
      out$depth4 <- c(out$depth4, list(note = d$depth_note, V_haven = NA_real_))
    } else {
      Vh <- Fr$F                                   # the layers hold the procedure as run: F is the variance of the reported estimate
      ## critical value: the Monte Carlo variance of F under N(0, Gamma), 4000 draws, seed fixed per dataset
      Lc <- tryCatch(t(chol(Gam)), error = function(e) { ee <- eigen(Gam, symmetric = TRUE); ee$vectors %*% diag(sqrt(pmax(ee$values, 0)), need) })
      ## the draws of A + L z: rnorm() on the stream of the task seed, drawn in C++ (the session's generator is not touched)
      mcF <- .depth4_mc_cpp(A, Gam, x, task_seed(runs$seed, "mc_draws", match(l, runs$models), match(m, runs$metrics)), Lc) / Fr$F^2
      dt <- d$df_terms; s2 <- mcF + dt[["sampling_W"]]
      nu <- max(1, 2 / s2)
      ## the reported interval with the depth-4 variance and degrees of freedom
      d4 <- d; d4$V_haven <- Vh; d4$df <- nu
      xi <- .line_inputs(runs, l, m, B, 1L, d$aux_runs)
      d4 <- .interval_line(runs, m, d4, xi$H, xi$s2, d$W, FALSE, alpha)
      out$depth4 <- c(out$depth4, list(monte_carlo = mcF, V_haven = Vh, df = nu, lower = d4$lower, upper = d4$upper, scale = d4$scale, theta = d4$theta))
    }
  }
  d$depth <- out
  d
}
