## Depth beyond 2: the depth-4 estimate and the check of depth two -----------------
##
## The depth-4 estimate of O'Connell and Speiser, 2026. Layer 1 is the half (two blocks per
## sweep); layers 2 and 3 are the stored lower layers.

## Per layer: the statistic W_k, the working model's ratio and its pieces, and
## the per-sweep and per-synthetic-dataset contributions to their Monte Carlo
## error. NULL when some block or synthetic run of the layer is undefined.
.layer_pieces <- function(runs, l, m, k, Sk, RQ) {
  n <- runs$n; sw <- runs$sweeps[[k]]; a <- sw$block_size; Bk <- sw$blocks
  E <- sw$est[seq_len(Sk), , l, m, drop = FALSE]; E <- matrix(E, Sk, Bk)
  if (any(!is.finite(E))) return(NULL)
  wks <- .row_var_cpp(E); Wk <- mean(wks)
  sy <- runs$synthetic; idx <- seq_len(RQ)
  Rs <- sy$full_est[idx, l, m]
  Bl <- if (k == 1L) matrix(sy$half_est[idx, , l, m], RQ, 2L) else matrix(sy$layers[[k - 1L]]$est[idx, , l, m], RQ, Bk)
  list(a = a, Bk = Bk, Sk = Sk, Wk = Wk, wks = wks, Rs = Rs, Bl = Bl)
}

## The working model's ratio at layer k (Section 6, step 2) over the datasets `ok`, with its jackknife: src/score.cpp.
.layer_ratio <- function(Rs, Bl, Bk) .ratio_jack(Rs, matrix(Bl, length(Rs), Bk))
.layer_kappa <- function(Rs, Bl, Bk) { r <- .layer_ratio(Rs, Bl, Bk); c(r, list(khat = if (is.finite(r$khat_raw) && r$khat_raw > 0) r$khat_raw else r$kt)) }

## F(A; Gamma) of Section 6, step 5: src/score.cpp.
.depth4_F <- function(A, Gamma, x) .depth4_F_cpp(as.numeric(A), as.matrix(Gamma), as.numeric(x))

## Depth 4 and the check for one line, added to the depth-2 result d.
.score_depth <- function(runs, l, m, d, B, RQ, S, depth, check, alpha) {
  nl <- length(runs$sweeps)
  if (!isTRUE(d$exists)) return(d)
  Sv <- c(B, if (is.null(S)) vapply(runs$sweeps[-1], `[[`, 1L, "sweeps") else rep_len(as.integer(S), nl - 1L))
  Sv <- pmin(Sv, vapply(runs$sweeps, `[[`, 1L, "sweeps"))
  ## A line with a null run on the full data or on a half keeps its depth-2 scoring, whatever the depth asked for:
  ## the regime treatment depth 2 gives it and every null-rate term of its degrees of freedom (ruled December 9).
  ## The check skips such a line too.
  nulls <- any(runs$full$null[, l, m] %in% TRUE) || any(runs$sweeps[[1]]$null[seq_len(B), , l, m] %in% TRUE)
  skip4 <- depth >= 4L && nulls
  ## a line left at depth 2 carries the note in depth_note and as depth$note, so that d$depth never partially
  ## matches depth_note
  noted <- function(d, note) { d$depth_note <- note; d$depth <- list(note = note); d }
  if (skip4) { d$depth_note <- "line has null runs: scored at depth 2"; if (!check) return(noted(d, d$depth_note)) }
  need <- if (depth >= 4L && !skip4) 3L else 2L
  if (nl < need) return(noted(d, if (skip4) d$depth_note else sprintf("needs %d layers, %d stored", need, nl)))
  P <- lapply(seq_len(need), function(k) .layer_pieces(runs, l, m, k, Sv[k], RQ))
  ## the layer values, their Monte Carlo covariance and the ratios from the layers `ks`, over the synthetic datasets
  ## complete at those layers (Section 6, steps 1 to 4); NULL with a note when they cannot be formed
  layer_values <- function(ks) {
    Pk <- P[ks]
    if (any(vapply(Pk, is.null, TRUE))) return("a block is undefined at some layer: scored at depth 2")
    ok <- is.finite(Pk[[1]]$Rs) & Reduce(`&`, lapply(Pk, function(p) rowSums(!is.finite(p$Bl)) == 0))
    if (sum(ok) < 3L) return("fewer than three complete synthetic datasets")
    K <- lapply(Pk, function(p) .layer_kappa(p$Rs[ok], p$Bl[ok, , drop = FALSE], p$Bk))
    nk <- length(ks); A <- vapply(seq_len(nk), function(k) Pk[[k]]$Wk * K[[k]]$khat, 0)
    Ssw <- diag(vapply(Pk, function(p) stats::var(p$wks) / (p$Sk * p$Wk^2), 0), nk)
    Esyn <- sapply(K, `[[`, "e"); Ssyn <- stats::cov(Esyn) / sum(ok)
    Sig <- Ssw + Ssyn
    list(A = A, Sig = Sig, Gam = diag(A, nk) %*% Sig %*% diag(A, nk), x = runs$n / vapply(Pk, `[[`, 1L, "a"),
         W = vapply(Pk, `[[`, 0, "Wk"), kappa = vapply(K, `[[`, 0, "khat"))
  }
  LV <- layer_values(seq_len(need))
  ## the check uses layers 1 and 2 only, so with depth 4 it is formed apart from the three-layer values
  LV2 <- if (check && need > 2L) layer_values(1:2) else LV
  if (!is.list(LV) && !(check && is.list(LV2))) return(noted(d, if (skip4) d$depth_note else LV))
  out <- if (is.list(LV)) with(LV, list(A = A, x = x, Sigma = Sig, Gamma = Gam, W = W, kappa = kappa, sweeps = Sv[seq_len(need)]))
         else list(note = LV)
  if (is.list(LV)) { A <- LV$A; Sig <- LV$Sig; Gam <- LV$Gam; x <- LV$x }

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

  if (depth >= 4L && !skip4 && !is.list(LV)) d$depth_note <- LV
  if (depth >= 4L && !skip4 && is.list(LV)) {
    Fr <- .depth4_F(A, Gam, x)
    Vh <- max(Fr$F - d$N_hat, 0) + d$N_hat / d$R0
    ## critical value: the Monte Carlo variance of F under N(0, Gamma), 4000 draws, seed fixed per dataset
    Lc <- tryCatch(t(chol(Gam)), error = function(e) { ee <- eigen(Gam, symmetric = TRUE); ee$vectors %*% diag(sqrt(pmax(ee$values, 0)), need) })
    ## the draws of A + L z: rnorm() on the stream of the task seed, drawn in C++ (the session's generator is not touched)
    mcF <- .depth4_mc_cpp(A, Gam, x, task_seed(runs$seed, "mc_draws", match(l, runs$models), match(m, runs$metrics)), Lc) / Fr$F^2
    dt <- d$df_terms; s2 <- mcF + dt[["sampling_W"]]
    a <- Fr$F / Vh; bb <- (1 - 1 / d$R0) * d$N_hat / Vh
    s2H <- if (d$R0 >= 2L && d$N_hat > 0) a^2 * (s2 - dt[["sampling_W"]]) + bb^2 * dt[["v_N"]] / d$N_hat^2 +
      max(a^2 * dt[["sampling_W"]] + (bb^2 * (if (is.finite(dt[["v_g"]])) dt[["v_g"]] else 0) - 2 * a * bb * dt[["c_hat"]]) / runs$n, 0) else s2
    nu <- max(1, 2 / s2H)
    ## the reported interval with the depth-4 variance and degrees of freedom
    d4 <- d; d4$V_haven <- Vh; d4$df <- nu
    H <- runs$sweeps[[1]]$est[seq_len(B), , l, m, drop = FALSE]
    d4 <- .interval_line(runs, l, m, d4, B, H[, 1, 1, 1], H[, 2, 1, 1], d$W, nulls, alpha)     # nulls is FALSE here
    out$depth4 <- list(V_one = Fr$F, case = Fr$case, delta = Fr$delta, misfit = Fr$misfit, monte_carlo = mcF, V_haven = Vh, df = nu,
                       lower = d4$lower, upper = d4$upper, scale = d4$scale, theta = d4$theta)
  }
  d$depth <- out
  d
}
