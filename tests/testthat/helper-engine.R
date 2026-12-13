## A plain R reference implementation, used only to test that cvvar's code
## reproduces it.

eng_safe_seed <- function(x) { z <- as.double(x) %% (.Machine$integer.max - 1); as.integer(z + 1) }
eng_clamp_prob <- function(p, eps = 1e-5) pmin(pmax(as.numeric(p), eps), 1 - eps)
eng_make_balanced_folds <- function(n, K) sample(rep(seq_len(K), length.out = n))
eng_make_stratified_folds <- function(y, K) {
  f <- integer(length(y))
  for (cl in unique(y)) { ii <- which(y == cl); f[ii] <- sample(rep(sample(seq_len(K)), length.out = length(ii))) }
  f
}

eng_weighted_auc_components <- function(score, y, w = NULL) {
  if (is.null(w)) w <- rep(1, length(y))
  ok <- is.finite(score) & is.finite(y) & is.finite(w) & w > 0
  score <- score[ok]; y <- as.integer(y[ok]); w <- as.numeric(w[ok])
  W1 <- sum(w[y == 1L]); W0 <- sum(w[y == 0L])
  if (W1 <= 0 || W0 <= 0) return(c(numer = 0, denom = 0, auc = NA_real_))
  ord <- order(score); s <- score[ord]; yy <- y[ord]; ww <- w[ord]
  rr <- rle(s); ends <- cumsum(rr$lengths); starts <- c(1L, head(ends, -1L) + 1L)
  cum0 <- 0; numer <- 0
  for (g in seq_along(starts)) {
    ii <- starts[g]:ends[g]
    w0g <- sum(ww[ii][yy[ii] == 0L]); w1g <- sum(ww[ii][yy[ii] == 1L])
    numer <- numer + w1g * (cum0 + 0.5 * w0g); cum0 <- cum0 + w0g
  }
  c(numer = numer, denom = W1 * W0, auc = numer / (W1 * W0))
}
eng_weighted_auc <- function(score, y, w = NULL) unname(eng_weighted_auc_components(score, y, w)["auc"])

eng_metric_vector_bin <- function(y, p, w = NULL) {
  METRICS <- c("brier", "logloss", "auc")
  if (is.null(w)) w <- rep(1, length(y))
  w <- as.numeric(w); ok <- is.finite(y) & is.finite(p) & is.finite(w) & w > 0
  y <- as.integer(y[ok]); p <- eng_clamp_prob(p[ok], eps = 1e-6); w <- w[ok]; sw <- sum(w)
  if (sw <= 0) return(setNames(rep(NA_real_, length(METRICS)), METRICS))
  c(brier = sum(w * (y - p)^2) / sw, logloss = -sum(w * (y * log(p) + (1 - y) * log(1 - p))) / sw, auc = eng_weighted_auc(p, y, w))
}
eng_metric_vector_con <- function(y, yhat, w = NULL) {
  METRICS <- c("mse", "mae", "r2")
  if (is.null(w)) w <- rep(1, length(y))
  w <- as.numeric(w); ok <- is.finite(y) & is.finite(yhat) & is.finite(w) & w > 0
  y <- y[ok]; yhat <- yhat[ok]; w <- w[ok]; sw <- sum(w)
  if (sw <= 0) return(setNames(rep(NA_real_, length(METRICS)), METRICS))
  ybar <- sum(w * y) / sw; sst <- sum(w * (y - ybar)^2)
  c(mse = sum(w * (y - yhat)^2) / sw, mae = sum(w * abs(y - yhat)) / sw, r2 = if (sst > 0) 1 - sum(w * (y - yhat)^2) / sst else NA_real_)
}

## pooled within-fold AUC of a K-fold run
eng_cv_auc <- function(p, y, folds) {
  num <- 0; den <- 0
  for (k in sort(unique(folds))) { va <- which(folds == k); ac <- eng_weighted_auc_components(p[va], y[va]); num <- num + ac[["numer"]]; den <- den + ac[["denom"]] }
  if (den > 0) num / den else NA_real_
}

## per-observation contributions (one model)
eng_influence_bin <- function(yy, p, fo, th) {
  p <- pmin(pmax(p, 1e-6), 1 - 1e-6)
  out <- list(brier = (yy - p)^2, logloss = -(yy * log(p) + (1 - yy) * log(1 - p)), auc = rep(NA_real_, length(yy)))
  if (!is.finite(th)) return(out)
  psi <- numeric(length(yy)); Dt <- 0
  for (k in unique(fo)) { ii <- which(fo == k); ca <- ii[yy[ii] == 1]; co <- ii[yy[ii] == 0]; if (!length(ca) || !length(co)) next
    Hm <- outer(p[ca], p[co], function(a, b) (a > b) + 0.5 * (a == b)) - th; psi[ca] <- psi[ca] + rowSums(Hm); psi[co] <- psi[co] + colSums(Hm); Dt <- Dt + length(ca) * length(co) }
  if (Dt > 0) out$auc <- psi / Dt * length(yy)
  out
}
eng_influence_con <- function(yy, yhat) {
  s2 <- mean((yy - mean(yy))^2); e2 <- (yy - yhat)^2; mse <- mean(e2)
  list(mse = e2, mae = abs(yy - yhat), r2 = if (s2 > 0) -(e2 - mse) / s2 + mse / s2^2 * ((yy - mean(yy))^2 - s2) else rep(NA_real_, length(yy)))
}

## reference glm (binary) and lm (continuous), no weights
eng_glm <- function(Xtr, ytr, Xte) {
  py <- mean(ytr)
  if (length(unique(ytr)) < 2L) return(rep(eng_clamp_prob(py), nrow(Xte)))
  f <- suppressWarnings(glm.fit(cbind(1, Xtr), ytr, family = binomial()))
  b <- f$coefficients; b[!is.finite(b)] <- 0
  eng_clamp_prob(plogis(drop(cbind(1, Xte) %*% b)), eps = 1e-6)
}
eng_lm <- function(Xtr, ytr, Xte) {
  f <- suppressWarnings(lm.wfit(cbind(1, Xtr), ytr, w = rep(1, length(ytr)))); b <- f$coefficients; b[!is.finite(b)] <- 0
  drop(cbind(1, Xte) %*% b)
}
