## One more term for the working model of a binary outcome (wm_haven(expand = TRUE)) ------------------------------------
##
## After the ridge logistic working model is fitted and its slope calibrated, one product or square of two standardized
## covariates may be added to its log odds: every pair is tried with the calibrated log odds as an offset (an intercept
## shift and one penalized coefficient each), the best is kept if twice its gain in penalized log likelihood exceeds
## log n + 2 log(number tried), and nothing is added otherwise (prototype of 20 December 2026). The ridge fit, its
## calibrated slope and its intercept are not refitted. The synthetic outcomes are then drawn with the term in their
## log odds (src/wmdraw.cpp).

## theta: the calibrated intercept and slopes; X, y: the encoded covariates and the 0/1 outcome the model was fitted to.
.wm_binary_update <- function(theta, X, y) {
  eta <- theta[1] + drop(X %*% theta[-1])
  fit <- tryCatch(haven_binary_fit(X, y, eta), error = function(e) list(active = FALSE, reason = paste0("error: ", conditionMessage(e))))
  fit$names <- NULL
  fit
}
## the term's part of the log odds at the rows of X (0 when nothing was added)
.wm_binary_extra <- function(ex, X) {
  if (is.null(ex) || !isTRUE(ex$active)) return(rep(0, nrow(X)))
  z1 <- (X[, ex$pair[1]] - ex$mu[1]) / ex$sd[1]; z2 <- (X[, ex$pair[2]] - ex$mu[2]) / ex$sd[2]
  ex$a + ex$b * (z1 * z2 - ex$center) / ex$scale
}

## ---- the prototype's code (stats:: written out) --------------------------------------------------------------------
haven_binary_fit <- function(X, y, eta, chunk = 512L) {
    X <- as.matrix(X)
    if (is.factor(y)) {
        stopifnot(identical(levels(y),c("0","1")))
        y <- as.numeric(y)-1L
    }
    stopifnot(is.numeric(X), nrow(X)==length(y),length(y)==length(eta),
              length(chunk)==1L, is.finite(chunk), chunk>=1L, chunk==floor(chunk),
              is.numeric(eta), all(is.finite(eta)), all(is.finite(X)),
              all(y %in% c(0,1)), length(y)>1, ncol(X)>0)
    eta <- as.numeric(eta)
    y <- as.numeric(y)
    n <- nrow(X)
    p <- ncol(X)
    fit <- list(active=FALSE,reason="no_candidates",D=0L,p=p,names=colnames(X))
    if (min(y)==max(y)) {fit$reason <- "single_class"; return(fit)}
    if (abs(mean(stats::plogis(eta))-mean(y)) > 1e-7)
        stop("Expected calibrated baseline log odds with mean probability matching prevalence.")
    mu <- colMeans(X)
    Z <- sweep(X,2,mu,"-")
    sc <- sqrt(colMeans(Z^2))
    sc[sc==0] <- 1
    Z <- sweep(Z,2,sc,"/")
    binary <- vapply(seq_len(p),function(j) length(unique(X[,j]))<=2L,logical(1))
    w <- stats::plogis(eta)*stats::plogis(-eta)
    if (sum(w) <= .Machine$double.eps) {fit$reason <- "degenerate_baseline"; return(fit)}
    LL <- function(x,b) colSums(y*x - pmax(x,0) - log1p(exp(-abs(x)))) - .5*b*b
    LL0 <- LL(matrix(eta,n,1),0)[1]
    best <- -Inf
    win <- NULL
    pair <- function(j) {
        k <- seq.int(j,p)
        if(binary[j]) k <- k[k!=j]
        cbind(j=rep.int(j,length(k)),k=k)
    }
    pairs <- do.call(rbind,lapply(seq_len(p),pair))
    if (nrow(pairs)==0) return(fit)
    for (lo in seq.int(1L,nrow(pairs),by=chunk)) {
        ij <- pairs[lo:min(nrow(pairs),lo+chunk-1L),,drop=FALSE]
        H <- Z[,ij[,1],drop=FALSE]*Z[,ij[,2],drop=FALSE]
        center <- colSums(w*H)/sum(w)
        H <- sweep(H,2,center,"-")
        info <- colSums(w*H*H)
        ok <- info>1e-12
        if(!any(ok)) next
        ij <- ij[ok,,drop=FALSE]
        center <- center[ok]
        scale <- sqrt(info[ok]/n)
        H <- sweep(H[,ok,drop=FALSE],2,scale,"/")
        count <- ncol(H)
        fit$D <- fit$D + count
        a <- b <- numeric(count)
        old <- rep(LL0,count)
        make_eta <- function(a,b) eta + sweep(sweep(H,2,b,"*"),2,a,"+")
        converged <- FALSE
        for (step in seq_len(80L)) {
            u <- make_eta(a,b)
            r <- stats::plogis(u)
            wt <- r*(1-r)
            g0 <- colSums(y-r)
            g1 <- colSums(H*(y-r))-b
            if(max(abs(c(g0,g1)))<1e-7) {converged <- TRUE; break}
            aa <- colSums(wt)
            ab <- colSums(wt*H)
            bb <- colSums(wt*H*H)+1
            den <- aa*bb-ab*ab
            if(any(!is.finite(den) | den<=0)) stop("Degenerate information in binary update.")
            da <- (bb*g0-ab*g1)/den
            db <- (aa*g1-ab*g0)/den
            for (attempt in seq_len(45L)) {
                cur <- LL(make_eta(a+da,b+db),b+db)
                bad <- cur<old-1e-12
                if(!any(bad)) break
                da[bad] <- da[bad]/2
                db[bad] <- db[bad]/2
            }
            if(any(bad)) stop("Failed ascent in binary update.")
            a <- a+da
            b <- b+db
            old <- cur
        }
        if(!converged) stop("Binary update failed to converge.")
        t <- which.max(old)
        if(old[t]>best) {
            best <- old[t]
            jk <- unname(ij[t,])
            win <- list(pair=jk,mu=mu[jk],sd=sc[jk],center=center[t],
                        scale=scale[t],a=a[t],b=b[t])
        }
    }
    if(fit$D==0) return(fit)
    fit$gain <- unname(2*(best-LL0)-log(n)-2*log(fit$D))
    fit$active <- fit$gain>0
    fit$reason <- if(fit$active) "selected" else "penalty"
    if(fit$active) fit <- c(fit,win)
    fit
}

haven_binary_eta <- function(fit, Xnew, eta_native) {
    Xnew <- as.matrix(Xnew)
    stopifnot(is.numeric(Xnew),ncol(Xnew)==fit$p,nrow(Xnew)==length(eta_native),
              all(is.finite(Xnew)),all(is.finite(eta_native)))
    if(!is.null(fit$names) && !identical(fit$names,colnames(Xnew)))
        stop("Columns differ from original encoding.")
    if(!fit$active) return(eta_native)
    z <- sweep(sweep(Xnew[,fit$pair,drop=FALSE],2,fit$mu,"-"),2,fit$sd,"/")
    eta_native + fit$a + fit$b*(z[,1]*z[,2]-fit$center)/fit$scale
}

## ---- wm_haven(expand = TRUE, refit = TRUE): the fit and the calibration done again with the term ----------------------
##
## When the search above chose a term Z, its offset fit is not used. Ridge logistic regression is fitted to the covariates
## and Z together (the penalty chosen again, on the folds of the first fit), which gives the index f = X b + c Z. The
## slope factor t of the whole index is then calibrated by the procedure that calibrated the covariates' slope factor
## (.wm_cal_setup() to .wm_cal_finish()), with the expanded model in the place of the first one: outcomes are drawn with
## log odds a(t) + t f, a(t) keeping the observed event rate on the observed rows, and t solves, on the same calibration
## datasets, the CV Brier score of the ridge fit to the covariates and Z (at the new fit's penalty) on the synthetic
## datasets equal to its value on the data. The working
## model is then theta = (a(t), t b) with the term's coefficients a = 0 and b = t c, which is what src/wmdraw.cpp draws.
## Nothing changes when no term was chosen. The calibration's record keeps, under `joint`, what happened: the search,
## the first calibration, the offset fit's coefficients and that law's CV Brier score on the calibration datasets (of
## the ridge fit to the covariates alone, the first calibration's statistic), the new ridge fit, and every crossing of
## the new calibration curve.

## the term at the rows of X, before its coefficients
.wm_binary_feature <- function(ex, X) (((X[, ex$pair[1]] - ex$mu[1]) / ex$sd[1]) * ((X[, ex$pair[2]] - ex$mu[2]) / ex$sd[2]) - ex$center) / ex$scale

## every root of B_M(s) = B_obs between neighbouring grid points (linear interpolation, as .wm_cal_root())
.wm_cal_crossings <- function(grid, B_obs, s_grid) {
  f <- as.numeric(grid) - B_obs; ok <- which(is.finite(f)); if (length(ok) < 2L) return(numeric(0))
  i1 <- ok[-length(ok)]; i2 <- ok[-1]; sc <- which(sign(f[i1]) * sign(f[i2]) <= 0)
  vapply(sc, function(k) { s1 <- s_grid[i1[k]]; s2 <- s_grid[i2[k]]; f1 <- f[i1[k]]; f2 <- f[i2[k]]; if (f1 == f2) (s1 + s2) / 2 else s1 - f1 * (s2 - s1) / (f2 - f1) }, 0)
}

## out: the working model after the first calibration and the search; st: the first calibration's state.
.wm_binary_joint <- function(out, st, map = lapply) {
  ex <- out$expand_binary; cal0 <- out$calibration; wm <- out$wm; Rc <- wm$Rc
  rec <- list(status = "inactive", search = ex[intersect(c("active", "reason", "gain", "D", "pair"), names(ex))])
  if (!isTRUE(ex$active)) { out$calibration$joint <- rec; return(out) }
  X <- st$X; y <- st$y; p <- ncol(X); ybar <- mean(y); usable <- isTRUE(st$ok) && is.finite(cal0$B_obs)
  BM <- function(v) if (sum(is.finite(v)) < Rc / 2) NA_real_ else mean(v, na.rm = TRUE)
  rec$first <- cal0[intersect(c("s", "flag", "a", "B_obs", "B_M_s", "grid", "sign_changes", "sd_before", "sd_after", "lambda"), names(cal0))]
  rec$offset <- list(a = ex$a, b = ex$b, B_M = NA_real_)
  ## the offset law (first calibration plus the term's offset fit): its CV Brier score on the calibration datasets
  if (usable) {
    th0 <- out$theta; stf <- list(b = th0[-1], a1 = th0[1], a_of = function(s) th0[1], lam = st$lam, n = st$n, base = st$base, ex = ex[c("pair", "mu", "sd", "center", "scale", "a", "b")])
    rec$offset$B_M <- BM(unlist(map(seq_len(Rc), .cal_task, st = stf, out = out, s_values = 1)))
  }
  z <- .wm_binary_feature(ex, X)
  rg <- .ridge_binary(cbind(X, z), y, wm$ridge_rep, wm$ridge_folds, task_seed(st$base, "wm_ridge"))
  rec$ridge <- rg[c("lambda", "ok", "edge", "cv_brier")]
  if (!isTRUE(rg$ok) || !all(is.finite(rg$theta))) {                       # no usable fit with the term: the first fit stands, without the term
    rec$status <- "refit_failed"; out$expand_binary <- list(active = FALSE, reason = "refit_failed", D = ex$D, p = ex$p, gain = ex$gain)
    out$calibration$joint <- rec; return(out)
  }
  rec$status <- "joint"
  th <- as.numeric(rg$theta); b <- th[1L + seq_len(p)]; cz <- th[p + 2L]; f <- drop(X %*% b) + cz * z
  a_of <- function(t) { v <- t * f; m <- mean(v); v <- v - m; q <- stats::qlogis(ybar)
    tryCatch(stats::uniroot(function(a) mean(stats::plogis(a + v)) - ybar, c(q - max(v) - 1, q - min(v) + 1), tol = 1e-12)$root - m, error = function(e) NA_real_) }
  exj <- ex[c("active", "reason", "D", "p", "gain", "pair", "mu", "sd", "center", "scale")]; exj$a <- 0; exj$b <- cz
  ## the target: the CV Brier score of the expanded model on the data (the folds the first calibration used, the new fit's penalty)
  lam <- rg$lambda; fo <- .wm_sfold(y, task_seed(st$base, "wm_obs_cv"))
  B_obs <- if (is.null(fo) || !(is.finite(lam) && lam > 0)) NA_real_ else .wm_cvb(cbind(X, z), y, fo, lam)
  cal <- list(s = 1, flag = "", B_obs = B_obs, B_M_s = NA_real_, grid = stats::setNames(rep(NA_real_, length(wm$s_grid)), wm$s_grid),
              sign_changes = NA_integer_, monotone = NA, sd_before = stats::sd(f), sd_after = stats::sd(f), lambda = lam)
  if (max(f) == min(f)) cal$flag <- "constant_index"
  else if (!(is.finite(lam) && lam > 0)) cal$flag <- "ridge_not_usable"
  else if (!is.finite(B_obs)) cal$flag <- "observed_cv_failed"
  else {
    stj <- list(ok = TRUE, cal = cal, b = b, lam = lam, n = st$n, base = st$base, a_of = a_of, a1 = a_of(1), a_grid = vapply(wm$s_grid, a_of, 0),
                need_hat = FALSE, ex = c(exj[c("pair", "mu", "sd", "center", "scale", "a", "b")], list(fit = TRUE)))
    if (!is.finite(stj$a1)) cal$flag <- "intercept_failed"
    else {
      G <- do.call(rbind, map(seq_len(Rc), .cal_task, st = stj, out = out, s_values = wm$s_grid))
      stj <- .wm_cal_root(stj, out, G); cal <- stj$cal
      if (is.finite(cal$s) && stj$need_hat) cal$B_M_s <- BM(unlist(map(seq_len(Rc), .cal_task, st = stj, out = out, s_values = cal$s)))
    }
  }
  rec$crossings <- .wm_cal_crossings(cal$grid, cal$B_obs, wm$s_grid)
  t <- cal$s; a_t <- a_of(t)
  if (!is.finite(a_t)) { t <- 1; cal$s <- 1; a_t <- a_of(1); cal$flag <- trimws(paste(cal$flag, "intercept_failed")); if (!is.finite(a_t)) a_t <- th[1] }
  cal$a <- a_t; cal$sd_after <- t * cal$sd_before; cal$joint <- rec
  exj$b <- t * cz
  out$theta <- c(a_t, t * b); out$expand_binary <- exj; out$calibration <- cal; out$ridge_joint <- rg
  out
}
