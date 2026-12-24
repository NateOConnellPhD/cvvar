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
## the term's part of the log odds at the rows of X (0 when nothing was added); with refit = TRUE the terms of ex$terms
.wm_binary_extra <- function(ex, X) {
  if (is.null(ex) || !isTRUE(ex$active)) return(rep(0, nrow(X)))
  if (!is.null(ex$terms)) return(Reduce(`+`, lapply(ex$terms, function(t) t$a + t$b * .wm_binary_feature(t, X)), numeric(nrow(X))))
  z1 <- (X[, ex$pair[1]] - ex$mu[1]) / ex$sd[1]; z2 <- (X[, ex$pair[2]] - ex$mu[2]) / ex$sd[2]
  ex$a + ex$b * (z1 * z2 - ex$center) / ex$scale
}

## ---- the prototype's code (stats:: written out) --------------------------------------------------------------------
## skip: pairs already in the model (a two-column matrix), left out of the candidates; D_pen: the number of candidates in
## the rule's penalty when it is not the number tried here (the forward search keeps the first step's number). With
## neither, this is the prototype's function.
haven_binary_fit <- function(X, y, eta, chunk = 512L, skip = NULL, D_pen = NULL) {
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
    if (!is.null(skip) && nrow(pairs)) {
        key <- function(m) paste(pmin(m[,1],m[,2]),pmax(m[,1],m[,2]))
        pairs <- pairs[!(key(pairs) %in% key(matrix(skip,ncol=2))),,drop=FALSE]
    }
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
    fit$gain <- unname(2*(best-LL0)-log(n)-2*log(if (is.null(D_pen)) fit$D else D_pen))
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

## ---- wm_haven(expand = TRUE, refit = TRUE): the search goes on, with the fit and the calibration done again at each term ---
##
## The first term is the one the search above chose with the first calibrated fit as its baseline. Its offset fit is not
## used. Then, as for a continuous outcome, the search goes forward until no candidate passes:
##   1. ridge logistic regression is fitted to the covariates and every term chosen so far (the penalty chosen again, on
##      the folds of the first fit), which gives the index f = X b + sum_m c_m Z_m;
##   2. the slope factor t of the whole index is calibrated by the procedure that calibrated the covariates' slope factor
##      (.wm_cal_setup() to .wm_cal_finish()), with the expanded model in the place of the first one: outcomes are drawn
##      with log odds a(t) + t f, a(t) keeping the observed event rate on the observed rows, and t solves, on the same
##      calibration datasets, the CV Brier score of the ridge fit to the covariates and the terms (at this fit's penalty)
##      on the synthetic datasets equal to its value on the data;
##   3. the search is run again with a(t) + t f as its baseline, over the candidates not yet chosen and with the first
##      step's penalty, log n + 2 log D; a candidate that passes is the next term, and the steps repeat.
## The working model is then theta = (a(t), t b) with the terms' coefficients a = 0 and b = t c_m (expand_binary$terms),
## which is what src/wmdraw.cpp draws. Nothing changes when the first search chose nothing. The calibration's record
## keeps, under `joint`, what happened: the first search and calibration, the offset fit's coefficients and that law's
## CV Brier score on the calibration datasets (of the ridge fit to the covariates alone, the first calibration's
## statistic), every step (its term, fit and calibration), and why the search stopped.

## the term at the rows of X, before its coefficients
.wm_binary_feature <- function(ex, X) (((X[, ex$pair[1]] - ex$mu[1]) / ex$sd[1]) * ((X[, ex$pair[2]] - ex$mu[2]) / ex$sd[2]) - ex$center) / ex$scale

## every root of B_M(s) = B_obs between neighbouring grid points (linear interpolation, as .wm_cal_root())
.wm_cal_crossings <- function(grid, B_obs, s_grid) {
  f <- as.numeric(grid) - B_obs; ok <- which(is.finite(f)); if (length(ok) < 2L) return(numeric(0))
  i1 <- ok[-length(ok)]; i2 <- ok[-1]; sc <- which(sign(f[i1]) * sign(f[i2]) <= 0)
  vapply(sc, function(k) { s1 <- s_grid[i1[k]]; s2 <- s_grid[i2[k]]; f1 <- f[i1[k]]; f2 <- f[i2[k]]; if (f1 == f2) (s1 + s2) / 2 else s1 - f1 * (s2 - s1) / (f2 - f1) }, 0)
}

## One step: the ridge fit to the covariates and the columns Z of the terms, and the calibration of its whole index.
## NULL when no usable fit. Otherwise the fit, the calibration, the intercept and slope factor, and the index's parts.
.wm_binary_joint_step <- function(out, st, defs, Z, map, rg = NULL, lava = FALSE) {
  X <- st$X; y <- st$y; p <- ncol(X); m <- ncol(Z); wm <- out$wm; Rc <- wm$Rc; ybar <- mean(y)
  BM <- function(v) if (sum(is.finite(v)) < Rc / 2) NA_real_ else mean(v, na.rm = TRUE)
  if (is.null(rg)) rg <- .ridge_binary(cbind(X, Z), y, wm$ridge_rep, wm$ridge_folds, task_seed(st$base, "wm_ridge"))
  if (!isTRUE(rg$ok) || !all(is.finite(rg$theta))) return(NULL)
  th <- as.numeric(rg$theta); lv <- NULL; frac <- 1
  if (lava) {                                         # the LAVA fit on these columns, at this ridge fit's penalty (R/lava.R)
    lv <- .lava_binary(cbind(X, Z), y, rg, task_seed(st$base, "wm_ridge"), wm$ridge_rep, wm$ridge_folds)
    if (!isTRUE(lv$active)) return(list(lava = lv))    # the ridge endpoint: nothing to do
    th <- lv$theta; frac <- lv$fraction
  }
  b <- th[1L + seq_len(p)]; cz <- th[p + 1L + seq_len(m)]; f <- drop(X %*% b) + drop(Z %*% cz)
  a_of <- function(t) { v <- t * f; mm <- mean(v); v <- v - mm; q <- stats::qlogis(ybar)
    tryCatch(stats::uniroot(function(a) mean(stats::plogis(a + v)) - ybar, c(q - max(v) - 1, q - min(v) + 1), tol = 1e-12)$root - mm, error = function(e) NA_real_) }
  terms <- function(t) lapply(seq_len(m), function(k) c(defs[[k]], list(a = 0, b = t * cz[k])))
  ## the target: the CV Brier score of the expanded model on the data (the folds the first calibration used, this fit's penalty)
  lam <- rg$lambda; fo <- .wm_sfold(y, task_seed(st$base, "wm_obs_cv"))
  B_obs <- if (is.null(fo) || !(is.finite(lam) && lam > 0)) NA_real_ else if (frac < 1) .lava_logit_cv(cbind(X, Z), as.numeric(y), lam, matrix(as.integer(fo), length(y)), lv$u, 0L, TRUE)[1, 1]
           else .wm_cvb(cbind(X, Z), y, fo, lam)
  cal <- list(s = 1, flag = "", B_obs = B_obs, B_M_s = NA_real_, grid = stats::setNames(rep(NA_real_, length(wm$s_grid)), wm$s_grid),
              sign_changes = NA_integer_, monotone = NA, sd_before = stats::sd(f), sd_after = stats::sd(f), lambda = lam)
  if (max(f) == min(f)) cal$flag <- "constant_index"
  else if (!(is.finite(lam) && lam > 0)) cal$flag <- "ridge_not_usable"
  else if (!is.finite(B_obs)) cal$flag <- "observed_cv_failed"
  else {
    stj <- list(ok = TRUE, cal = cal, b = b, lam = lam, n = st$n, base = st$base, a_of = a_of, a1 = a_of(1), a_grid = vapply(wm$s_grid, a_of, 0),
                need_hat = FALSE, ex = c(list(terms = terms(1), fit = TRUE), if (frac < 1) list(lava = lv$u)))
    if (!is.finite(stj$a1)) cal$flag <- "intercept_failed"
    else {
      G <- do.call(rbind, map(seq_len(Rc), .cal_task, st = stj, out = out, s_values = wm$s_grid))
      stj <- .wm_cal_root(stj, out, G); cal <- stj$cal
      if (is.finite(cal$s) && stj$need_hat) cal$B_M_s <- BM(unlist(map(seq_len(Rc), .cal_task, st = stj, out = out, s_values = cal$s)))
    }
  }
  crossings <- .wm_cal_crossings(cal$grid, cal$B_obs, wm$s_grid)
  t <- cal$s; a_t <- a_of(t)
  if (!is.finite(a_t)) { t <- 1; cal$s <- 1; a_t <- a_of(1); cal$flag <- trimws(paste(cal$flag, "intercept_failed")); if (!is.finite(a_t)) a_t <- th[1] }
  cal$a <- a_t; cal$sd_after <- t * cal$sd_before
  list(rg = rg, cal = cal, crossings = crossings, theta = c(a_t, t * b), terms = terms(t), eta = a_t + t * f, lava = lv)
}

## out: the working model after the first calibration and the first search; st: the first calibration's state.
.wm_binary_joint <- function(out, st, map = lapply) {
  ex <- out$expand_binary; cal0 <- out$calibration; Rc <- out$wm$Rc; X <- st$X; y <- st$y
  rec <- list(status = "inactive", search = ex[intersect(c("active", "reason", "gain", "D", "pair"), names(ex))])
  if (!isTRUE(ex$active)) { out$calibration$joint <- rec; return(out) }
  usable <- isTRUE(st$ok) && is.finite(cal0$B_obs)
  BM <- function(v) if (sum(is.finite(v)) < Rc / 2) NA_real_ else mean(v, na.rm = TRUE)
  rec$first <- cal0[intersect(c("s", "flag", "a", "B_obs", "B_M_s", "grid", "sign_changes", "sd_before", "sd_after", "lambda"), names(cal0))]
  rec$offset <- list(a = ex$a, b = ex$b, B_M = NA_real_)
  ## the offset law (first calibration plus the first term's offset fit): its CV Brier score on the calibration datasets
  if (usable) {
    th0 <- out$theta; stf <- list(b = th0[-1], a1 = th0[1], a_of = function(s) th0[1], lam = st$lam, n = st$n, base = st$base, ex = ex[c("pair", "mu", "sd", "center", "scale", "a", "b")])
    rec$offset$B_M <- BM(unlist(map(seq_len(Rc), .cal_task, st = stf, out = out, s_values = 1)))
  }
  def <- c("pair", "mu", "sd", "center", "scale"); defs <- list(); Z <- NULL; state <- NULL; steps <- list(); nxt <- ex; D1 <- ex$D
  repeat {
    d1 <- nxt[def]; z <- .wm_binary_feature(d1, X)
    s <- .wm_binary_joint_step(out, st, c(defs, list(d1)), cbind(Z, z), map)
    if (is.null(s)) { rec$stop <- "refit_failed"; break }                 # no usable fit with this term: the model before it stands
    defs <- c(defs, list(d1)); Z <- cbind(Z, z); state <- s
    steps[[length(steps) + 1L]] <- list(pair = as.integer(d1$pair), gain = nxt$gain, lambda = s$rg$lambda, edge = s$rg$edge, cv_brier = s$rg$cv_brier, s = s$cal$s, flag = s$cal$flag,
                                        B_obs = s$cal$B_obs, B_at_1 = unname(s$cal$grid["1"]), B_M_s = s$cal$B_M_s, crossings = s$crossings, sd_after = s$cal$sd_after)
    ## the search again, with this calibrated index as the baseline
    nxt <- tryCatch(haven_binary_fit(X, y, s$eta, skip = do.call(rbind, lapply(defs, function(d) as.integer(d$pair))), D_pen = D1),
                    error = function(e) list(active = FALSE, reason = paste0("error: ", conditionMessage(e))))
    if (!isTRUE(nxt$active)) { rec$stop <- nxt$reason; rec$last_gain <- nxt$gain; break }
  }
  rec$steps <- steps
  if (is.null(state)) {                                                    # not even the first term could be fitted: the first fit stands, without the term
    rec$status <- "refit_failed"; out$expand_binary <- list(active = FALSE, reason = "refit_failed", D = ex$D, p = ex$p, gain = ex$gain)
    out$calibration$joint <- rec; return(out)
  }
  rec$status <- "joint"; rec$ridge <- state$rg[c("lambda", "ok", "edge", "cv_brier")]; rec$crossings <- state$crossings
  cal <- state$cal; cal$joint <- rec
  exj <- c(ex[c("active", "reason", "D", "p", "gain")], state$terms[[1]], list(terms = state$terms))   # the first term's fields, as with one term, and all of them
  out$theta <- state$theta; out$expand_binary <- exj; out$calibration <- cal; out$ridge_joint <- state$rg
  out
}

## wm_haven(lava = TRUE), binary outcome. The columns of the working model are settled by now (the covariates and the
## terms the search chose) and the ridge fit on them is calibrated. The LAVA fit on the same columns, at that ridge fit's
## penalty, takes its place where its CV Brier score is smaller (R/lava.R); the slope of its whole index is then
## calibrated by the same procedure with the LAVA fit in the ridge fit's place: the CV Brier score that is matched is
## the one of the LAVA fit at the working model's own two penalties (the ridge penalty and the sparse part's penalty of
## the fit to all rows, as the ridge score is at the ridge fit's penalty), on the data and on the calibration datasets. Where the fraction is 1
## the model stands exactly as it is. out$lava records the fraction, the sparse part's columns and the CV scores.
.wm_binary_lava <- function(out, st, map = lapply) {
  X <- st$X; ex <- out$expand_binary; tm <- if (isTRUE(ex$active) && length(ex$terms)) ex$terms else list()
  defs <- lapply(tm, function(t) t[c("pair", "mu", "sd", "center", "scale")])
  Z <- if (length(defs)) do.call(cbind, lapply(defs, function(d) .wm_binary_feature(d, X))) else matrix(0, nrow(X), 0L)
  rg <- if (length(defs)) out$ridge_joint else out$ridge
  s <- if (isTRUE(rg$ok)) .wm_binary_joint_step(out, st, defs, Z, map, rg = rg, lava = TRUE) else NULL
  lv <- if (is.null(s)) list(active = FALSE, fraction = 1, j = 0L, status = "ridge not usable") else s$lava
  rec <- lv[setdiff(names(lv), "theta")]
  if (!isTRUE(lv$active)) { out$lava <- rec; return(out) }
  cal <- s$cal; cal$joint <- out$calibration$joint
  cal$ridge <- out$calibration[intersect(c("s", "flag", "a", "B_obs", "B_M_s", "grid", "sd_before", "sd_after", "lambda"), names(out$calibration))]
  rec$crossings <- s$crossings
  out$theta <- s$theta; out$calibration <- cal; out$lava <- rec
  if (length(defs)) out$expand_binary <- c(ex[intersect(c("active", "reason", "D", "p", "gain"), names(ex))], s$terms[[1]], list(terms = s$terms))
  out
}
