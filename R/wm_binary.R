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
