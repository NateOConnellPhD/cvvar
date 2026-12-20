## A covariance mixture for the working model's covariates (wm_haven(mixture = TRUE)) ---------------------------------
##
## The covariate generator of R/xgen.R draws the continuous columns from a Gaussian copula given the binary columns:
## latent normal residuals with one covariance for every row. Here that covariance may differ between rows: a row's
## latent residuals have covariance C + D or C - D with probability one half each, C the fitted covariance and D a
## symmetric matrix with a zero diagonal found by a forward search over pairs of columns (likelihood of the two-part
## mixture against the single Gaussian, prototype of 20 December 2026). The latent marginal distributions
## and the covariance C are those of the fitted generator; what changes is the dependence beyond covariance (pairs of
## covariates that are extreme together, products that move together).
##
## .xgen_mix_fit() is cvvar's part: it takes the latent residuals and the covariance from the fitted generator, calls
## the search, and keeps what the draw needs. The functions after it are the prototype's R code, unchanged except that stats::
## is written out (joint_generator.R, native_adapter.R, amplitude.R, and haven_joint_fit() and .hj_cache() of
## HAVEN_joint.R). The draw itself is in src/wmdraw.cpp: only the columns D touches are redrawn, given the others, so
## every other number of a draw is the same as without the mixture.

## xg: the fitted covariate generator (.xgen_fit()); X: the encoded covariates it was fitted to.
## Returns list(status, active, ...); when active, j (the continuous columns redrawn, as positions among the continuous
## columns), Mpos and Mneg (q x k: a row's latent residual u is changed by u %*% Mpos or u %*% Mneg in the columns j,
## by the row's sign), and for the record the pairs entered, the amplitude and the search's counts.
.xgen_mix_fit <- function(xg, X) {
  t0 <- proc.time()[["elapsed"]]
  out <- function(status, ...) c(list(status = status, active = FALSE), list(...), list(seconds = proc.time()[["elapsed"]] - t0))
  ci <- xg$cont_idx; q <- length(ci); n <- nrow(X)
  if (q < 2L) return(out("one continuous column"))
  Z <- .normal_score_fit(X[, ci, drop = FALSE])$Z                    # the normal scores the generator was fitted to
  W <- .latent_design(if (length(xg$bin_idx)) X[, xg$bin_idx, drop = FALSE] else matrix(numeric(0), n, 0L))
  R <- Z - W %*% xg$B; C <- xg$Sigma; dimnames(C) <- list(colnames(R), colnames(R))
  fit <- tryCatch(haven_joint_fit(residuals = R, C = C, B = W, divisor = n - 1L), error = function(e) conditionMessage(e))
  if (is.character(fit)) return(out("search failed", message = fit))
  rec <- list(steps = if (nrow(fit$steps)) data.frame(first = colnames(R)[fit$steps$i], second = colnames(R)[fit$steps$j], fit$steps[, c("increment", "log_evidence", "log_gain")], stringsAsFactors = FALSE) else NULL,
              amplitude_raw = fit$projection$raw, amplitude = fit$projection$s, best_initial = fit$best_initial, threshold = fit$threshold,
              pairs = fit$pairs, searched = fit$searched, df = fit$df)
  if (!isTRUE(fit$active) || is.null(fit$conditional)) return(do.call(out, c(list(fit$status), rec)))
  a <- fit$conditional; k <- length(a$j)
  m <- do.call(out, c(list(fit$status), rec)); m$active <- TRUE; m$j <- as.integer(a$j)
  m$Mpos <- a$residual_map %*% (a$whiten %*% a$small$pos - diag(k)); m$Mneg <- a$residual_map %*% (a$whiten %*% a$small$neg - diag(k))
  m$seconds <- proc.time()[["elapsed"]] - t0
  m
}

## One uniform per synthetic row, deciding its sign in the mixture, drawn with the package's generator on a stream of
## its own; the session's generator is put back where it was, so no other draw changes.
.mix_signs <- function(seed, m) {
  had <- exists(".Random.seed", envir = globalenv(), inherits = FALSE)
  st <- if (had) get(".Random.seed", envir = globalenv(), inherits = FALSE)
  on.exit(if (had) assign(".Random.seed", st, envir = globalenv()) else suppressWarnings(rm(".Random.seed", envir = globalenv())), add = TRUE)
  .set_task_seed(seed)
  stats::runif(m)
}

## ---- the prototype's code -------------------------------------------------------------------------------------------------
# An optional extension of the fitted native Gaussian latent residual generator.
# Base R. Inputs have already been put on the package's Gaussian rank scale.
# Nothing here reads the evaluated learner, a metric, folds or performance.
# Negative evidence, singularity, or no continuous pair means use native code.

.hj_logadd <- function(a, b) pmax(a,b) + log1p(exp(-abs(a-b)))
.hj_state <- function(Z, C) {
    U <- chol(C)
    B <- chol2inv(U)
    s <- sqrt(diag(B))
    R <- B / outer(s,s)
    list(R=R, s=s, H=sweep(Z %*% B,2L,s,"/"),
         lp=-sum(log(diag(U))) - 0.5*rowSums((Z %*% B)*Z))
}
# Conditional pair under C given all other coordinates.
.hj_cond <- function(st,i,j) {
    r <- -st$R[i,j]
    k <- (1-r)*(1+r)
    if (!is.finite(k) || k <= 0) return(NULL)
    a <- st$H[,i]
    b <- st$H[,j]
    list(r=r, w=1/(st$s[i]*st$s[j]*k),
         plus=(a+b)^2*(1+r)/(4*(1-r)),
         minus=(a-b)^2*(1-r)/(4*(1+r)))
}
# n by length(d), exact log likelihood change. Conditional variances,
# conditional means and the law of the other coordinates stay fixed.
.hj_dlp <- function(u,d) {
    r <- u$r
    v <- r + d/u$w
    if (any(!is.finite(v)) || any(abs(v) >= 1)) return(NULL)
    delta <- outer(u$plus,1/(1+r)-1/(1+v)) +
             outer(u$minus,1/(1-r)-1/(1-v))
    sweep(delta, 2L, 0.5*(log1p(-r*r)-log1p(-v*v)), "+")
}
.hj_grid <- function(pos,neg,i,j,f,first,wt=NULL) {
    a <- .hj_cond(pos,i,j)
    b <- .hj_cond(neg,i,j)
    if (is.null(a) || is.null(b)) return(NULL)
    d <- f * min(a$w*(1-a$r), b$w*(1+b$r))
    if (!first) d <- c(d,-f*min(a$w*(1+a$r),b$w*(1-b$r)))
    da <- .hj_dlp(a,d)
    db <- .hj_dlp(b,-d)
    if (is.null(da) || is.null(db)) return(NULL)
    ll0 <- .hj_logadd(pos$lp,neg$lp)
    dlog <- .hj_logadd(da+pos$lp, db+neg$lp)-ll0
    lr <- if (is.null(wt)) colSums(dlog) else colSums(wt*dlog)
    if (any(!is.finite(lr))) return(NULL)
    k <- which.max(lr)
    c(log_evidence=lr[k]+log(mean(exp(lr-lr[k]))), step=d[k], gain=lr[k])
}
# Leading order in squared amplitude of a single off-diagonal perturbation.
# With B = C^{-1}, standardized precision residuals have correlation B_ij/(s_i s_j).
.hj_rank <- function(st,wt=NULL) {
    z <- st$H
    n <- nrow(z)
    r <- st$R
    if (is.null(wt)) wt <- rep(1,n)
    x <- (crossprod(z^2-1,wt*(z^2-1)) - 4*r*crossprod(z,wt*z))/sum(wt) + 2*r*r
    x / (2*sqrt(1+4*r^2+r^4))
}
# residuals = observed latent scores minus fitted conditional means.
# C = covariance in *this same scale and coordinate order*, after regularization.
# df = residual degrees of freedom in the nuisance fit of scores on binary columns.
# For an intercept-only fit df = n-1. max_pairs limits work, not multiplicity.
# wt = optional fixed row weights. Use haven_cov_ols() for OLS residuals.
haven_cov_fit <- function(residuals,C,df=nrow(residuals)-1L,
                          max_pairs=nrow(residuals),wt=NULL) {
    Z <- as.matrix(residuals)
    C <- as.matrix(C)
    p <- ncol(Z)
    n <- nrow(Z)
    if (!is.null(wt) && (!is.numeric(wt) || !is.null(dim(wt)) || length(wt)!=n ||
        any(!is.finite(wt)) || any(wt<0 | wt>1) || sum(wt)<=0))
        stop("Bad row weights")
    if (!is.numeric(Z) || n<2L || !is.numeric(C) ||
        !identical(dim(C),c(p,p)) || !all(is.finite(Z)) ||
        !all(is.finite(C)) || !isSymmetric(unname(C),tol=1e-9) ||
        !is.numeric(df) || length(df)!=1L || !is.finite(df) ||
        !is.numeric(max_pairs) || length(max_pairs)!=1L ||
        is.na(max_pairs) || max_pairs < 1)
        stop("Check latent residuals, covariance, residual df and search budget")
    if (!is.null(colnames(Z)) && !is.null(colnames(C)) &&
        !identical(colnames(Z),colnames(C))) stop("Different predictor order")
    C <- (C+t(C))/2
    D <- C*0
    steps <- data.frame(i=integer(), j=integer(), increment=numeric(),
                        log_evidence=numeric(), log_gain=numeric())
    M <- p*(p-1)/2
    cutoff <- log(max(1,M)) + log(n)/2
    J <- ceiling(sqrt(n))
    best0 <- NA_real_
    count <- 0L
    result <- function(status) {
        active <- nrow(steps)>0L
        structure(list(status=status,active=active,C=C,D=D,steps=steps,
          pos=if (active) chol(C+D), neg=if (active) chol(C-D),
          grid_size=J, pairs=M, searched=count, threshold=cutoff,
          best_initial=best0, df=df),class="haven_cov_fit")
    }
    if (p<2L) return(result("no_pair"))
    if (df<=1) return(result("no_residual_df"))
    if (any(diag(C)<=0) || rcond(C) <= sqrt(.Machine$double.eps))
        return(result("ill_conditioned"))
    u <- tryCatch(.hj_state(Z,C),error=function(e) NULL)
    if (is.null(u)) return(result("non_positive_definite"))
    v <- u
    rank <- .hj_rank(u,wt)
    pairs <- which(upper.tri(rank),arr.ind=TRUE)
    # One frozen shortlist. All pairs if M<=n or max_pairs=Inf.
    idx <- order(rank[pairs],decreasing=TRUE)
    if (max_pairs<M) idx <- idx[seq_len(floor(max_pairs))]
    pairs <- pairs[idx,,drop=FALSE]
    count <- nrow(pairs)
    f <- seq_len(J)/(J+1)
    while (nrow(pairs)) {
        val <- rep(-Inf,nrow(pairs))
        delta <- gain <- val
        for (k in seq_len(nrow(pairs))) {
            g <- .hj_grid(u,v,pairs[k,1L],pairs[k,2L],f,!nrow(steps),wt)
            if (!is.null(g)) {
                val[k] <- g[1L]
                delta[k] <- g[2L]
                gain[k] <- g[3L]
            }
        }
        w <- which.max(val)
        if (!nrow(steps)) best0 <- val[w]
        if (val[w] <= cutoff) break
        i <- pairs[w,1L]
        j <- pairs[w,2L]
        test <- D
        test[i,j] <- test[j,i] <- delta[w]
        upd <- tryCatch({
            if (min(rcond(C+test),rcond(C-test))<=sqrt(.Machine$double.eps))
                NULL else list(.hj_state(Z,C+test),.hj_state(Z,C-test))
        },error=function(e) NULL)
        if (is.null(upd)) break
        D <- test
        steps[nrow(steps)+1L,] <- list(i,j,delta[w],val[w],gain[w])
        u <- upd[[1L]]
        v <- upd[[2L]]
        pairs <- pairs[-w,,drop=FALSE]
    }
    result(if (nrow(steps)) "selected" else "native")
}

# fresh independent standard normals E, and one independent uniform per row.
# For exact control pairing supply the same E and native residual draw.
# For a non-Cholesky native factor E can be obtained as native %*% solve(chol(C)).
haven_cov_draw <- function(fit,E,uniform=NULL,native=NULL) {
    E <- as.matrix(E)
    if (!inherits(fit,"haven_cov_fit") || !is.numeric(E) ||
        ncol(E)!=ncol(fit$C) || any(!is.finite(E))) stop("Check innovations")
    if (!fit$active) {
        if (!is.null(native)) {
            if (!is.matrix(native) || !identical(dim(E),dim(native)) ||
                !is.numeric(native) || any(!is.finite(native))) stop("Bad control")
            return(native)
        }
        if (ncol(E)==0L) return(E)
        if (fit$status %in% c("non_positive_definite","ill_conditioned"))
            stop("Use the original native residual draw for a singular baseline")
        L <- tryCatch(chol(fit$C),error=function(e) NULL)
        if (is.null(L)) stop("Supply the native draw for a singular baseline")
        return(E %*% L)
    }
    if (is.null(uniform)) uniform <- stats::runif(nrow(E))
    if (!is.numeric(uniform) || length(uniform)!=nrow(E) ||
        any(!is.finite(uniform)) || any(uniform<0 | uniform>1))
        stop("Need one independent uniform per row")
    use <- uniform < 0.5
    z <- matrix(0,nrow(E),ncol(E),dimnames=list(NULL,colnames(fit$C)))
    z[use,] <- E[use,,drop=FALSE] %*% fit$pos
    z[!use,] <- E[!use,,drop=FALSE] %*% fit$neg
    z
}

# The feature to sum in BASELINE latent draws Z when auditing the fitted D.
# It is the score in s at 0 for covariances C +/- sqrt(s)D.
haven_cov_feature <- function(fit,Z) {
    Z <- as.matrix(Z)
    if (!inherits(fit,"haven_cov_fit") || !is.numeric(Z) ||
        ncol(Z)!=ncol(fit$C) || any(!is.finite(Z))) stop("Check latent residuals")
    if (!fit$active) return(rep(0,nrow(Z)))
    U <- chol(fit$C)
    W <- backsolve(U,diag(ncol(U)))
    A <- t(W) %*% fit$D %*% W
    X <- Z %*% W
    XA <- X %*% A
    S <- (rowSums(XA*X)-sum(diag(A)))/2
    S^2/2 + sum(A*A)/4 - rowSums(XA^2)/2
}

# Requires joint_generator.R. Keep the existing inverse marginal maps,
# covariate smoothing, working mean, residual scale and outcome mechanism.
# The package supplies the exact residuals and covariance it actually uses.
#
# The fitted model for Gaussian ranks has design matrix B, including intercept.
# 'divisor' is the denominator of residual cross-products BEFORE regularization.
# Examples: divisor = n, or divisor = n - rank(B), as appropriate.
# Set y_score=NULL in the main X-only experiment. For an OPTIONAL joint
# innovation experiment pass one fitted standard normal coordinate per outcome.
haven_cov_ols <- function(residuals,C,B,divisor,y_score=NULL,
                          max_pairs=nrow(residuals)) {
    R <- as.matrix(residuals)
    B <- as.matrix(B)
    C <- as.matrix(C)
    n <- nrow(R)
    p <- ncol(R)
    if (!is.numeric(B) || nrow(B)!=n || !all(is.finite(B)) ||
        !ncol(B) || !is.numeric(R) || !all(is.finite(R)) ||
        !is.numeric(C) || !identical(dim(C),c(p,p))) stop("Check native inputs")
    qrB <- qr(B)
    df <- n-qrB$rank
    Q <- qr.Q(qrB)[,seq_len(qrB$rank),drop=FALSE]
    v <- pmax(0,pmin(1,1-rowSums(Q^2)))
    if (!is.numeric(divisor) || length(divisor)!=1L || !is.finite(divisor) ||
        (df>1 && divisor<=0)) stop("Supply the native covariance divisor")
    r <- if (df>1) df/divisor else 1
    # Rows of zero residual leverage carry no information.
    good <- v > sqrt(.Machine$double.eps)
    v[!good] <- 0
    R[!good,] <- 0
    R[good,] <- R[good,,drop=FALSE] * sqrt(r/v[good])
    if (!is.null(y_score)) {
        if (!is.numeric(y_score) || !is.null(dim(y_score)) ||
            length(y_score)!=n || !all(is.finite(y_score)))
            stop("Check the outcome coordinate")
        if (!is.null(colnames(R)) && !is.null(colnames(C)) &&
            !identical(colnames(R),colnames(C))) stop("Different predictor order")
        R <- cbind(R,.outcome=y_score)
        C <- rbind(cbind(C,rep(0,p)),c(rep(0,p),1))
        dimnames(C) <- list(colnames(R),colnames(R))
    }
    fit <- haven_cov_fit(R,C,df=df,max_pairs=max_pairs,wt=if(df>1) v^2 else NULL)
    fit$x_dim <- p
    fit$joint <- !is.null(y_score)
    fit$effective_weight <- sum(v^2)
    fit$variance_factor <- r
    fit
}

# OPTIONAL. Each fitted donor gets the midpoint of its rank interval.
# For ties use the common midpoint of the union of the tied intervals.
haven_donor_score <- function(donors) {
    stopifnot(is.numeric(donors),is.null(dim(donors)),all(is.finite(donors)),
              length(donors)>1L)
    stats::qnorm((rank(donors,ties.method="average")-.5)/length(donors))
}
# Apply exactly the native Gaussian jitter AFTER selecting the ordered donor.
haven_draw_donor <- function(z,donors,jitter,bandwidth=length(donors)^(-1/3)) {
    stopifnot(is.numeric(z),all(is.finite(z)),is.numeric(donors),
              length(donors)>1L,all(is.finite(donors)),is.numeric(jitter),
              length(jitter)==length(z),all(is.finite(jitter)),
              is.numeric(bandwidth),length(bandwidth)==1L,is.finite(bandwidth),
              bandwidth>=0)
    id <- pmin(length(donors),floor(stats::pnorm(z)*length(donors))+1)
    (sort(donors)[id]+bandwidth*jitter)/sqrt(1+bandwidth^2)
}
# OPTIONAL. A binary success is a lower-tail latent uniform. v comes
# from an independent recorded randomization stream. Preserve native
# probabilities (which must be strictly between zero and one).
haven_binary_score <- function(y,prob,v) {
    stopifnot(all(y %in% c(0,1)),is.numeric(prob),length(y)==length(prob),
              is.numeric(v),length(v)==length(y),all(prob>0 & prob<1),
              all(v>0 & v<1))
    # upper-tail arithmetic avoids rounding to one with large fitted prob.
    z <- numeric(length(y))
    ok <- y==1
    z[ok] <- stats::qnorm(log(prob[ok])+log(v[ok]),log.p=TRUE)
    z[!ok] <- stats::qnorm(log1p(-prob[!ok])+log1p(-v[!ok]),
                     lower.tail=FALSE,log.p=TRUE)
    z
}
haven_draw_binary <- function(z,prob) {
    stopifnot(is.numeric(z),all(is.finite(z)),is.numeric(prob),
              length(z)==length(prob),all(prob>0 & prob<1))
    as.integer(z <= stats::qnorm(prob))
}

# Input the package's actual native zero-mean latent residual draw.
# This lets paired arms share the same innovation even for a non-Cholesky
# native factor. One independent uniform per row controls covariance signs.
# Joint arm needs the same independent N(0,1) y innovation under both laws.
haven_native_draw <- function(fit,native_x,uniform,y_normal=NULL) {
    if (is.null(fit$x_dim) || !is.matrix(native_x) || !is.numeric(native_x) ||
        ncol(native_x)!=fit$x_dim || any(!is.finite(native_x)))
        stop("Fit with haven_cov_ols and check dimensions")
    n <- nrow(native_x)
    z <- native_x
    if (fit$joint) {
        if (!is.numeric(y_normal) || length(y_normal)!=n ||
            any(!is.finite(y_normal)) || !is.null(dim(y_normal))) stop("Check y_normal")
        z <- cbind(z,.outcome=y_normal)
    }
    out <- z
    if (!is.null(fit$conditional)) {
        a <- fit$conditional
        R <- z %*% a$residual_map
        E <- R %*% a$whiten
        draw <- haven_cov_draw(a$small,E,uniform)
        out[,a$j] <- z[,a$j,drop=FALSE] + (draw-R)
    } else if (fit$active) {
        E <- t(forwardsolve(t(chol(fit$C)),t(z)))
        out <- haven_cov_draw(fit,E,uniform)
    }
    list(x=out[,seq_len(fit$x_dim),drop=FALSE],
         y=if (fit$joint) out[,fit$x_dim+1L] else y_normal,
         baseline_feature=if (!is.null(fit$conditional))
             haven_cov_feature(fit$conditional$small,R) else haven_cov_feature(fit,z))
}

# Estimate the coefficient of the fourth-order density component along
# the selected direction. Call ONCE after haven_cov_ols. The population
# calculation conditions on a fixed direction. Reusing training rows
# for the search and the coefficient is a plug-in step in the prototype.
#
# residuals and B must be the same native raw latent residuals and design
# used for haven_cov_ols(). Supply y_score for an augmented fit only.
haven_cov_project <- function(fit,residuals,B,y_score=NULL) {
    if (!inherits(fit,"haven_cov_fit") || is.null(fit$x_dim) ||
        !is.null(fit$projection)) stop("Use an unprojected haven_cov_ols fit")
    if (!fit$active) {
        fit$projection <- list(status="native",raw=NA_real_,s=0)
        return(fit)
    }
    Z <- as.matrix(residuals)
    B <- as.matrix(B)
    n <- nrow(Z)
    p <- ncol(Z)
    if (!is.numeric(Z) || !is.numeric(B) || !all(is.finite(Z)) ||
        !all(is.finite(B)) || nrow(B)!=n || p!=fit$x_dim ||
        fit$joint==is.null(y_score) ||
        (fit$joint && (length(y_score)!=n || !is.numeric(y_score) ||
         !is.null(dim(y_score)) || any(!is.finite(y_score)))))
        stop("Check input dimensions and outcome coordinate")
    qrB <- qr(B)
    if (n-qrB$rank != fit$df) stop("Changed residual design")
    Q <- qr.Q(qrB)[,seq_len(qrB$rank),drop=FALSE]
    M <- diag(n) - tcrossprod(Q)
    v <- diag(M)
    W <- backsolve(chol(fit$C),diag(ncol(fit$C)))
    A <- t(W) %*% fit$D %*% W
    Z <- Z * sqrt(fit$variance_factor)
    if (fit$joint) Z <- cbind(Z,y_score)
    X <- Z %*% W
    U <- X %*% A
    # V_ii = diag(v_i I_p, 1) when there is a separately observed outcome.
    # Compute contractions once. For i != j the outcome block is zero.
    ix <- seq_len(p)
    G <- A[ix,ix,drop=FALSE]
    g2 <- sum(G*G)
    Jx <- g2^2/8 + sum((G %*% G)^2)/4
    lin <- rowSums(X*U) - v*sum(diag(G))
    quad <- v*rowSums(U[,ix,drop=FALSE]^2)
    tr2 <- v^2*g2
    info <- Jx * sum(M^4)
    if (fit$joint) {
        a <- A[ix,p+1L]
        if (abs(A[p+1L,p+1L])>1e-8)
            stop("Outcome coordinate must have a separate variance-one block")
        a2 <- sum(a^2)
        tr2 <- tr2 + 2*v*a2
        quad <- quad + U[,p+1L]^2
        # trace((V_ii A)^4) = v^4 tr(G^4) + 4v^3||Ga||² + 2v²||a||⁴.
        info <- info + sum(v^3)*(g2*a2/2 + sum((G%*%a)^2)) + sum(v^2)*a2^2
    }
    score <- sum(lin^2/8 + tr2/4 - quad/2)
    if (!is.finite(info) || info<=0 || !is.finite(score))
        stop("Degenerate projection information. Inspect latent inputs.")
    raw <- score/info
    s <- min(1,max(0,raw))
    fit$proposal_D <- fit$D
    fit$D <- sqrt(s)*fit$D
    fit$projection <- list(status="projected",raw=raw,s=s,score=score,
                           information=info,null_sd_fixed=1/sqrt(info))
    fit$active <- s>0
    fit$status <- if (s==0) "projected_native" else "projected"
    fit$pos <- if (s>0) chol(fit$C+fit$D)
    fit$neg <- if (s>0) chol(fit$C-fit$D)
    fit
}

# Adapter for native OLS residuals. Default is X only. For an optional
# extra outcome coordinate pass the SAME prepared vector to all functions.
haven_joint_fit <- function(residuals,C,B,divisor,y_score=NULL,
                            max_pairs=nrow(residuals)) {
    fit <- haven_cov_ols(residuals,C,B,divisor,y_score,max_pairs)
    fit <- haven_cov_project(fit,residuals,B,y_score)
    .hj_cache(fit)
}

# Only the changed coordinates require new draws. Their conditional mean
# and all other coordinates can be shared exactly with the native control.
.hj_cache <- function(fit) {
    if (!fit$active) return(fit)
    j <- which(rowSums(abs(fit$D))>0)
    P <- chol2inv(chol(fit$C))
    H <- chol2inv(chol(P[j,j,drop=FALSE]))
    D <- fit$D[j,j,drop=FALSE]
    small <- structure(list(active=TRUE,C=H,D=D,pos=chol(H+D),neg=chol(H-D)),
                       class="haven_cov_fit")
    fit$conditional <- list(j=j,small=small,
              residual_map=P[,j,drop=FALSE]%*%H,whiten=backsolve(chol(H),diag(length(j))))
    fit
}
