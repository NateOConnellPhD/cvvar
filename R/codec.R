## Encoding the data for the working model ---------------------------------------
##
## The working model draws numbers. The predictors are encoded column by
## column into a numeric matrix, synthetic rows are drawn in that encoding,
## and they are decoded back into the user's columns before any model sees
## them, so every model receives synthetic data in the form of its own data.
##
##   numeric column with more than two values   continuous, as is
##   column with exactly two values             one 0/1 column (smaller value or FALSE -> 0)
##   column with one value                      as is
##   factor or character with L levels          L - 1 indicator columns for levels 2..L
##
## A factor's indicators are binary columns, which the covariate distribution
## draws jointly as observed rows, so every synthetic row has exactly one level.
## For a numeric matrix of 0/1 and continuous columns the encoding is the
## identity.

.make_codec <- function(X) {
  if (is.matrix(X)) X <- as.data.frame(X, stringsAsFactors = FALSE)
  if (!is.data.frame(X)) stop("The predictors must be a data frame or a matrix.", call. = FALSE)
  if (!ncol(X)) stop("There are no predictors.", call. = FALSE)
  if (anyNA(X)) stop("The predictors have missing values. cvvar needs complete data.", call. = FALSE)
  cols <- lapply(names(X), function(nm) {
    v <- X[[nm]]
    if (is.factor(v) || is.character(v)) {
      lev <- if (is.factor(v)) levels(v) else sort(unique(v))
      return(list(name = nm, type = "factor", levels = lev, ordered = is.ordered(v), character = is.character(v),
                  enc = if (length(lev) > 1L) make.names(paste(nm, lev[-1], sep = "."), unique = TRUE) else character(0)))
    }
    if (is.logical(v)) return(list(name = nm, type = "binary", values = c(FALSE, TRUE), logical = TRUE, enc = nm))
    if (!is.numeric(v)) stop("Column '", nm, "' has class ", class(v)[1], "; cvvar handles numeric, logical, factor and character predictors.", call. = FALSE)
    u <- sort(unique(v))
    if (length(u) == 2L) return(list(name = nm, type = "binary", values = u, logical = FALSE, integer = is.integer(v), enc = nm))
    list(name = nm, type = "numeric", integer = is.integer(v), enc = nm)
  })
  names(cols) <- names(X)
  structure(list(cols = cols, names = names(X), enc_names = unlist(lapply(cols, `[[`, "enc"), use.names = FALSE)), class = "cvvar_codec")
}

.encode <- function(codec, X) {
  if (is.matrix(X)) X <- as.data.frame(X, stringsAsFactors = FALSE)
  n <- nrow(X); out <- matrix(0, n, length(codec$enc_names), dimnames = list(NULL, codec$enc_names))
  for (cl in codec$cols) {
    v <- X[[cl$name]]
    if (cl$type == "factor") { v <- as.character(v); for (k in seq_along(cl$enc)) out[, cl$enc[k]] <- as.numeric(v == cl$levels[k + 1L]) }
    else if (cl$type == "binary") out[, cl$enc] <- as.numeric(v == cl$values[2])
    else out[, cl$enc] <- as.numeric(v)
  }
  out
}

.decode <- function(codec, M) {
  n <- nrow(M); out <- vector("list", length(codec$cols)); names(out) <- codec$names
  for (cl in codec$cols) {
    out[[cl$name]] <- if (cl$type == "factor") {
      idx <- rep(1L, n)
      for (k in seq_along(cl$enc)) idx[M[, cl$enc[k]] > 0.5] <- k + 1L
      v <- cl$levels[idx]
      if (cl$character) v else factor(v, levels = cl$levels, ordered = cl$ordered)
    } else if (cl$type == "binary") {
      v <- cl$values[1L + (M[, cl$enc] > 0.5)]
      if (isTRUE(cl$integer)) as.integer(v) else v
    } else as.numeric(M[, cl$enc])
  }
  as.data.frame(out, stringsAsFactors = FALSE, optional = TRUE)
}

## The outcome: binary (two values; the larger value, TRUE, or the second
## factor level is 1) or continuous (numeric with more than two values).
.make_outcome <- function(y) {
  if (anyNA(y)) stop("The outcome has missing values.", call. = FALSE)
  if (is.factor(y) || is.character(y) || is.logical(y)) {
    lev <- if (is.factor(y)) levels(y) else if (is.logical(y)) c(FALSE, TRUE) else sort(unique(y))
    lev_used <- if (is.factor(y)) levels(droplevels(y)) else lev
    if (length(lev_used) != 2L) stop("A factor, character or logical outcome must have exactly two values.", call. = FALSE)
    return(list(type = "binary", levels = lev, positive = lev_used[2], class = class(y)[1],
                y01 = as.numeric(as.character(y) == as.character(lev_used[2]))))
  }
  if (!is.numeric(y)) stop("The outcome must be numeric, logical, a factor or character.", call. = FALSE)
  u <- sort(unique(y))
  if (length(u) == 2L) return(list(type = "binary", levels = u, positive = u[2], class = class(y)[1], y01 = as.numeric(y == u[2])))
  if (length(u) < 2L) stop("The outcome is constant.", call. = FALSE)
  list(type = "continuous", class = class(y)[1], y01 = as.numeric(y))
}

## Outcome in the user's form from its 0/1 or numeric coding.
.decode_outcome <- function(oc, y) {
  if (oc$type == "continuous") return(y)
  lev <- oc$levels; neg <- setdiff(lev, oc$positive)[1]
  v <- ifelse(y > 0.5, as.character(oc$positive), as.character(neg))
  switch(oc$class,
         factor = factor(v, levels = as.character(lev)),
         ordered = factor(v, levels = as.character(lev), ordered = TRUE),
         logical = as.logical(v),
         character = v,
         integer = as.integer(v),
         as.numeric(v))
}

## The original values of the columns `vars` (all predictors if NULL) of an encoded matrix, as a numeric matrix,
## without building a data frame. NULL if one of them is a factor or character column (decode those with .decode()).
.decode_numeric <- function(codec, M, vars = NULL) {
  if (is.null(vars)) vars <- codec$names
  cols <- codec$cols[vars]
  type <- vapply(cols, `[[`, "", "type"); if (any(type == "factor")) return(NULL)
  bin <- type == "binary"
  vv <- vapply(cols, function(cl) if (cl$type == "binary") as.numeric(cl$values) else c(NA_real_, NA_real_), numeric(2))
  .decode_numeric_cpp(M, match(vapply(cols, `[[`, "", "enc"), colnames(M)), bin, vv[1, ], vv[2, ], vars)
}
## the R code of .decode_numeric(), kept for checking
.decode_numeric_r <- function(codec, M, vars = NULL) {
  if (is.null(vars)) vars <- codec$names
  cols <- codec$cols[vars]
  if (any(vapply(cols, function(cl) cl$type == "factor", TRUE))) return(NULL)
  out <- matrix(0, nrow(M), length(vars), dimnames = list(NULL, vars))
  for (j in seq_along(cols)) { cl <- cols[[j]]
    out[, j] <- if (cl$type == "binary") as.numeric(cl$values[1L + (M[, cl$enc] > 0.5)]) else M[, cl$enc] }
  out
}
