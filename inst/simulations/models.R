## =================================================================================================
## The models of the simulations, fit to a dataset the way a user fits them. haven() refits each one from its
## fitted object (logistic and linear regression, the tree, the forest, the lasso); the
## seven-nearest-neighbor rule has no fitted object in R and is given as a cv_model.
## =================================================================================================

## The seven-nearest-neighbor rule: unscaled Euclidean distance, the mean outcome of the 7 nearest
## training observations (FNN).
sim_knn7 <- function() {
  m <- cvvar::cv_model(
    fit = function(x, y, seed) list(x = x, y = y),
    predict = function(obj, newx) as.numeric(cvvar:::.knn_predict_cpp(obj$x, as.numeric(obj$y), newx, 7L)),
    name = "knn")
  ## a whole K-fold run in one C++ call; identical to FNN::get.knnx with rowMeans, to the last bit, on every grid
  ## dataset checked (156 of 156)
  m$run <- function(x, y, folds, K, seed = NULL) {
    p <- as.numeric(cvvar:::.knn_cv_cpp(x, as.numeric(y), as.integer(folds), as.integer(K), 7L))
    list(p = p, n_rank_deficient = 0L, n_not_converged = 0L, n_no_pred = 0L, n_warn = 0L)
  }
  m$cpp <- list(kind = 2L, k = 7L)                                   # for cvvar's block engine
  m
}

## Fit the models of a cell to the data frame df (outcome y). Returns the named list haven() takes.
## The model HAVEN evaluates for a fit in the simulations: the lasso predicts at lambda.min, passed explicitly
## (the package's default is glmnet's own, lambda.1se); every other fit is passed as it is.
sim_as_model <- function(fit, df, name) {
  if (inherits(fit, "cv.glmnet")) cvvar::as_cv_model(fit, df, name = name, s = "lambda.min", outcome = "y") else fit
}

## Every argument of a fitting call is a value, not a variable, because haven() evaluates the call again
## on each training set, possibly in another R process.
sim_fit_models <- function(df, part, models, quiet = FALSE) {
  binary <- part == "binary"
  preds <- setdiff(names(df), "y")
  out <- list()
  for (m in models) out[[m]] <- tryCatch(switch(m,
    glm = glm(y ~ ., family = binomial, data = df),
    lm = lm(y ~ ., data = df),
    lasso = do.call(glmnet::cv.glmnet, list(x = as.matrix(df[, preds, drop = FALSE]), y = df$y,
                                            family = if (binary) "binomial" else "gaussian", nfolds = 3)),
    knn = sim_knn7(),
    cart = if (binary) rpart::rpart(y ~ ., data = df, method = "class", control = rpart::rpart.control(minsplit = 10L, minbucket = 3L, cp = 0.001, xval = 0L))
           else rpart::rpart(y ~ ., data = df, method = "anova", control = rpart::rpart.control(minsplit = 10L, minbucket = 3L, cp = 0.001, xval = 0L)),
    rf = if (binary) ranger::ranger(y ~ ., data = df, probability = TRUE, num.trees = 150, min.node.size = 5)
         else ranger::ranger(y ~ ., data = df, num.trees = 150, min.node.size = 5),
    stop("Unknown model: ", m)),
    error = function(e) { if (!quiet) message("The ", m, " fit to the full data failed: ", conditionMessage(e)); structure(list(message = conditionMessage(e)), class = "sim_failed_fit") })
  out
}
