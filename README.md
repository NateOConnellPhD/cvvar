# cvvar

Variance and intervals for cross-validation estimates, by HAVEN (half-sample anchored variance, extrapolated to *n*).

A cross-validation estimate of predictive performance, an AUC from 10-fold CV, say, is a statistic of the data, and it has a variance. `cvvar` estimates that variance for any model and metric and gives an interval for the expected performance of the model fit to a training set of the size CV uses.

```r
# install.packages("remotes")
remotes::install_github("NateOConnellPhD/cvvar")
```

The package compiles C++ code, so macOS needs Xcode's command line tools (`xcode-select --install`). Nothing else is needed: the package links no BLAS, LAPACK or Fortran library.

If you fit random forests, we encourage you to install [rangerfast](https://github.com/NateOConnellPhD/ranger/tree/rangerfast), our fork of `ranger` that grows the same forests about twice as fast. cvvar then refits your `ranger` forests with it: the same forests, bit for bit, in about half the time, as long as your `ranger` is the version rangerfast reproduces (0.18.0, the current CRAN release).

```r
remotes::install_github("NateOConnellPhD/ranger@rangerfast")
```

## Use

Fit your model as you normally would, then give the fit and its data to `haven()`:

```r
library(cvvar)
library(future)
plan(multisession)                     # runs spread over the cores of this computer

fit <- ranger::ranger(y ~ ., data = df, probability = TRUE)
haven(fit, data = df, K = 10, R = 10, metric = "auc")
```

The CV procedure is the one you ran: `R` runs of `K`-fold CV with independent partitions, reported as their mean, and the variance returned is the variance of that mean. `haven()` makes two runs of `K`-fold CV on each half of every half-sample split and on each synthetic dataset of its working model and its halves, refitting the model on every training set, and corrects the squares of their means by `(1/2 - 1/R)` times their sample variance, which gives the second moment of a mean of `R` runs. `aux_runs` sets the number of runs on each; `aux_runs = R` runs the whole procedure on each, with nothing corrected. Every argument of your fitting call is kept, and the model's own random numbers are held fixed, so runs differ only by their data and their partitions. The cost is proportional to `aux_runs`, not to `R`.

Fitted objects of class `lm`, `glm`, `rpart`, `ranger` and `cv.glmnet` are refit from their calls. Any other model is given by how to fit it and how to predict from it:

```r
knn7 <- cv_model(
  fit     = function(x, y, seed) list(x = x, y = y),
  predict = function(obj, newx) {
    nn <- FNN::get.knnx(obj$x, newx, k = 7)$nn.index
    rowMeans(matrix(obj$y[nn], ncol = 7))
  },
  name = "knn7")
haven(knn7, data = df, outcome = "y", K = 5, R = 20)
```

Several models given as a list share the partitions, the splits, the synthetic data and one working model:

```r
haven(list(logistic = glm(y ~ ., family = binomial, data = df), forest = fit), data = df, K = 10, R = 10)
```

## What is reported

For each model and metric: the reported estimate (the mean of the `R` runs), its variance, the interval and its critical value (the derived critical value: the t quantile at the number of splits times a closed-form factor in the precision of the working model's ratio and the sampling term and, when a half runs fewer than `R` runs, in the share of the half-sample statistic that the run correction removes; `critical = "t"` gives the t quantile at the working degrees of freedom instead), whether the line has a null run (a fold whose held-out predictions are constant, such as a lasso that selects nothing; such fits enter like any other), and the ratio of coefficients to training observations for an unpenalized regression. The variance is that of the estimate as reported, for the procedure as run: `5`-fold, `20 x 5`-fold or `13 x 7`-fold each get the variance of that procedure, because the half-sample statistic and the working model's ratio are those of that procedure. `split_noise` is the sample variance of the `R` runs on the data, the variance the random partition adds to one run; it is reported and is not used in the variance. A line is marked (`null_fit`) when a fit in the reported cross-validation predicted a constant on a fold; for R squared no interval is issued on such a line, because the variance of the report is not identified there (`null_fit = "flag"` issues it anyway; see `?haven_score`).

## Pieces

- `haven_runs()` makes every model fit and keeps the raw output of every run; `haven_score()` computes every statistic from that output and fits nothing; `haven()` is both.
- `cv_design()`, `cv_design_loo()`: K-fold (optionally stratified by class) and leave-one-out, with leave-pair-out for the AUC.
- `cv_metric()`: 27 built-in metrics, all computed in C++. Binary: Brier, log-loss, AUC, PR-AUC, Gini, ranking loss, misclassification, accuracy, sensitivity, specificity, balanced accuracy, precision, F1, MCC, absolute error, spherical score. Continuous: MSE, RMSE, MAE, R², Huber, pinball, log-cosh, MSLE, MAPE, Poisson and Gamma deviance. Or a loss of your own.
- `wm_haven()`, `wm_ridge()`: working models.

## Simulations

The vignette `simulations` runs the simulations of O'Connell and Speiser (2026), the paper that introduces HAVEN, through the package's exported functions, as a user's analysis runs: `vignette("simulations", package = "cvvar")` after installing with `build_vignettes = TRUE`. The comparison with the bootstrap of Cai et al. (2025) is distributed with the paper's reproduction files, not with the package.

## Citation

If you use cvvar, please cite the HAVEN paper, and the theory paper for the variance identity it builds on. `citation("cvvar")` gives both.

O'Connell, N. S. and Speiser, J. L. (2026). Efficient estimation of cross-validation variance. Manuscript in preparation.

O'Connell, N. S. and Speiser, J. L. (2026). A theory of cross-validation variance. arXiv:2611.14463. <https://arxiv.org/abs/2611.14463>
