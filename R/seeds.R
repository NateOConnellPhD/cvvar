## Seeds ---------------------------------------------------------------------
##
## Every random draw in cvvar happens inside a task that starts with
## set.seed(<task seed>) under R's generator
## (Mersenne-Twister, Inversion, Rejection). A task's seed is a function of
## the dataset's seed and the task alone, so results do not depend on the
## number of workers or the order in which tasks run, and any task can be
## reproduced by itself.
##
## Some stages use the dataset seed plus a fixed offset; the others get a hash of
## (dataset seed, stage, indices); see seed_hash() in src/seeds.cpp.
##
## Stage            Seed                                    Draws
## ---------------  --------------------------------------  ----------------
## split_perm       base + 700001                           half-sample permutations P
## half             base + 710000 + 2 i + j  (j = 1, 2)     half runs of split i
## xgen             base + 200506                           covariate distribution
## wm_ridge         base + 950001                           ridge penalty CV
## wm_obs_cv        base + 960001                           B_obs folds / variance function
## wm_cal_data      base + 5000001 + i                      calibration dataset i
## wm_cal_folds     base + 5500001 + i                      folds of calibration dataset i
## syn_data         base + 3000001 + i                      synthetic dataset i (size n)
## syn_run          base + 3000001 + 1e8 + i                full run on synthetic dataset i
## full_run         base + 800000 + i                       full run i (new)
## syn_split        base + 3200001 + i                      halves of synthetic dataset i (new)
## syn_half         base + 3400000 + 2 i + j                half j of synthetic dataset i (new)
## all others       seed_hash(base, code, i, j, k)          (new)
##
## The CV procedure is R runs of K-fold CV. On every block cvvar runs the procedure on (a half, a lower-layer block, a
## synthetic dataset and its halves), run r > 1 draws its folds from the stage's seed above with the dataset seed
## replaced by seed_hash(base, procedure_run, r); run 1 uses the dataset seed itself. See .run_base() in R/runs.R.

.RNG_KIND <- c("Mersenne-Twister", "Inversion", "Rejection")

#' A map from any number to a valid set.seed() seed
#' @noRd
safe_seed <- function(x) {
  z <- as.double(x) %% (.Machine$integer.max - 1)
  as.integer(z + 1)
}

## codes for hashed stages; append only, never renumber
.SEED_CODES <- c(smooth_x = 1L, smooth_e = 2L, layer_perm = 3L, layer_block = 4L,
                 syn_layer_perm = 5L, syn_layer_block = 6L, mc_draws = 7L,
                 full_folds = 8L, model = 9L, truth = 10L, procedure_run = 11L, mix_sign = 12L)

#' Seed of one task
#'
#' @param base The dataset's seed.
#' @param stage Stage name (see the table at the top of R/seeds.R).
#' @param i,j,k Indices within the stage.
#' @return An integer seed in 1 .. 2^31 - 2.
#' @noRd
task_seed <- function(base, stage, i = 0, j = 0, k = 0) .task_seed_cpp(as.double(base), stage, as.double(i), as.double(j), as.double(k))
## the R code of task_seed(), kept for checking
.task_seed_r <- function(base, stage, i = 0, j = 0, k = 0) {
  b <- as.double(base)
  switch(stage,
         split_perm   = safe_seed(b + 700001),
         half         = safe_seed(b + 710000 + 2 * i + j),
         xgen         = safe_seed(b + 200003 + 503),
         wm_ridge     = safe_seed(b + 950001),
         wm_obs_cv    = safe_seed(b + 960001),
         wm_cal_data  = safe_seed(b + 5000001 + i),
         wm_cal_folds = safe_seed(b + 5500001 + i),
         syn_data     = safe_seed(b + 3000001 + i),
         syn_run      = safe_seed(b + 3000001 + 1e8 + i),
         full_run     = safe_seed(b + 800000 + i),
         syn_split    = safe_seed(b + 3200001 + i),
         syn_half     = safe_seed(b + 3400000 + 2 * i + j),
         {
           code <- .SEED_CODES[stage]
           if (is.na(code)) stop("Unknown seed stage: ", stage, call. = FALSE)
           .seed_hash(b, code, as.double(i), as.double(j), as.double(k))
         })
}

## Set the task's generator and seed. Inside tasks the generator is owned by
## cvvar; the caller's state is restored once, by the exported functions.
.set_task_seed <- function(seed) {
  if (!identical(RNGkind(), .RNG_KIND)) suppressWarnings(do.call(RNGkind, as.list(.RNG_KIND)))
  set.seed(seed)
  invisible(seed)
}

## Save the caller's generator and seed; returns a function that restores them.
.save_rng <- function() {
  kind <- RNGkind()
  had <- exists(".Random.seed", envir = globalenv(), inherits = FALSE)
  state <- if (had) get(".Random.seed", envir = globalenv(), inherits = FALSE) else NULL
  function() {
    suppressWarnings(do.call(RNGkind, as.list(kind)))
    if (had) assign(".Random.seed", state, envir = globalenv())
    else if (exists(".Random.seed", envir = globalenv(), inherits = FALSE)) rm(".Random.seed", envir = globalenv())
    invisible(NULL)
  }
}
