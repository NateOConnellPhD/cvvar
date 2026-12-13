# Simulations of the HAVEN paper

The drivers behind the simulation tables of O'Connell and Speiser (2026),
*Efficient estimation of cross-validation variance*. Each one fits the models
with their own packages, as a user does, and passes the fits to cvvar's
exported functions, so the simulations run the same code a user runs.

`vignette("simulations", package = "cvvar")` describes the design and how to
run each driver. The output folder is set with
`options(cvvar.sim_dir = "<folder>")` before a driver is sourced; by default
it is `cvvar_simulations` in the working directory.

The comparison with the bootstrap of Cai et al. (2025) is not part of the
package. Its code is distributed with the paper's reproduction files.
