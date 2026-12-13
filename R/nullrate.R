## The two-regime null-rate step ---------------------------------------------
##
## H(y, r) = Phi(y) - Phi2(y, y; -r / (1 - r)) for 0 <= r <= 1/2, with Phi2 the
## bivariate normal distribution function at two equal arguments. H is
## Phi(y) Phi(-y) at r = 0 and min(Phi(y), Phi(-y)) at r = 1/2.

## .pbvn_eq, .dbvn_eq, .H, .H_y, .H_r and .null_rate_step (steps 1 to 4 of Section 5a) are in src/nullrate.cpp.

## The two null-rate terms of the degrees of freedom (Section 5a), relative to V^2.
.null_rate_df_terms <- function(st, A, V, p01, p11, B)
  .null_rate_df_terms_cpp(st$Y, st$Y_n, st$r, st$s_Q, st$lambda_n, st$w_n, as.numeric(A), V, p01, p11, as.integer(B))
