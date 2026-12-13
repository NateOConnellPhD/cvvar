// x %*% y as R's matprod (no NaN): dgemv for one column, dgemm otherwise. Used by wmcal.cpp. It sits in a file of
// its own because R's BLAS header and Armadillo's declare the complex BLAS routines (zgemm, zgemv, zherk) with
// different types, and clang refuses the two declarations in one file.

#define USE_FC_LEN_T
#include <Rconfig.h>
#include <R_ext/RS.h>
#include <R_ext/BLAS.h>
#ifndef FCONE
#define FCONE
#endif
#include <cstddef>
#include <vector>

std::vector<double> matprod_blas(const double* x, int nrx, int ncx, const double* y, int nry, int ncy) {
  std::vector<double> z((std::size_t) nrx * ncy, 0.0); int ione = 1; double one = 1.0, zero = 0.0;
  if (nrx == 0 || ncx == 0 || nry == 0 || ncy == 0) return z;
  if (ncy == 1) F77_CALL(dgemv)("N", &nrx, &ncx, &one, x, &nrx, y, &ione, &zero, z.data(), &ione FCONE);
  else if (nrx == 1) F77_CALL(dgemv)("T", &nry, &ncy, &one, y, &nry, x, &ione, &zero, z.data(), &ione FCONE);
  else F77_CALL(dgemm)("N", "N", &nrx, &ncy, &ncx, &one, x, &nrx, y, &nry, &zero, z.data(), &nrx FCONE FCONE);
  return z;
}
