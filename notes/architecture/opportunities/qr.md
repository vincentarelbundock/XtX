# Skipping an empty QR refinement search

[The QR implementation](../../../c/src/chol.c) returns the original Cholesky factor when the sequential search in `split` finds no difficult column in an unshifted design of certain full rank. A sufficient test can detect this situation using two triangular traversals and one work vector. Rank, pivot order, choice of shift and the returned factor are unchanged.

Apply the test only after the ordinary local, unpivoted Cholesky succeeds and the shift decision has been made. This also inherits the existing bounds on nonzero diagonal entries of the Gram (between 1e−280 and 1e280). If the test cannot decide, use the original search.

## Bounding the inverse

Write D for the diagonal matrix of computed column norms, R for the original upper Cholesky factor, C = R D⁻¹, and M for R with its strict upper triangle replaced by negative absolute values. Triangular substitution gives elementwise |C⁻¹| ≤ D M⁻¹. All entries of the latter are nonnegative. Its maximum column sum U and maximum row sum V bound the two induced norms of C⁻¹. Solve Mᵀ y = D 1 and M x = 1, and take the maxima of y and D x respectively. Consequently the smallest eigenvalue of Cᵀ C is at least 1/(U V).

## Rounding model

Use IEEE binary64 round-to-nearest, gradual underflow and the conventional componentwise backward error for a successful double-precision Cholesky factorization. For p columns let g = (2p + 12) DBL_EPSILON, e = p g. Decline if 32 e ≥ 1. The usual bound γₖ = ku/(1−ku), with u = DBL_EPSILON/2 and k ≤ 2p + 12, is then smaller than g. This covers one product and one addition per entry plus divisions, square roots and normalization. The argument assumes the BLAS and LAPACK implementation satisfies these bounds.

Each nonnegative substitution step underestimates the corresponding exact operation on its inputs by at most a fraction g. Every path uses at most p steps. Thus each computed maximum is at least (1−g)ᵖ ≥ 1−e times the exact maximum. Tiny products in the first substitution are added to a sum starting at Dⱼ ≥ 1e−140 and in the other to a sum starting at one. Even p losses of DBL_MIN are negligible compared with the slack in g. Decline on nonfinite bounds. Write L for the resulting lower bound (1−e)²/(Ucomputed Vcomputed).

## Why a separate factorization in split is safe

Let A have diagonal one and the off-diagonals that `split` computes by dividing the upper Gram entries by both norms. The Cholesky backward error in normalized entry ij is bounded by g ‖Cᵢ‖ ‖Cⱼ‖. The diagonal equation bounds each squared column norm by (1+3u)/(1−g). Including the two normalization divisions gives |Cᵀ C − A| ≤ 8g entrywise. In these units even underflow at the smallest Gram diagonal costs at most DBL_MIN / 1e−280 per operation. Hence λmin(A) ≥ L − 8e, also for every leading submatrix.

Proceed by induction through the sequential search. Suppose its accepted triangular prefix E has |EᵀE − Aprev| ≤ 8g entrywise, so each column has norm below two. For the new normalized column with earlier entries a, the forward solution x has each residual bounded by g (2 + 2 ‖x‖). Put t = 1/max(1, ‖x‖). The matrix

    [ EᵀE   t Eᵀx ]
    [ t xᵀE   1   ]

differs by at most 8g per entry from A's corresponding principal submatrix with off-diagonal block scaled by t. That scaled matrix is a convex combination of the principal submatrix and its block diagonal. Its smallest eigenvalue is at least L − 8e. The displayed matrix therefore has minimum eigenvalue at least L − 16e. When positive, its Schur complement 1 − t² ‖x‖² is positive, forcing ‖x‖ < 1. This works for each partial forward solve as well. With t = 1 the complement is at least L − 16e. Rounding the dot, subtraction and square root leaves a positive pivot and a new diagonal residual bounded by 4g. The extended factor F therefore maintains the prefix invariant.

For the backward solution b, put z = (−b, 1). The triangular solve residual has norm at most 3g √p ‖z‖ by the column norm bound. Its square and the rounded pivot square give

    (L − 16e − 9p g²) ‖z‖² ≤ d (1 + 3u),

where d is the computed residual before the square root. The inverse of every trailing triangular block is a submatrix of the inverse, so the same norm bounds keep the intermediate backward solves in range. The original comparison uses rounded 1 + bᵀb and XTX_QR_CENTER × d. The sufficient test

    L > 32e + (1 + 8g)/XTX_QR_CENTER

covers the two matrix perturbations, triangular solve residual, final comparison and arithmetic in the bound. It uses the existing numerical criterion and a dimension-dependent rounding allowance. It does not depend on measured speed or the distribution of factor levels.

The [small C check](qr-check.c) compares the screen with the sequential search on scaled nearly dependent pairs and a balanced crossing. It exercises both acceptance and refusal. This is a numerical argument under the stated implementation assumptions, with no claim about arbitrary vendor kernels.
