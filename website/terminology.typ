#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [Terminology])
#metadata((title: "Terminology")) <website-metadata>

#title()

This page explains the notation and terms used in XtX, from formula coding to matrix operations and estimation.

$X$ has $n$ observations and $p$ columns. Row $i$ is $x_i^top$, $y$ is the response, $beta$ holds the coefficients, and $W = "diag"(w)$ holds the row weights. A prime and a superscript $top$ both mean transpose. The package name *XtX* stands for $X^top X$.

For example, `y ~ x * g` with groups A and B and reference level A gives the columns `(Intercept)`, `x`, `gB`, and `x:gB`. At $x=3$, the row is $(1,3,0,0)$ for A and $(1,3,1,3)$ for B. Multiplying either row by $beta$ gives its fitted value in a linear model.

See the guides for #link("r.html")[R] and #link("python.html")[Python] for the syntax, and #link("recipes/algebra.html")[Algebra] for worked examples.

#let glossary(..cells) = table(
  columns: (auto, 1fr, 1fr),
  table.header([*Term*], [*Meaning*], [*Example use*]),
  ..cells.pos(),
)

= From a formula to columns

#glossary(
  [Design matrix, model matrix], [The $n times p$ matrix of predictors after coding.], [`design_matrix()` builds the design for a regression.],
  [Model frame], [The variables and rows used to build the design.], [Keep $y$ aligned with $X$ after dropping incomplete rows.],
  [Response, predictor], [The outcome $y$ and an input used to explain it.], [Predict wages from hours worked and occupation.],
  [Coefficient], [A multiplier $beta_j$ on design column $j$.], [Read the slope in group A from the coefficient on `x`.],
  [Term], [One formula component, possibly spanning several columns.], [Remove all columns of `x:g` to test equal slopes.],
  [Intercept], [A column of ones.], [Estimate group A's mean at $x=0$.],
  [Factor, level, code], [A categorical variable, a possible value, and its integer index.], [Store B as code 2 in a factor with levels A and B.],
  [Indicator, dummy], [A column equal to 1 when a condition holds and 0 otherwise.], [`gB` marks observations in B.],
  [Contrast matrix], [A table giving the encoded row for each level.], [Apply the same coding to training and prediction data.],
  [Treatment coding], [The reference level has all indicators zero. Each other level gets one column.], [Interpret the coefficient of `gB` as B minus A at $x=0$.],
  [Main effect, interaction], [A term by itself, or products of columns from several terms.], [`x * g` includes `x`, `g` and `x:g`.],
  [Varying slope], [A predictor's coefficient depends on the group.], [The slope in B is $beta_x + beta_(x:B)$.],
  [Basis], [Columns of functions of a variable.], [Use $x$ and $x^2$ to fit a curve, or a spline for local flexibility.],
  [Formula plan, model spec], [Reusable coding rules, including training levels and transformations.], [Encode new rows with an R plan or Python `model_spec`.],
  [Counterfactual design], [The same rows with selected inputs changed.], [Compare predictions with every row assigned to A versus B.],
)

= Products and diagonals

#glossary(
  [Transpose], [$X^top$ exchanges rows and columns.], [$X^top y$ gives one sum of products per predictor.],
  [Inner product, dot product], [$a^top b = sum_i a_i b_i$ is a scalar.], [Compute one prediction $x_i^top beta$.],
  [Outer product], [$a b^top$ has entries $a_i b_j$.], [Add $w_i x_i x_i^top$ to a running Gram matrix.],
  [Matrix product], [Entry $(i,j)$ of $A B$ pairs row $i$ of $A$ with column $j$ of $B$.], [Predict several outcomes at once with $X B$.],
  [Elementwise product], [$(a ⊙ b)_i = a_i b_i$ for equal-length vectors.], [Multiply each residual by its own weight.],
  [Kronecker product], [$A ⊗ B$ replaces each $a_(i j)$ by the block $a_(i j) B$.], [Combine contrast matrices for two interacting factors.],
  [Crossproduct], [$X^top Z$ pairs columns of designs with aligned rows.], [Compute the block linking two sets of predictors.],
  [Gram matrix], [$G=X^top X$ contains all pairwise column inner products.], [Reuse $G$ to fit several responses.],
  [Weighted Gram], [$G=X^top W X = sum_i w_i x_i x_i^top$.], [Give precise observations more influence in weighted least squares.],
  [Augmented Gram], [Crossproducts of the columns of $X$ and $y$ together.], [A prepared function can return $X^top W X$, $X^top W y$ and $y^top W y$ for fitting and residual sums of squares.],
  [Block, submatrix], [$G_(I J)$ selects rows $I$ and columns $J$.], [Compute only the crossproducts of two formula terms.],
  [Diagonal], [$"diag"(A)$ extracts $A_(i i)$. On a vector it constructs a diagonal matrix.], [Extract variances from a covariance matrix.],
  [Gram diagonal], [$"diag"(X^top W X)$ gives $p$ weighted column sums of squares.], [Scale predictors or build a diagonal preconditioner.],
  [Quadratic diagonal], [$"diag"(X V X^top)$ gives $n$ values $x_i^top V x_i$.], [Get prediction variances without an $n times n$ matrix.],
  [Bilinear diagonal], [$"diag"(X V Z^top)$ pairs corresponding rows of two designs.], [Find the covariance of two predictions for each person. The variance of `D1 - D0` includes it.],
  [Jacobian], [The matrix of first derivatives $J_(i j) = partial f_i \/ partial beta_j$.], [For $f(beta)=X beta$, use $J=X$ to propagate coefficient uncertainty.],
  [Row scaling], [$W X$ multiplies row $i$ by $w_i$.], [Use $sqrt(W) X$ to obtain $X^top W X$ by an ordinary crossproduct.],
  [Design combination], [A sum or difference of compatible designs, possibly row-scaled.], [$(X_1-X_0) beta$ gives individual prediction differences.],
)

= Groups and repeated rows

#glossary(
  [Key, grouping], [A key identifies a group. A grouping maps each row to its group code $g_i$.], [`design_groups()` codes workers by employer and year.],
  [Cardinality], [The number of distinct values or tuples.], [Count distinct firms to size a table of group means.],
  [Cell], [A combination of levels of several factors.], [Accumulate moments for each observed firm–year pair.],
  [Grouped sum], [$sum_(i:g_i=j) w_i x_i$ adds weighted rows within group $j$.], [Compute cluster scores in one pass.],
  [Crosstab], [Entry $(a,b)$ sums weights where two keys equal $a$ and $b$.], [Count workers shared by two classifications.],
  [Lookup, broadcast], [Map a group value $u_j$ back to each row as $u_(g_i)$.], [Attach the employer mean to every worker.],
  [Moment], [A sum or average of powers or products.], [Store $sum w_i$, $sum w_i x_i$ and $sum w_i x_i^2$ for a local slope.],
  [Sufficient statistics], [Summaries retaining everything needed for a particular calculation.], [Recover a least-squares fit from crossproducts.],
  [Row pattern], [A distinct tuple of inputs to an operation, including any numeric keys.], [Two rows in one firm–year cell can have different hours and thus different patterns.],
  [Deduplication, compression], [Compute once per distinct input pattern, retaining multiplicities or weighted sums.], [Replace 1,000 identical design rows by one row with their total weight for $X^top W X$.],
  [Fixed effect], [A separate intercept for each group.], [Control for time-invariant differences between firms.],
  [Demeaning, within transformation], [Subtract each variable's group mean, $x_i - bar(x)_(g_i)$.], [Remove one set of fixed effects before regression.],
  [Projection, absorption], [Project onto nuisance columns $F$, then retain the remainder $(I-P_F)X$ to absorb them.], [Remove worker and firm effects jointly.],
)

= Solving linear systems

#glossary(
  [Right-hand side (RHS)], [The known $b$ in $A u=b$, or $B$ in $A U=B$.], [Solve for several response columns using the same operator.],
  [Identity, inverse], [$I v=v$. When $A$ is invertible, $A^(-1) A=I$.], [Solve $A u=b$ directly to obtain $A^(-1)b$.],
  [Rank, aliasing], [Rank counts independent columns. An aliased column is a linear combination of others.], [Detect the redundancy of an intercept and all group indicators.],
  [Null space], [All vectors $v$ such that $X v=0$.], [Identify coefficient changes that leave predictions unchanged.],
  [Symmetric, positive definite], [$A=A^top$ means symmetric. A symmetric matrix is positive definite if $v^top A v>0$ for every nonzero $v$.], [Check whether a Gram matrix admits a nonsingular Cholesky factor.],
  [Positive semidefinite], [The quadratic form can be zero but never negative.], [Recognize that $X^top X$ can be singular.],
  [Norm, condition number], [$norm(v)_2=sqrt(v^top v)$. For full column rank, $kappa_2(X)$ is the largest singular value divided by the smallest.], [Assess sensitivity to rounding. Forming $X^top X$ squares this condition number.],
  [Orthogonality], [Two vectors are orthogonal if $u^top v=0$. Orthonormal columns also have unit length.], [Check OLS residuals with $X^top e approx 0$.],
  [QR decomposition], [$X=Q R$ with orthonormal columns of $Q$ and upper triangular $R$.], [Solve least squares by back substitution after projecting $y$ onto $Q$.],
  [Pivoting], [Reorder columns during factorization.], [Move dependent columns aside when estimating rank.],
  [Cholesky factorization], [$G=R^top R$ for positive definite $G$ and upper triangular $R$.], [Reuse two triangular solves per response.],
  [Eigendecomposition], [$V=Q Lambda Q^top$ for symmetric $V$, with eigenvalues on the diagonal of $Lambda$.], [Express a quadratic form as a weighted sum of squares.],
  [Singular value decomposition (SVD)], [$A=U Sigma V^top$ with orthonormal singular vectors and nonnegative singular values.], [Find the numerical rank of a rectangular matrix.],
  [Schur complement], [Eliminating block $A$ from a symmetric system with upper-right block $B$ leaves $D-B^top A^(-1)B$.], [Solve for shared coefficients after eliminating group-specific slopes.],
  [Matrix-free operator], [A function applying $v mapsto G v$ without storing the full $G$.], [`gram_operator(X, weights = w)$mult(v)` computes $X^top W (X v)$ on a wide design.],
  [Preconditioner], [An inexpensive approximation to a system or its inverse.], [Divide by the Gram diagonal to balance column scales.],
  [Conjugate gradients (CG)], [An iterative solve for a symmetric positive definite system using matrix products.], [Use preconditioned CG (PCG) with `gram_operator()` for ridge regression.],
)

= Estimation and uncertainty

#glossary(
  [Linear predictor, offset], [$eta=X beta+o$ includes a known contribution $o$.], [Use log exposure as an offset in a count model.],
  [Fitted value, residual], [$hat(y)_i$ is a prediction on the fitted rows. The response residual is $e_i=y_i-hat(y)_i$.], [Find observations the model predicts poorly.],
  [Least squares, normal equations], [Minimize $e^top W e$ by solving $X^top W X beta=X^top W y$ for a linear model without offset.], [Fit ordinary least squares (OLS) with $W=I$.],
  [Residual sum of squares (RSS)], [$sum_i w_i e_i^2$ measures unexplained variation.], [Compare nested fits on the same weighted rows.],
  [Total sum of squares (TSS)], [$sum_i w_i (y_i-bar(y)_w)^2$ measures variation around the weighted mean.], [Compute $R^2 = 1 - "RSS" \/ "TSS"$ for a model with an intercept and positive TSS.],
  [Centering], [Subtract a column mean before computation.], [Improve numerical accuracy when a predictor has a large baseline.],
  [Ridge penalty], [Add $lambda norm(beta)_2^2$ to squared error.], [Stabilize a solve by adding $lambda I$ to the Gram matrix.],
  [GLM, link function], [A generalized linear model relates the conditional mean $mu$ to $eta$ by $g(mu)=eta$.], [Use the logit link for binary outcomes.],
  [Loss, gradient, Hessian], [A scalar objective, its vector of first derivatives and its matrix of second derivatives.], [Compute a Newton step from the gradient and curvature.],
  [Score, information], [The score is the gradient of the log likelihood. Observed information is its negative Hessian.], [Estimate coefficient uncertainty from information at the fit.],
  [IRLS], [Iteratively reweighted least squares updates working responses and weights at each step.], [Fit logistic regression with weights $mu_i (1-mu_i)$.],
  [M-estimation, Huber loss], [Minimize a sum of row losses. Huber loss is quadratic near zero and linear in the tails.], [Reduce the influence of large residuals.],
  [Leverage, hat value], [The diagonal of the projection onto the design columns. For full-rank OLS, $h_i=x_i^top (X^top X)^(-1) x_i$.], [Adjust residuals for high-leverage observations.],
  [Degrees of freedom], [For OLS the residual degrees of freedom are $n-"rank"(X)$.], [Divide RSS by residual degrees of freedom to estimate error variance.],
  [Covariance, standard error], [$V$ records variances on the diagonal and covariances elsewhere. A standard error is the square root of an estimated variance.], [Use $sqrt(x_i^top V x_i)$ for the standard error of a fitted mean.],
  [Sandwich estimator], [The covariance $B M B^top$ combines inverse sensitivity (bread) and score crossproducts (meat).], [Use observation scores for heteroskedasticity-robust errors or group sums for clustered errors.],
)

= How XtX computes

#glossary(
  [Dense, sparse], [Dense storage keeps every entry. Sparse storage keeps nonzeros and their positions.], [Use compressed sparse columns (CSC) for column access or rows (CSR) for row access.],
  [Column or row subset], [A selection of columns $X_(: J)$ or observations $X_(I :)$.], [Select the columns of one term for a Gram block.],
  [Structured design], [Factor codes, numeric variables, contrasts and column layout together represent $X$.], [Keep one level code per row for a factor with thousands of levels.],
  [Materialization], [Construct the actual values of a deferred object.], [Use `as.matrix(D)` or `np.asarray(D)` for a dense array.],
  [Finite row], [A row whose entries contain no missing values, infinities or NaNs.], [Use `design_finite()` to check inputs before fitting.],
  [Kernel], [A low-level routine for one calculation.], [A structured kernel uses grouped moments. A row kernel uses the active columns of one design row at a time.],
  [Gram operator], [`gram_operator()` applies a weighted Gram matrix to a vector.], [Reuse the operator for several directions at the same weights.],
  [Tile, panel], [A small block of rows or columns processed together.], [Multiply a dense panel by several coefficient vectors at once.],
  [Fusion], [Combine operations in one traversal.], [#link("fused-operations.html")[`design_prepare()`] can share a predictor between a loss and its derivatives.],
  [Batch, stream, pass], [A batch is a chunk of rows, a stream supplies batches, and a pass reads all batches once.], [Replay a `design_matrix()` reader for the next optimizer step.],
  [Reduction], [Combine partial results into one summary.], [`design_reduce()` can sum batch Gram matrices to get the full Gram.],
  [Remote, out of core], [The rows of a remote design stay in a database or in Parquet files. Out-of-core work keeps only part of the data in memory.], [Fit a model from crossproducts computed in the database.],
  [Lazy column, pushdown], [A lazy column records an expression. Pushdown evaluates it in the data source.], [Ask DuckDB to sum squared residuals before returning the result.],
  [BLAS, thread], [BLAS supplies basic linear algebra routines. A thread is one execution worker.], [Set thread counts to avoid running competing worker pools.],
)
