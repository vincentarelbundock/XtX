#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [Performance (why?)])
#metadata((title: "Performance (why?)")) <website-metadata>

#title()

XtX is fast because it avoids work: zeros it never multiplies, columns it never builds, results it never computes twice. This page lists the optimizations by category.

Take 100,000 students at 100 schools. A matrix $X$ with one column per school has 10 million entries, or 80 MB, and 99% of them are zeros. XtX stores one integer per student, or 0.4 MB. To total test scores by school ($X^top y$), it makes 100,000 additions instead of 10 million multiplications.

Most items apply to R and Python, which share one C library. Items marked _(R)_, _(Python)_ or _(DuckDB)_ apply only there. The thresholds are current defaults and may change.

= Store a description, not the matrix

- *Factors as codes.* A factor is one integer per row, whatever its number of levels.
- *Numeric columns once.* A variable used in several terms is stored once. `x * g` keeps `x` and the codes of `g`, and nothing for `x:g`.
- *Contrasts as small tables.* A contrast matrix has one row per level, not one per observation. Indicator and treatment coding need only a list that maps each level to its column.
- *Interactions on the fly.* The levels of `a:b` are computed from the codes of `a` and `b`, a block of rows at a time.
- *Row weights kept apart.* `w * D` stores `w` next to the design. In a product, the scales of both sides become the weights of the sum.
- *Lazy transpose.* `t(D)` in R and `D.T` in Python copy nothing.
- *Differences and column subsets by reference.* `D1 - D0` and `D[, j]` point to the designs they come from.
- *Row subsets of variables.* `D[i, ]` subsets the codes and the numeric variables, not the expanded columns.
- *No copy of numeric data when possible.* _(Python)_ Aligned `float64` columns are used in place.

= Skip zeros and repeated arithmetic

- *$X^top y$ by level.* For a factor, each value of $y$ is added to the total of its level. No multiplication is needed.
- *$X^top X$ from counts and sums.* A factor crossed with a factor is a table of counts. A factor crossed with a numeric variable is a sum by level.
- *Sums first, contrasts last.* The pass over the rows computes sums by level. Contrasts are then applied to this small table, so their cost does not grow with $n$.
- *Each sum once.* In `y ~ x * f`, several blocks of $X^top X$ need the same sums of `x` by level of `f`. They are computed once and copied to each block.
- *One triangle.* $X^top W X$ is symmetric, so XtX computes half of it and mirrors the rest.
- *Only non-zero contrasts.* Applying a contrast visits its non-zero entries. When a contrast just selects levels, values are copied without multiplication.
- *Two-level factors with the numeric columns.* A column for a binary factor joins the dense block, where a matrix product costs less than one more table per pair of columns.
- *Only active columns in a row.* When XtX must work row by row, it lists the columns that can be non-zero in that row and skips the others.
- *Terms that cancel.* In `D1 - D0`, terms with the same values in both designs are left out. A contrast between two treatments reads only the terms that involve the treatment.
- *Variances from counts.* The variance of an indicator column follows from its number of zeros and ones.
- *Runs of equal codes.* When rows are sorted by group, XtX adds up each run before it writes the total.
- *Starting values of zero.* In a prepared function, $X b$ is not computed when every coefficient is zero.
- *Direct sparse output.* A sparse matrix is built from the codes, without a dense matrix in between. Entries are counted first, so memory is allocated once at the right size.

= Compute only what you need

- *Diagonals without the matrix.* #link("recipes/prediction.html")[`quadratic_diagonal()`] returns the $n$ variances in the diagonal of $X V X^top$. The full matrix would have $n^2$ entries: 10 billion for 100,000 rows.
- *Two methods for those variances.* Most designs use tables by level and matrix products on blocks of rows. Wide designs with few non-zero entries per row read just those entries.
- *Diagonal of $X^top W X$.* `gram_diagonal()` returns $p$ values without the $p times p$ matrix.
- *Blocks of $X^top X$.* When you ask for a small block of columns (at most one sixteenth of the matrix), only this block is computed.
- *Selected outputs.* A prepared function that returns a loss, a gradient and a Hessian can be asked for the loss alone. Calculations used only by the other results are skipped.
- *All groups in one call.* `crossprod(x, by = g)` returns one matrix per group. Large groups (2,048 rows or more on average) are gathered once, then each uses the fast method for factors. Smaller groups are summed in a single pass.
- *Recognizing the symmetric product.* `crossprod(X, X * w)` in R and `X.T @ (w[:, None] * X)` in Python are recognized as $X^top W X$ and use its faster method.
- *$X^top W X v$ without $X^top W X$.* `gram_operator()` applies the matrix to a vector without forming it, which helps when $p$ is very large. It works from sums by cell, from sparse tables of pairs of factors, or from the rows, whichever should cost least.

= Reuse work

- *Plan once, run many times.* #link("fused-operations.html")[`design_prepare()`] analyzes a function once. Each call then only brings new coefficients. `design_compile()` also keeps the plan across datasets.
- *Common expressions once.* If the loss and the gradient both use $X b$, a prepared function computes it once.
- *One pass for several results.* The loss, gradient and Hessian can share a single pass over the rows.
- *Checks done once.* A prepared function keeps a private copy of its fixed inputs, so they are not checked again at each call.
- *Several responses or groupings together.* One pass can sum several columns of $y$, or sum within several groupings.
- *Repeated rows once.* _(R)_ When many rows are identical, results are computed once per distinct row and copied. XtX first estimates whether the search for duplicates will pay for itself.
- *Duplicates shared.* _(R)_ `D1 - D0` reuses the groups of identical rows found for `D1` and `D0`.
- *Cached facts about the data.* XtX scans the variables once to choose a safe and fast method, then remembers the answer.
- *Cached centering.* _(R)_ The shifts that center a design for `qr()` are also kept, so refitting with new weights does not search for them again.
- *Plans of fitted models.* _(R)_ The 16 most recent plans are kept, so repeated calls on the same models skip the setup.
- *New data, old coding.* Predictions reuse the levels, contrasts and spline knots of the original data.
- *Reusable operator.* `gram_operator()` keeps its plan when only the weights change.

= Use the processor cache

- *Small blocks of rows.* Rows are processed 2,048 at a time, so intermediate values stay in the cache. Temporary dense blocks are limited to 512 KiB.
- *Dense columns to BLAS.* Numeric columns are packed side by side and multiplied by BLAS, the library of fast matrix products.
- *No packing when it is useless.* A single numeric column, or a plain matrix, is read where it is.
- *Four columns at a time.* $X b$ on dense data reads four columns in each sweep, which cuts reads and writes of the result.
- *Independent sums.* Dot products accumulate in four separate sums, so the processor does not wait for one addition before it starts the next.
- *Weights applied once.* In $X^top W X$, each block is multiplied by the weights on one side only. The product then proceeds in strips of 32 columns over the upper triangle.
- *Responses side by side.* With several responses, the sums of one level are next to each other in memory.
- *Vector instructions.* On x86-64 Linux, XtX picks AVX2 and FMA versions of some loops at run time when the processor has them.
- *Accuracy at low cost.* Long sums carry their rounding error along. Slower, wider arithmetic runs again only for results that need it.

= Use several threads

- *Rows or columns in parallel.* Threads work on separate blocks of rows, or on separate columns of the result.
- *No copies for grouped sums.* When summing several columns by group, each thread writes its own columns of the result. There is nothing to merge.
- *Threads only when they pay.* A thread is added only if it has enough work (8,192 units by default) and if merging its results costs less than the work it takes over.
- *Limited extra memory.* The private totals of all threads stay below 256 MiB.
- *No competition with BLAS.* BLAS runs on one thread while XtX uses several.
- *Respect for limits.* The default is half of the available threads, or fewer in a container with a CPU quota. `OMP_NUM_THREADS` and `OMP_THREAD_LIMIT` are respected.
- *Python keeps running.* _(Python)_ The global lock (GIL) is released during long calculations, so other Python threads can work.

= Group rows quickly

- *Direct tables for integer keys.* Integers in a narrow range index a table. Only wide ranges, decimals and text need hashing.
- *Runs skip the lookup.* When a key repeats the previous row, its code is reused.
- *Fast sorting of levels.* Levels are sorted by their bytes (radix sort) instead of by comparisons.
- *Text by address.* _(R)_ R stores each distinct string once, so strings are compared by address rather than by character.
- *Several keys in pairs.* With keys such as firm and year, only combinations that occur get a code.
- *Sparse crosstabs.* A table of two large groupings stores only the non-zero cells. Data sorted by the first grouping, such as most panels, need no reordering.
- *Sparse matrices of weights.* _(R)_ `t(W) %*% D` with a sparse `W` is split into a few grouped sums.

= Go from formula to design

- *No dense matrix.* `design_matrix()` reads the variables, encodes the factors and stops there.
- *No needless copies of the data.* _(R)_ When no row has missing values, the data frame is not copied. Factors that already have the right levels are not encoded again.
- *Levels without expansion.* _(Python)_ formulaic learns the names and coding of a factor from zero rows, and XtX supplies the codes.
- *Only the columns in the formula.* _(Python)_ A Polars lazy frame loads only the columns the formula uses.
- *Fast dense matrices.* When you do need the full matrix, indicator columns are filled with zeros, then one entry is written per row. Blocks of rows are filled in parallel. See the #link("performance.html")[benchmark details] for the comparison with `model.matrix()`.

= Solve least squares

- *$p times p$ instead of $n times p$.* `qr()` factors $X^top X$ and does not store the large matrix $Q$.
- *Short path for easy problems.* If $X^top X$ is clearly of full rank, a blocked Cholesky factorization is enough, with no pivoting.
- *More care only when needed.* Another pass over the data runs only if the columns are nearly collinear (an estimated squared condition number above $10^8$), and only for the difficult columns.
- *Cheap refinement.* Coefficients are corrected in at most three steps. Well-conditioned problems skip this.
- *Checks in batches.* Columns that might be redundant are checked up to 32 at a time.
- *One scan for the fit.* With a database, `qr(D, y = )` gets $X^top X$ and $X^top y$ in the same scan. A sample of 2,000 rows decides whether to center the variables first.

= Leave data in the database

See #link("out-of-core.html")[Databases and Parquet files] for how to use these features.

- *Sums travel, rows stay.* Counts and sums are computed in SQL. What comes back depends on the number of combinations of factor levels, not on the number of rows.
- *One `GROUP BY` when possible.* If the factors have at most 10,000 combinations, one grouping gives every sum. Otherwise, one statement groups by each pair of factors that is needed.
- *Smaller tables from larger ones.* If sums by `a` and `b` are available, sums by `a` are added up from them, not requested again.
- *Each sum written once.* A sum that appears in several entries of $X^top X$ is one column of the query.
- *No unused sums.* _(DuckDB)_ In wide designs, a grouped query would compute every sum for every grouping. XtX splits it so that each grouping computes only its own sums.
- *No join for factor codes.* Queries group by the stored column. Numeric keys stay numbers.
- *Predictions as SQL.* `D %*% b` in R and `D @ b` in Python are columns that the database evaluates when needed. Coefficients that matter for only one or two levels become simple tests.
- *Lookups by position.* _(DuckDB)_ For `ENUM` and logical factors, the coefficient is read from a list by position, without a join.
- *Filters that skip data.* _(R, DuckDB)_ In `design_cells()`, the filter for missing values applies to the stored column itself, so DuckDB can skip blocks of rows from their stored statistics.
- *Overflow protection on demand.* Slower formulas for extreme values run only if the scan finds such values.
- *Prediction variances as a sum of squares.* `quadratic_diagonal()` decomposes $V$ once in memory. The database then adds the squares of at most $p$ columns, instead of $p^2$ products.
- *Group totals that stay remote.* With #link("recipes/demeaning.html")[`design_groups(lazy = )`], sums by group stay in the database. A clustered variance returns a $p times p$ matrix, even with millions of clusters.
- *Group mean and standard deviation together.* _(R)_ Standardizing within groups takes one grouped query, not two.
- *Totals by distinct row.* _(DuckDB)_ `design_cells()` returns one row per combination of predictor values, with counts and sums. A model can then be fitted on this smaller table.
- *Batches for everything else.* `design_reduce()` applies your own function to batches of rows (250,000 by default) read by a single query, and adds up the results. With `compress`, identical rows are first grouped together.
- *Row counts remembered.* A count learned from one query is not requested again.
- *R functions evaluated once.* _(R, DuckDB)_ A function with no SQL translation is evaluated in R and saved in a temporary table for later queries.
- *One DuckDB for all files.* _(R)_ Designs on Parquet files share one DuckDB instance, with one pool of threads and memory.

= When the gain is smaller

- *Small data.* Setup can take longer than the calculation.
- *A dense matrix already in memory.* Base R and NumPy call BLAS directly and may be faster. On the #link("explorer/index.html")[Performance] page, switch from _Build + Run_ to _Run_ to see how much the construction of the matrix matters.
- *Only numeric variables.* There are no zeros to skip. The gains come from building no matrix, from blocks and from threads.
- *Extreme values.* Infinite, missing, very large or very small numbers can require slower methods that protect accuracy.
- *Factors with thousands of levels.* Solving a system with $p$ columns takes time proportional to $p^3$, however fast $X^top X$ is. Consider demeaning or `gram_operator()`.
