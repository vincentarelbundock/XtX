# One planner for design_fuse()

Written on 2026-12-30, on commit 883fac1e. Nothing in the package was changed. `$P` is this directory: it has the scripts of `block`
and the prototype in `proto`. Those of `cross` and `overhead` were not kept.
Decided since: the sparse product in R goes, `compress = TRUE` stays, and the rule for a gradient alone stays as it is.
Scripts: `$P/block` (expressions in a block), `$P/cross` (81 blocks in both languages), `$P/overhead` (times), `$P/proto` (prototype).
`. $P/env.sh` sets the libraries. The load of the machine was 10 to 50: times are minima of 5 to 30 alternated runs, and instruction
counts (marked "instructions") do not depend on the load.

## 0. The answer

1. **Change what R records before the planner moves.** Ordinary R code gives other answers in a block today, without an error. That
   weighs more than two copies of a planner, and the list of functions that a block records is also the list of operations that a
   planner in C must know. Python has almost none of this problem.
2. The two planners agree. Of 81 blocks run in both languages, none that runs in both gives another number. The plans differ
   in 11 small places (section 2).
3. Delete about 300 lines before moving anything (section 5). Some of these rewrites make the products slower.
4. The first step to move is the row program ("tiles"): one C function that takes numbers and returns the stages and the plans. The
   prototype has 222 lines of C and gives the same results as today in both languages.
5. A planner in C does not make small blocks as fast as separate calls. Recording and running stay in the hosts (section 6).
6. Moving is not a large deletion. The tile step removes about 215 lines of R and Python and adds about 290 of C and bindings. The
   gain is one set of rules and one test for both, and the next steps reuse its description of a graph.

## 1. Differences in results

### 1a. R: ordinary expressions with another answer in a block (`$P/block/t6.R`, `extra.R`)

I repeated the 78 expressions of session r-review on this base, and tried 112 more.

| | same | another answer, no error | error in the block only |
|---|---|---|---|
| the 78 of r-review, today | 56 | 9 | 13 |
| 112 more, today | 51 | 23 | 38 |
| the 78, with the prototype of r-review | 78 | 0 | 0 |
| 112 more, with the prototype of r-review | 99 | 3 | 10 |

The silent ones that can change a published number:

- `s <- colSums(D); s[["x"]] <- 0` changes nothing, and `s[["x"]]` is NULL.
- `isTRUE(sum(z) > 0)`, `isFALSE()`, `is.numeric()`, `identical()` and `all.equal()` answer about the environment of the node, so an
  `if` takes the other branch. `is.na(colSums(D))` is FALSE whatever the values are.
- `names(b)` gives the names of internal fields. `c()`, `unlist()`, `append()` and `sapply()` give a list. `drop()` keeps the matrix.
- `pick <- function(m, ...) { i <- 1; m[...] }` reads the `i` of `pick()` instead of the caller's: 60 instead of 20 in purist.md.

They have one cause: a node is an environment, and base R functions without a method answer about the environment. Methods for eight
functions leave `identical()`, `isTRUE()`, `drop()` and `unlist()` wrong, because these do not dispatch. The rewriting of the block
(`zz_block.R`, 41 lines) is the right idea: only functions known to record get deferred values. What I found in it:

- **`a <- NULL` in a block is an error** ("incorrect number of arguments to <-"), hence also `dimnames(A) <- NULL` and any helper that
  starts with `out <- NULL`. `e[[3L]] <- NULL` deletes the argument; `e[3L] <- list(...)` keeps it.
- The left side of an assignment is not rewritten: `s[["x"]] <- 0` is still ignored and `attr(A, "k") <- 1` still lost. For
  `f(x) <- v`, compute `x` first, except for `names(x) <- v`.
- `pick()` still reads the wrong index (use `...elt(k)`, as purist.md says). `max(0, z)` and `tcrossprod(A)` stop.
- It costs 0.5 to 2 ms per block (normal equations 410 to 930 us, a logit step 1,170 to 2,240, 1,000 rows). XtX.fit opens a
  block per iteration, so keep the rewritten block by its source reference or its address.

### 1b. Python (`t6.py`, `t7.py`)

| | same | another answer, no error | error in the block only |
|---|---|---|---|
| the 78, translated | 72 | 2 | 4 |
| 108 other uses of arrays | 73 | 5 | 30 |
| 87 on a remote design | 82 | 0 (3 work only in a block) | 2 |

- No number is wrong. The silent ones are types: `isinstance(A, np.ndarray)` is False, and `str(s)` gives the text of `repr()`.
- `copy.copy(node)` returns a private marker (`<object object at ...>`) as the result. This is a bug, though rare.
- The errors are missing attributes: `.max()`, `.copy()`, `.std()`, `.ravel()`, `.any()`, `int(s)`, `f"{s:.2f}"`. Seven methods of one
  or two lines (`__getattr__` computes the value and asks it; `$P/block/getattr.py`) bring 78 to 77 and 108 to 104. The 698 block
  tests that run without PostgreSQL pass with them.
- **Two outputs can be one array.** `out.output(a=e * 2.0, b=e * 2.0)` gives two names for one array, so `out["a"] += 1` changes
  `out["b"]`. The same for two lookups `g @ s`. Separate calls give two arrays, and equal Gram matrices are copied on purpose.

### 1c. The same block in R and Python (`$P/cross/cases.txt`, `diff.txt`)

| Block | R | Python |
|---|---|---|
| `D / (g @ statistic(D, "max", by=g))`, memory and database | the quotient | error; with "sd" the quotient |
| `crossprod(D, m * D)` with `m` an n x 1 matrix | works in a block, error alone | works in both |
| `(w * g)' y` | works | no `.T` on a weighted grouping |
| `compress`: a column by name, `D.T @ "y"` | works | error |
| a server stops a shared statement (timeout), 3 sums | sends 4 statements | sends 1 |
| `poly(x, 2)` on 20,000 rows of a table, then two sums | "promise already under evaluation" (change 1 of architect.md) | `poly()` is refused earlier |

## 2. The decisions

"Yes" means that I found no block with another plan. Files without a path are in r/R or python/src/XtX.

| Decision | R | Python | Same? | A test that shows the difference |
|---|---|---|---|---|
| Which nodes run, in which round | `graph.R` xtx_graph_run() | `_graph.py` Scope._plan() | yes, `xtx_graph_schedule()` in C | |
| Merge of SQL statements | `fuse.R` | `_fuse.py` | yes, `c/src/fuse.c` | |
| Row program: Gram and X'g | `graph_tiles.R` | `_tile_plan.py` | no: Python refuses integers | logit with an integer `y`: planned in R only |
| Row program: two weights of one design | the same | the same | no: Python keeps the last Gram | `D.crossprod(weights=w)` and `(weights=w2)`, `D.T @ (w*y)`, `D.T @ (w2*y)`: 2 passes in R, 1 in Python |
| Row program: X'g alone | refused, and tested so | planned, and tested so | no; it gains 1.5 to 1.7x at 1e6 rows | `D.T @ np.sign(D @ b)` |
| X'WX with X'Wy in one pass | xtx_graph_pairs() | `_paired.py` normal_pairs() | R also takes a response already multiplied by `w`, and adds Y'WY | `D.crossprod(weights=w)`, `D.T @ (w[:, None] * Y)` with plain arrays |
| A Gram diagonal or a repeated Gram from another Gram | xtx_graph_projections() | normal_pairs(), finish_grams() | yes | |
| X b with diag(X V X') | xtx_graph_predictions() | prediction_pairs() | R also pairs dense designs | `D @ b`, `quadratic_diagonal(D, V)` with `from_array()` |
| Gram of demeaned rows | xtx_graph_add() | Scope.product() | yes, for `crossprod(z)` and `z.T @ z` | |
| Gram and totals of a table of sums in SQL | `cell_gram.R` | `_cell_gram.py` | yes | |
| Mean and sd by group in one join | `group_transform.R` | `_group_transform.py` | Python also accepts `D / (g @ sd)` alone | the block of 1c |
| "varying" of a lookup | `constancy.R` | _constant_group() | R also goes through `exp()` and `log()` | `design_statistic(exp(g @ m), "varying", by=g)`: marked in R only, one statement in both |
| N'(N / d) in SQL | `group_sparse.R` | removed | no, on purpose | 2 statements in R, 4 in Python |
| Several solves with one matrix | xtx_graph_solves() | removed | no gain found | |
| Repeated expressions | xtx_graph_add() | Scope.add() | R also `/` and `crossprod`, Python also `inv` and `transpose` | |
| Counts last, scores kept for their Gram | xtx_graph_run() | Scope.compute() | yes | |
| `compress = TRUE` | `graph_compress.R` | `_compressed_graph.py` | yes, but names (1c) | |

## 3. The least that a planner in C needs

**In.** One record of integers for each operation, as `xtx_graph_schedule()` reads today, with a kind in front:
`kind, flags, number of inputs, inputs`.

- The kind is one of about 20: the 15 arithmetic codes that the row programs already have, and SAME, PRODUCT (X B), CROSS (X'Y),
  GRAM (X'WX), SUM. HOST stands for everything else, and the planner only schedules it. Later steps add GRAM_DIAGONAL,
  QUADRATIC_DIAGONAL, LOOKUP, STATISTIC and COUNT.
- The flags say whether it is a reduction, whether it is requested and whether its value is there.
- An input from 0 up is an earlier operation. A negative input is a value from outside, numbered by the host by identity. So the C
  code never compares data, and "the same design" is the same number.
- For each value: its type (other, design, double, integer, logical), its number of dimensions, its rows and its columns. A design that
  the kernels cannot take (scaled, combined, remote) is "other".
- For remote steps, two more numbers: the design and the connection. The planner needs no names, no SQL and no pointers to data.

**Out.** The stage of each operation, and a list of steps. A step has a kernel, the numbers of its inputs and of the operations that it
fills, and for a row program its instructions. `by[i]` says which step computes operation i, so `design_explain()` can read the plan
instead of guessing it from the names of nodes.

The host then does `for step in plan: run it`, and runs an operation as today when a kernel declines (a value that is not finite).

## 4. What should not move

- **Recording.** Which R or NumPy call is which kind depends on the language: `crossprod(D, weights = w)`, `t(D) %*% y`,
  `D.T @ y`. This is a table and a few lines in each host.
- **Running.** The values are host objects, and `solve()` or `np.linalg.inv()` is the host's.
- **The wait of an expression for its query** (`xtx_fuse_next()`, `_Cell.evaluate()`): it suspends host functions inside each other.
- **Names.** Column names of results come from the operands. R needs 6 lines for it.
- **The split of a shared result** (`xtx_fuse_fold()`, `_fold()`, 68 lines): it groups columns of a host data frame by keys of any type.
- **Index forms of the table of sums** (`S[, 1]`, `S[:, :1]`, `S[:, 0][:, None]`). Most of `_cell_gram.py` reads NumPy indices. The
  rule behind it has five lines, so nothing is gained by moving it.

## 5. Delete instead of move

| What | Lines | Numbers | Say |
|---|---|---|---|
| Grouped standardization, both languages | R 45, Python 56 | 534.9 ms with, 535.5 without (mine); 1.2x in r-review; Python refuses "max" | delete; divide by any lookup column by column |
| Unweighted X'X with X'y in one pass, both | about 10, and one rule | Python, 18 designs with 2e5 or 3e5 rows, pair against two products: 0.70 to 1.94, slower in 10; all-numeric designs 1.2 to 1.9x slower | pair only when there are weights (0.64 to 0.89 on the same designs) |
| R: response already multiplied by `w` (`joint = FALSE`) | 25 | 0.94 to 1.02 (r-review) | delete |
| X b with diag(X V X'), both | Python 45, R 69 | Python 3 to 8% on structured designs; R 0.91 to 1.10, but 3.4 to 6x on dense ones | first give `quadratic_diagonal()` its dense kernel in R (4 lines), then delete |
| R: xtx_graph_solves() | 38 | 0.018 against 0.018 at p = 23; 7 ms of 37 at p = 600 | delete |
| R: triangular solve of `compress = TRUE` | 14 | no gain found in Python | delete, not timed in R |
| Gram of demeaned rows in memory, both | 35 | 5.1 ms without, 5.3 with | keep: it avoids an n x p matrix |
| `compress = TRUE`, both | 624 | 3e6 rows, HC1: 467 to 143 ms, 448 to 118, 230 to 62; but with some 300,000 cells 1,347 to 2,764 | keep; XtX.fit does not use it, so Vincent can also drop it |

- **The sparse product in R (120 lines) needs a second look.** It was kept because it wins 1.6x on sparse data. Mine: 281 ms with and 133
  without (2,000 x 100), 403 and 106 (300 x 300), 320 and 525 (400,000 x 20,000). r-review: 14.9 s and 0.95 (1,000 x 1,000),
  10.0 and 2.9 (5,000 x 5,000), slower in 7 of 10 sizes and up to 1.75x faster in 3. Its cost grows with the square of the levels per
  group and nothing limits it. I would delete it, or decide by the number of pairs.
- The constancy shortcut stays (Vincent). In C it is one flag that follows the arithmetic.
- The pair costs a copy of p x p numbers: at 5,000 rows and p = 400 it takes 5.9 times the two products. Compare p^2 with n.

## 6. Small blocks

`~ x + z + f`, thousands of instructions (`$P/overhead/instr.py`, with the counter of the speed agent):

| | 100 rows | 1,000 | 1e5 |
|---|---|---|---|
| X'WX and X'Wy: block / separate | 414 / 136 | 504 / 192 | 10,368 / 6,267 |
| Newton step: block / separate | 913 / 231 | 1,088 / 395 | 20,523 / 17,899 |

For the 9 operations of the Newton step, planning takes 243 today (stages twice 71, matching and compiling 171) and 116 in the prototype
(the host writes the graph 82, describes the values 18, the C plan with its binding 15). So a planner in C saves 12% of a
block of 1,000 rows. The rest is recording, running and the kernels. In time, for `~ x + z + f`, a block of X'X and
X'y pays from about 30,000 rows in both languages, and a Newton step from 1e5 (Python) or 3e5 (R). For `~ x + z` in Python, X'X
and X'y in a block lost at every size up to 1e5 rows (667 against 282 us there): that is the unweighted pair.

What helps more than the language of the planner:

1. No row program without `X b` or a sum (speed-notes.md: it takes 2.2 times the instructions of the augmented Gram). One line in C. A test
   (`test_graph_reuses_only_fresh_tiled_gram`) asks for the present choice, so Vincent must agree.
2. Pairs only with weights (section 5).
3. In Python, imports at the top of the modules: 25 imports per block of two products, 5.5 of 30 us.
4. **Run the operations at once when the design is small and in memory.** The block is then an empty block (4 us) and the
   separate calls, about 12 us instead of 30 at 1,000 rows (computed from its parts, not run). It is the only way to reach the goal. The
   limit can be a count: rows times entries per row against the fixed instructions of a plan. Tests would need a switch, as
   they have for the size of a chunk, because they check plans on small data.

## 7. Steps

Each can be merged alone. Lines are estimates, except where a patch or a prototype exists.

| | Step | R | Python | C and bindings |
|---|---|---|---|---|
| 0 | Recording: R rewrites the block (r-review), Python gets the seven methods and copies repeated outputs | +45 | +20 | 0 |
| 1 | Deletions of section 5, without the sparse product and `compress` | -190 | -105 | 0 |
| 2 | **Kinds, values and row programs in C (the prototype)** | -95 | -120 | +290 |
| 3 | X'WX with X'Wy, diagonals and copies as steps; X'(w X) read in C once | -90 | -80 | +110 |
| 4 | Order in C: counts last, scores, last use of a value. The host only runs a list | -70 | -60 | +70 |
| 5 | Repeated expressions and constancy as flags of the plan | -45 | -35 | +40 |
| 6 | `compress`: the polynomials of a graph in C, the hosts keep the scan and the evaluation | -130 | -130 | +200 |

Step 0 first, because wrong answers come first, and because the known functions of the rewriting should be the names of the kinds of
step 2. They touch different files: `zz_block.R` needs one line in `graph.R`, step 2 replaces `graph_tiles.R` and `_tile_plan.py`.
Steps 1 and 2 can then go in either order. I would stop after step 5 and look again: step 6 is the largest and saves the least per line.

## 8. The prototype of step 2 (`$P/proto`)

- `plan.c` and `plan.h` (258 lines): `xtx_plan()` checks the graph, calls `xtx_graph_schedule()`, and finds and compiles the row programs. It
  reads X'WX in its three forms, takes integers and lone gradients, refuses integer arithmetic, and `(n,)` with `(n, 1)`.
- `newplan.py` (109 lines) and `newplan.R` (72) describe the nodes and run the plans in place of the two old files.
- 81 blocks of `$P/cross`: the same numbers as today, all bits in Python and 15 digits in R. Python plans 3 more (integer `y`, integer weights, two weights).
- Existing tests that use blocks: Python 698 passed (266 skipped, PostgreSQL and the like), R 43 files, 3,099 checks, 1 failure. It is
  `test_graph_tile_compiler.R:123`, which expects no plan for a gradient alone.
- Random blocks: 4,000 in Python and 1,200 in R, no difference from today or, in Python, from separate calls. 400,000 random
  graphs under the address and undefined behaviour sanitizers: clean, after two missing checks that they found.
- The old planners accept `D.T @ (e < 2)`, a comparison as the response. The prototype does not, and the product runs as usual.
- Missing for the package: the integer inputs of Python go through a copy, and `xtx_plan()` belongs in `c/src/plan.c` with `make sync`.

## 9. What I am unsure of

- Whether rewriting the block in R breaks helpers of other packages. A helper of a third package gets computed values, so it
  is right but not merged. I did not count the lost merges in XtX.fit.
- The lines of steps 3 to 6.
- The times: other sessions kept 10 to 50 processes busy. The rule "pairs only with weights" should be timed again on a quiet machine, and in R.
- I read the difference after a timeout by making the function that sends a statement fail, not on a real server.
