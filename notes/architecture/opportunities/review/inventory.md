# PR 41 source inventory

The worktree adds 220 physical lines and 63 conditional tokens to the committed PR. It remains 2,636 lines and 262 conditional tokens below main. The increase concentrates in the two block constructors, the C reducer and SQL generation. The shared Python binding removes 22 lines across three files and leaves the total number of conditional tokens unchanged.

| Source | Lines | Conditionals | Loops | Short-circuit operators | Numeric literals excluding 0–2 | Repeated lines |
|---|---:|---:|---:|---:|---:|---:|
| Main 4f94fb5e | 60,284 | 9,558 | 2,667 | 4,702 | 1,199 | 246 |
| PR 65af0524 | 57,428 | 9,233 | 2,371 | 4,540 | 1,076 | 122 |
| Worktree snapshot | 57,648 | 9,296 | 2,394 | 4,610 | 1,084 | 122 |
| Last change | +220 | +63 | +23 | +70 | +8 | 0 |

| Maintained code since 65af0524 | Lines | Conditionals | Loops | Short-circuit operators |
|---|---:|---:|---:|---:|
| C including headers | +238 | +59 | +23 | +37 |
| Python including native adapter | −30 | −5 | 0 | +11 |
| R including native adapters | +12 | +9 | 0 | +22 |

## What to keep or remove

1. **Keep binding before conversion and one ordinary retry.** In Python, the changes to `_rows.py`, `_algebra.py` and `_diagonals.py` remove temporary Design and DesignCombination reconstruction for panels. A narrow diagonal now ignores out-of-range values of discarded numeric columns. The host still distinguishes complete rows for projection and quadratic forms from complete columns for scores and sums of squares. Sorting the same selector inside every row panel can be avoided by resolving its physical columns and inverse map once. Retain repeats as independent coefficient positions. R moves two eligibility tests into `build_jac`. C folds the per-product and diagonal retry into `ordinary_product`. A late exceptional response now repeats only the unfinished suffix. Keep prepared evaluation strict and keep the sparse projection reader for exceptional products and row gathers. Mentions of `XTX_ROW_DECLINED` drop from 22 to 20, including declarations. This counts references, not the number of fallback paths.
2. **Separate optional speed work.** In `c/src/chol.c`, `easy_columns` and the extra provenance flag account for +37 lines, +4 conditional tokens and +5 loops. Removing this change restores the existing split search for unshifted, unpivoted full-rank cases. It is independent of binding, crossed factors and remote contrasts. Runtime FMA selection and the four-column grouped score in `reduce.c` also stand apart from those goals. Without evidence for the relevant workloads the simpler baseline has a single-column traversal. The grouped path keeps that traversal for tails, limited scratch, insufficient columns per worker and software FMA. The new four-lane width measures independent columns. Existing dot-product lanes partition a single sum and affect rounding. Giving the two a common tuning knob would couple unrelated decisions.
3. **Keep one grammar per host for the new factor axes.** The constructors add 128 lines and 19 conditionals together, including validation, help and examples. Old flattened positions can describe partial sets of numeric-by-level columns. Axis positions describe a Cartesian product. Normalize both onto the same components after interpreting these different inputs. A crossing of indicators reuses a decoder only for compatible maps, partitions and strides. General crossings still need the ordered row reader. The callback path retains its single-factor restriction.
4. **Keep shared SQL descriptors, consolidate the remaining capacity check.** The new `xtx_rpart` serves cell assembly and prediction. The Python adapter removes two independent parsers for maps and dense contrasts and `_structure.py` loses its joint Kronecker helper. The new C `pred_interaction` builds per-factor lookups for selected columns. `pred_product` projects coefficients onto level combinations and can still require a table of combined levels by response. Overflow in a bound forces traversal of all factor columns, preserving products with nonfinite entries. These consumers have different output sizes. Merging them via a joint dense contrast would recover the original memory problem. R's prototype-free grid still needs its size guard. The new checks at `r/R/remote_sql.R:294–297` repeat the 32-component limit in `r/R/remote_assemble.R:46` and `SMAXC` in `c/include/xtx_core.h`. Resolve eligibility once while preparing the layout. Verify the number of numeric parts before discarding the grid option. Select component fields by name to avoid the positional `[1:5]` convention. Preserve native validation before accessing bounded arrays.

## Constants and safety checks

The eight extra numeric literal occurrences include four in QR (12, 32 twice, 8), three in the reducer (4 plus compiler versions 12 and 8), four in R layout (32 and 5 each twice), offset by three fewer in native adapters. The GCC 8 check already existed on the first line of a conditional directive. The scan now sees it on a continuation line. This accounts for one extra occurrence without adding a new compiler requirement. The Python diagonal opcode moves to the shared module. The QR coefficients describe an error allowance conditional on the Cholesky and floating-point assumptions documented in `notes/architecture/opportunities/qr.md`. There is no additional fitted workload crossover in the QR gate. The unweighted Gram tile schedule reuses existing workspace and panel limits. The R remote size rule moves the existing table cap to the grid fallback and retains an integer-domain check for combined levels.

## Reproduction and limits

Run from a repository containing the two pinned revisions. Supply a snapshot of the worktree as a separate directory. The optional last argument adds a final comparison against a trimmed tree.

```sh
python3 inventory.py --repo /path/to/XtX --after /path/to/after \
    --trimmed /path/to/trimmed > inventory.tsv 2> details.txt
```

The script reads the immediate source files in `c/src`, `c/include`, `r/R`, `r/src`, `r/inst/include` and `python/src/XtX`. The synchronized C copies, tests, documentation trees, generated help and experiments are excluded. Physical lines include comments, blanks and inline help. Counts follow the production scope of `notes/architecture/audit/inventory.py`.

Conditional tokens count `if`, `elif`, `case`, C ternaries and R `switch`. Loops count `for`, `while` and `repeat`, including Python comprehensions. Logical operators count `&&`, `||`, `and` and `or`. The scan excludes comments and quoted text from token counts, skips C preprocessor conditional directive lines and counts macro bodies as written. It uses Python tokenization and lexical C and R matching. The counts estimate source complexity. They do not measure runtime decisions or cyclomatic complexity. The numeric scan excludes common spellings of 0, 1 and 2, includes positional indices and compiler constraints, and counts occurrences rather than independent tunables.

Repeated lines count later occurrences of five consecutive nonblank, comment-stripped lines totaling at least 90 characters in one language. Overlapping later windows contribute each line once. Outer whitespace is stripped in C and R. Python token spacing is normalized. The scan is exact and misses renamed variables, changed wrapping and cross-language duplication. The review above addresses duplicated decisions separately. No new windows appeared at this setting. No benchmark or test was run for this inventory.
