# Simplifying in-memory fusion · wwvb

## One validation decision per expression register

A row expression can supply a prediction, a weighted diagonal, a cross-product and a sum. The old panel loop checked external inputs before preparing the design, checked many of them again in the interpreter, range-checked computed multipliers at each reduction, and rescanned returned predictions. For a derived response shared by two reductions this could mean checking the same product bounds twice.

[The shared compiler and panel preparation](../../c/src/tiles.c) now assign the strongest required check to the producer. The three possibilities are no further check, finiteness, and the core product range. A direct multiplier is range-checked before panel preparation. A computed one is range-checked as its register is produced. Direct integer conversion still handles the missing-value sentinel. The final check remains on reductions because summing finite values can overflow. Copying an already checked prediction cannot introduce a nonfinite entry. This removes the auxiliary multiplier array and the check at each reduction. No size cutoff is involved.

Both [R](../../r/src/tiles.c) and [Python](../../python/src/XtX/_core.c) construct fresh programs. The inputs and requested consumers must remain unchanged from preparation through execution. No validated state is cached between calls. The ordinary row callback also assigns the product check when compiling its two multiplier roots.

[Python](../../python/tests/test_panel_plan.py) and [R](../../r/inst/tinytest/test_graph_panel.R) cover a shared multiplier whose third consumer multiplies by zero. The valid case stays fused. The large finite case must still decline, even though the third output would mask the problem. Isolated focused tests passed 42 Python cases and 62 R assertions.

## Other decisions

| Area | Decision and rationale |
|---|---|
| [Row programs and panels](../../c/src/tiles.c) | Keep separate accumulation kernels. Dense reductions share column accumulators and a flush schedule. Full Grams need triangular updates, and sparse designs benefit from structural omission. Share the expression evaluator and validation across both. |
| [Selection](../../c/src/rows.c) | Keep rectangular and paired outputs distinct. A paired request contains k entries and expanding it to a square can allocate k². The older eager 16-fold selection rule still caps full storage relative to a block. [Previous rectangular timings](../optimization-audit/products/README.md) forced the selected path, so they do not establish a safe replacement crossover. |
| [Response Grams](../../c/src/plan.c) | The paired computation can already skip the response square when it is absent. The remaining width and aspect checks govern an explicitly requested response Gram. Removing those checks unconditionally can form cross-products between independent responses. A narrower future experiment would send independent response blocks directly to the moment kernel. |
| [Host boundaries](../../r/R/graph_plan.R) and [Python lowering](../../python/src/XtX/_plan.py) | Keep name restoration, dimension dropping, broadcasting, NumPy error modes, conversion and host solve dispatch local. The shared C graph owns demand and batching. A second implementation of eligibility in the hosts would risk disagreement on retries. Both hosts unpack the same positional step arrays. Consolidate their layout with a shared decoder if that format grows again. |
| [Sparse quadratic gate](../../c/src/contract.c) | The 128-column gate remains empirical. [Existing probes](../optimization-audit/thresholds/quadratic/README.md) show that reusable row groups reverse the preferred route at the same width. Removing the check in isolation lacks supporting evidence. |
| [Row grouping](../../r/R/algebra.R) | Retain the sampled R cost model for now. In the [72-case study](threshold-followup.md) a simpler rule changed one mixed cross-product from 2.37 to 15.67 ms. Reusing a proven partition avoids a fresh decision when the map is already available. |
| [Worker and precision controls](../optimization-audit/thresholds/README.md) | Retain the existing worker floor pending throughput evidence. Keep summation boundaries separate because they affect cancellation. Memory budgets and the 128-register capacity protect real allocations and fixed arrays. Removing those guards without changing the representation would be unsafe. |
| Public operations | Keep gram_diagonal for eager callers, quadratic_diagonal for explicit quadratic forms, and factor interfaces for triangular orientation, pivot and rank semantics. Ordinary syntax inside a block does not guarantee the same execution outside it. No deprecation follows from this change. |

## Timings

The [sweep](simplification.csv) compares two isolated release builds of Python on the same machine. The baseline is PR 37 at 0edc52ed. Only the C register checks and header declaration changed in the candidate. The dense cases include multiple consumers of one response, successful and declined derived expressions, and returned predictions. The formula cases include numeric and integer columns. Each configuration alternated the builds for 10 pairs. Timings include capture, planning, execution and output collection. Each sample averages three warm calls. The [repeat](simplification-repeat.csv) ran 24 pairs on the two larger shapes for the direct panel, the row program, and the shared multiplier.

| Larger shapes | Cases | Median candidate / baseline | Range across cases |
|---|---:|---:|---:|
| Sweep, one worker | 17 | 0.993 | 0.918–1.038 |
| Sweep, four workers | 17 | 0.992 | 0.922–1.105 |
| Repeat, one worker | 6 | 0.999 | 0.950–1.055 |
| Repeat, four workers | 6 | 0.999 | 0.901–1.016 |

There is no convincing aggregate speedup. The largest slowdown in the sweep, a four-worker row program, reversed in the repeat. One single-worker row program at 30,003 × 64 remained slower in both runs, by 2.4% and 5.5%. Other work used the machine concurrently. After that load subsided, a [50-pair rerun](simplification-quiet.csv) of that same single-worker case yielded a ratio of 0.956. This reversal precludes drawing a firm timing conclusion. The main reason to keep the change is the simpler validation contract. The maximum increase between the small-case medians was 49 microseconds.

### Replay

Run from the repository root with the Python environment installed. This Linux harness pins workers to CPUs 4–7 and sets one BLAS worker.

The final quiet probe used the same repeat configuration with only 30,003 × 64, one worker, 50 pairs, and case order row_program, many_reads, panel.

~~~sh
set -eu
d=$(mktemp -d)
export PATH="$PWD/python/.venv/bin:$PATH"
cc -fPIC -shared -pthread -O2 notes/query-planner/guard/rss.c -o "$d/rss.so"
for b in base combined; do
    mkdir "$d/$b"
    git archive 0edc52ed python/src python/meson.build python/meson.options | tar x -C "$d/$b"
    if [ "$b" = combined ]; then
        core="$d/$b/python/src/XtX/core"
        cp c/src/tiles.c "$core/"
        sed -i 's/int xtx_panel_inputs(const xtx_expr_program/int xtx_panel_inputs(xtx_expr_program/' "$core/xtx_core.h"
    fi
    meson setup "$d/$b/obj" "$d/$b/python" --buildtype=release
    meson compile -C "$d/$b/obj" -j4
    cp "$d/$b"/obj/_core*.so "$d/$b/python/src/XtX/"
done
EXPR_CHECKS=sweep python notes/query-planner/audit-python-paired.py "$d"
EXPR_CHECKS=repeat python notes/query-planner/audit-python-paired.py "$d"
~~~
