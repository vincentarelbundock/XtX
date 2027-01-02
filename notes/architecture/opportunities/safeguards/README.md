# Faster checked sums and scores

See the [integrated comparison](integrated/README.md) for the follow-up in both packages.

**Prototype exact counts first. For dense columns, test a bounded first
pass with the existing compensated and exact fallbacks.** These experiments
use `4f8a233b` and preserve the production sources. The
[arithmetic contract](../../ARITHMETIC.md) applies to each output.
A different valid reduction tree can change low bits. If identical bits
to this revision are required, restrict the work to exact counts or
order-preserving transformations.

## Five experiments

| Option | Finding | Decision |
|---|---|---|
| [Exact structural updates](structural/README.md) | Counting unit contributions sped up the mapped factor loop 1.58–1.62× and crossed factors 1.21–1.25×. All tested accumulator bytes matched. A weighted cross lost about 7%. | Dispatch once per homogeneous moment. Keep arbitrary weights on the original path. |
| [Screen before compensating](certify/README.md) | A sum and a sum of absolute products in the same pass gave 3.5–4× for easy sums and 2.9–3× for easy scores. Retries added 29–36% on near-zero fixtures. | Start with ordinary contiguous finite columns, where the original inputs remain available. |
| [Block bounds](blocks/blocks.md) | Across 6,400 integer-reference cases the depth-aware test passed every error check. Blocks of 128 accepted 91/256 deliberately small residuals versus 12/256 for a single block. | Compare balanced 128-row blocks with the separately timed 512-row version. Each tree needs its own bound. |
| [Cached norms](cache/cache.md) | Reusing norms beat rebuilding them. In the signal fixture the fused absolute-product sum admitted 20/24 cells versus 17/24 for cached norms, taking 1.40 vs 1.85 ms. | Defer a dedicated cache. Reuse facts already obtained during validation only on immutable snapshots. |
| [SIMD across columns](simd/README.md) | Accumulator bytes matched. Pairing large sums took 0.67× baseline on x86-64-v3 and 2.04× on v4 on the same machine. | Keep the existing kernel. |

Each timing compares variants within a single probe on a shared AMD Ryzen
AI 7 PRO 450 laptop. The probes use different fixtures, CPU cores and
compiler options. Ratios cannot be multiplied or read as whole-fit gains.

## When do the scores need compensation?

The [call trace](newton.tsv) covers every full and trial evaluation in
two 200,000-row Python weighted logistic fits. The solver used the
unchanged prepared implementation. After each fit, [newton.py](newton.py)
reconstructed ordinary score operands at the saved coefficients and
checked the resulting gradients against the solver. The [C probe](decision.c)
then applied the 512-row screen to each reconstructed dot. For indicators
it gathered the active terms in row order. The counts describe eligibility
under that tree. They exclude gathering and replay costs in a real
row program. They do not measure a change in solver speed or trajectory.

| Factors | Calls | Cells accepted | Calls with no accepted cells |
|---|---:|---:|---:|
| One | 13 | 1,101 / 1,313 (84%) | Last 2 |
| Two | 15 | 1,430 / 1,950 (73%) | Last 4 |

The first nine calls in each fit passed every cell. On the final six
calls across the two fits, all 722 cells needed the fallback. Another
ten indicator cells needed it earlier. All 3,263 results after any
retries passed comparison with the core exact accumulator. This shares
code with the fallback. The separate block probe has an independent
integer reference.

From the repository root with the matching Python package and verification
dependencies installed, run on Linux with GCC and assertions enabled

```sh
bash notes/architecture/opportunities/safeguards/newton.sh
```

## Before integration

- Preserve the decision for a given result across output subsets. Never
  let earlier solver calls or cache warmth change its arithmetic.
- Keep the original operands available for retries. A weighted triple
  needs a separate argument for intermediate underflow. Preserve host
  handling of missing and nonfinite values, selection and omitted groups.
- Review bounds for every reduction tree, including worker merges and
  range limits. Verify independently against high-precision references
  around zero, the acceptance boundary, underflow and overflow.
- Time whole R and Python calls including cold data, late Newton steps,
  weighted controls and multiple threads. The product studies show
  where time may be saved. The implementation still needs these checks.
