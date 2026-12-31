# Independent response squares (rtby)

**Proceed to graph integration trials.** A single packed moment pass can return independent response squares without either augmentation decision. The current planner still uses its two guards. This experiment changes only an isolated build of c882c760.

## What was tested

The [prototype](response.patch) extends the paired structured C kernel in both packages. The host describes a partition of the concatenated response columns. Positive widths request their own squares. Negative widths request only the design cross-product. This signed encoding is local to the probe. A production interface could pass typed ranges and optional output pointers.

The C plan holds disjoint ranges with an output pointer for each requested square. Each worker updates its X′WX and X′WY accumulators as usual, then reads the same packed columns to update each requested Yᵢ′WYᵢ. Unweighted squares use symmetric rank updates. Signed weights use a general matrix product with the weighted panel. The worker scratch includes the full requested squares. The existing ordered reduction combines them and the upper triangles are mirrored at output. No cross-operand Yᵢ′WYⱼ blocks are formed. The work and memory estimates charge the new accumulators. The prototype declines requests exceeding the existing interrupt tile area when interruption checks are active. Production should tile the response updates within the existing interrupt loop.

For a 32-column design and responses of widths 1 and 31, requesting just the first square reduces the numeric output from 4,096 entries in the augmented square to 2,049 entries. Requesting both uses 3,010 entries. These counts exclude worker scratch and the host's copies of response inputs and outputs.

## Findings

The [Python](probe.py) and [R](probe.R) harnesses force augmented, paired plus separate response products, and direct packed execution on the same build. They invoke the host step including packing, output extraction and native arithmetic. They exclude graph capture, scheduling and retries. Each case is a mixed design with a continuous predictor, categorical predictor and interaction. Requests cover one or multiple response matrices, the first or all squares, signed or absent weights and one or four requested workers. Python uses nine rotated calls per path. R uses nine randomized batches of six calls. BLAS uses one worker.

All **52 Python and 32 R configurations** agreed numerically on every sweep. [Additional Python checks](checks.py) passed 12 small and large combinations of numeric, mixed and categorical designs, vector integer responses, repeated readers with independent outputs, and nonfinite decline. Approximate equality to both baselines does not establish identical rounding or failure behavior.

For each configuration the policy comparison uses the time for augmentation when p² ≤ n and total response width ≤ p and the time for separate products otherwise, as in [the prior guard investigation](../../augmentation.md). This estimates dispatch for eligible distinct operands. It omits the overhead of executing separate graph nodes.

| Sweep | Cases | Direct faster | Ties | Median direct / policy, 1 worker | 4 workers |
|---|---:|---:|---:|---:|---:|
| [Python 1](python-1.csv) | 52 | 45 | 0 | 0.849 | 0.824 |
| [Python 2](python-2.csv) | 52 | 40 | 0 | 0.849 | 0.653 |
| [Python 3](python-3.csv) | 52 | 46 | 0 | 0.849 | 0.654 |
| [R 1](r-1.csv) | 32 | 26 | 2 | 0.872 | 0.868 |
| [R 2](r-2.csv) | 32 | 24 | 3 | 0.875 | 0.826 |

The machine ran concurrent builds and tests. Four-worker timings varied substantially. For eight four-column response squares, four workers and no weights, Python direct took 3.96, 22.96 and 0.93 ms across sweeps. Do not infer a portable speedup from these estimates. The one-worker signal is more consistent. In Python 1, a 20,003 × 32 design with weighted 1 + 31 responses took 2.426 ms augmented and 1.223 ms direct when only the first square was needed. Requesting both took 2.450 and 2.448 ms. With a single unweighted 64-column response, direct took 4.629 ms and separate took 4.540 ms.

Before removing the guards, test actual planner dispatch in both hosts under isolated load. Cover cancellation, repeated and aliased results, dimnames, missing values, vector shape, late retries, workspace exhaustion and interruption. Reuse the existing Gram execution loop in production instead of the experiment's local copy.

## Replay

From the repository root run `bash notes/query-planner/prototypes/response/run.sh` on Linux with the local Python environment and R dependencies installed. Set CPUS for a different taskset range. The script extracts the historical source into a temporary directory, applies the zero-context patch there, copies the same experimental C files into R, and prints the directory containing the results. Run [stats.py](stats.py) with pandas from the result directory or this directory to summarize the sweeps.
