# R host operations and deferred planner records

An independent ordinary product can finish without input numbering, planner records or a schedule. Its graph node still holds the operands and result. A new consumer, sibling, diagonal reader or explain request obtains the same ordered records through `xtx_plan_records()`. The host operation uses the usual dispatch, error handling and cache. A failed call leaves the node retryable.

This applies to eligible ordinary matrix products and cross-products, including an assigned result or several aliases of one node. An unused result still needs no numerical call. A surrounding named fusion, compression and designs with their own execution rules retain normal behavior. No size cutoff or expression matching was added. The earlier [terminal experiment](../terminal/README.md) showed why omitting capture by spelling alone misses equivalent programs.

## Results

The one-worker 16 × 4 Gram went from 142 to 75 μs. Assignment went from 144 to 76 μs. Eager R took 0.65 μs. On a 32768 × 32 matrix the full block went from 1661 to 1431 μs. The gap to contemporaneous eager execution fell from 42% to 21%. On 1024 × 1024 the old and new full blocks were within 1% of each other. The optimization leaves a measurable orchestration cost, particularly for low arithmetic intensity.

At four workers the 16 × 4 case went from 135 to 71 μs, and the 32768 × 32 case from 1085 to 976 μs. The corresponding tall gap to eager fell from 48% to 33%. Across shapes and worker counts a single response product was 19–50% faster.

An initial 11.6% slowdown for the larger tall graph at four workers prompted a 121-round repeat on that shape. In the repeat the larger graph was 0.5% and 1.8% slower at one and four workers. The mixed graph was 0.2% faster and 2.1% slower. Explicit intermediates were 1.0% and 0.8% slower. Small additional costs when a pending record must be completed are plausible. The original 11.6% difference did not repeat. In that narrower run the full Gram cost 1172 vs 1051 μs eager at one worker, and 812 vs 708 μs at four. Cache state, hardware load and the other cases timed in a sweep affect these ratios.

## Attribution

On 16 × 32 with one worker, building the record and numbering inputs through the end of capture took around 33 μs, preparing the flat request took 5 μs, the native call 2 μs and returning to the R dispatcher 19 μs. Those stages disappear on the independent host path. The adapter and operation dispatch still cost about 12 μs each. Optimizing the native planner alone would have missed most of this opportunity.

`phases.R` instruments a single full Gram in a disposable process. Each row is the median time in μs from one marker to the next over 101 warmed calls. A skipped stage is zero. Markers add overhead. Compare end-to-end timings using `timing.R`, not by summing these medians.

* `entry` covers public argument processing. `code` includes warm rewrite cache lookup and binding checks. `setup` includes graph creation, scope and cleanup registration. `eval` enters the rewritten call.
* `promise` forces the same three arguments needed here. `validate` checks capture eligibility. `adapter` registers the original array as a design. `node` starts node creation. `record` classifies the operation. `register` numbers the operand and includes the remaining capture work.
* `roots` discovers requests and initializes execution. `pack` prepares the R arguments for C. `native` includes the R-to-C call, planning and conversion of the return value. `steps` decodes the result and schedules execution.
* `dispatch` resolves host arguments. `kernel` is the base R numerical product including its output allocation and internal checks. `collect` stores the result, resolves aliases and exits the block.

`allocation.R` measures 20 warmed calls per case. At 16 and 32768 rows with 32 columns, Rprofmem recorded 8800 bytes per captured Gram before and after. The largest allocation was 8240 bytes, the same as the eager result. tracemem reported no input duplication. Rprofmem omits small allocations from existing pages and native scratch. These checks cannot rule out scans. The host code still passes the original matrix to base R and adds no input traversal.

## Reproduction

Install the R package from commit `59d5eb00` into one library, then install that same package with just the deferred recording R edits into another. Use the same R and numerical libraries. From this directory, run `bash run.sh /path/to/base/library /path/to/new/library`. This uses Linux taskset and R package microbenchmark. Set `CPUS` to change affinity from CPUs 12–15. OPENBLAS_NUM_THREADS stays at 1, with OMP_NUM_THREADS and the XtX thread option set to 1 or 4. The worker setting does not guarantee a particular BLAS thread count.

`timing.R` interleaves the old and new versions of the six changed functions in the same process, using the same data and shared library. Each round randomizes the variant and workload order, empties the rewrite cache on a switch and warms each function before measuring. Equality is checked before timing. The CSVs report median microseconds per call and new divided by old. Multiple graph sizes use the same inputs. Controls include eager and prebuilt products, an unsupported operation, fused reductions, nonfinite inputs, a factor interaction, explicit intermediates and a larger graph. The nonfinite case checks fallback results without counting the number of retries.
