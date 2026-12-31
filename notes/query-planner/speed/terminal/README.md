# Terminal operations in R

The main opportunity is avoiding R work around an already efficient host product. In a warm 16 × 4 block the empty block cost 23 μs, recording a product without requesting it cost 98–100 μs in total, and requesting it cost 172–174 μs. The previously measured native planning step takes about 3–4 μs. The direct host wrapper took 2 μs. On the tall case the wrapper was within 1–6% of eager, and a warm ordinary Gram showed no input duplication in tracemem and no R allocation over 1 MB in Rprofmem. These checks cannot detect native BLAS scratch. The unrequested capture control has a different expression, so differences of medians only approximate incremental costs.

Two experiments modified the namespace inside disposable Rscript processes. Neither changes the package. Times below are medians in μs. Compare with eager in the same run, as CPU speed varied across runs.

| Version | Workers | 16 × 4 block | 32768 × 32 eager | 32768 × 32 block | Excess | Assigned block, tall |
|---|---:|---:|---:|---:|---:|---:|
| Current | 1 | 174 | 1482 | 1747 | 18% | 1732 |
| Terminal expression | 1 | 37 | 1507 | 1582 | 5% | 1869 |
| Deferred record | 1 | 88 | 1503 | 1659 | 10% | 1655 |
| Current | 4 | 172 | 754 | 1022 | 36% | 997 |
| Terminal expression | 4 | 28 | 616 | 663 | 8% | 842 |
| Deferred record | 4 | 88 | 721 | 820 | 14% | 821 |

The **terminal expression** experiment caches a version of a sole positional product with leaf arguments that omits the ordinary capture adapter. Base R still dispatches S3 methods. This shows the potential savings but misses assignment, aliases and equivalent spellings. It can also change when arguments are forced and how errors are reported. Avoid shipping syntax-specific handling.

The **deferred record** experiment keeps the first ordinary product as a graph node, building its planner record only when another node, a diagonal consumer or an explicit plan needs it. A lone pending product executes through the existing graph call and result cache. This benefits assignments as well. It requires tracking partially encoded graphs across several readers. The first prototype failed on diag() because it reads records directly. The revised probe handles that consumer, but future consumers could repeat the mistake.

Keep the existing path for now. If revisiting, first centralize record access behind a single interface and make the invariant explicit that an independent host operation with no downstream consumer can execute directly. Verify explain, repeated materialization followed by graph extension, error context, nested blocks and multi-node overhead before adoption. The probes only check equality for ordinary full and response products. No broad regression suite was run against these experiments.

Run `bash notes/query-planner/speed/terminal/run.sh /path/to/integrated/R/library` with the microbenchmark package available, adjusting CPU affinity as needed. Products and controls are shuffled within each of 51 rounds for the two small-width cases and 11 rounds for larger widths. Worker counts set the OpenMP and XtX options with OPENBLAS_NUM_THREADS fixed at one as in the parent benchmark. CSV files include a response vector, wider and square cases. The probe uses internal function bodies and is specific to this build.
