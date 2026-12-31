# The work floor and the default worker limit

These are separate policies. The host picks a limit, usually half the available logical CPUs rounded up. Each reduction chooses T up to that limit according to work, independent partitions, estimated merge volume and accumulator bytes. The floor is 8,192 **work units per worker**. Only the simplest column sum equates one unit to one row.

## Isolating the floor

[Temporary build](build.sh) · [Workloads](profile.R) · [Raw trials](floor.csv) · [Per-case summaries](cases.csv)

The private test setter also changes interrupt frequency, parallel merge partitions and crosstab scheduling. I held those three uses at 8,192 and varied only the reduction floor. The diagnostic build records the last return from the worker selector. A zero means no call was observed. This measures the scheduler's decision, not the number of resident OpenMP threads. The merge-volume and memory guards always apply.

The sweep requests eight workers on eight separate physical cores, one BLAS thread, and also runs a serial control. It crosses ten heights from 2,048 to 524,288, including immediate neighbors of the two- and eight-worker boundaries for vectors, with five workloads. They are grouped sums of one or four columns, weighted structured grouped sums, a weighted Gram and a four-response product. The mixed design includes a continuous variable, an integer, a logical predictor, a factor with 64 levels and its interaction with the continuous variable. All calculations were compared against one worker with R's all.equal at tolerance 1e−9.

| Floor | Cases changing worker count out of 50 | Sum of time changes in those cases, µs | Largest individual increase, µs |
|---|---:|---:|---:|
| 1 | 9 | +10.98 | 3.53 |
| 2,048 | 8 | +4.88 | 4.61 |
| 8,192 | 0 | 0 | 0 |
| 32,768 | 10 | +12.97 | 8.82 |
| 131,072 | 28 | −301.95 | 87.51 |

Each comparison sums one median per affected case relative to the current floor. When two floors give the same schedule, timing differences are noise. Including those unchanged routes would make the first alternative appear to lose 2.28 ms. The apparent saving at 131,072 depends on one mixed grouped sum that gained 346 µs. Repeated timings of the same schedule were volatile in that regime. The data give little support to exact tuning.

**Decision.** Keep a single shared scale while it also serves other operations. Retiring the reduction check alone has low absolute cost here, but the remaining guards would still select large teams for cheap calls. For example a 4,096-row vector used eight workers at floor 1 and took 7.0 µs versus 3.8 µs with one. At 65,536 rows, using eight took 33.2 µs versus 44.4 µs for one under the highest floor. The per-call losses may matter in repeated loops.

## How many workers?

[Four physical cores](four.csv) · [Eight physical cores](eight.csv) · [All 16 logical CPUs](full.csv)

The worker sweep keeps 8,192 fixed and varies the requested limit from one to all available CPUs in powers of two. It includes the previous five operations plus a fused Gram, response and diagonal, a standalone diagonal, and numeric Grams at widths 8, 32 and 96. Heights are 8,192, 65,536, 262,144 and 1,048,576. The largest 96-column input is omitted to bound memory. Each row below sums the 39 case medians in milliseconds, treating every case as one call. This weights expensive operations heavily, especially numeric Grams.

| CPU allocation | 1 | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| Four physical | 262 | **164** | 180 | | |
| Eight physical | 254 | 184 | **153** | 129 | |
| Eight physical with SMT | 267 | 172 | 151 | **116** | 159 |

Bold marks the explicit limit corresponding to the default. On the full machine at 1,048,576 rows, the mixed Gram improved from 6.40 ms with eight to 5.32 ms with sixteen, while its diagonal slowed from 3.73 to 5.98 ms. A four-column grouped sum used at most four workers for both requests. Warm pools, team resizing, placement and memory pressure can influence these results.

## Fixed policies in fresh processes

[Independent control](fixed.R) · [Measurements](fixed.csv)

To check whether changing the requested team during a run drove the result, I repeated five larger workloads with a fresh process per policy, the unmodified package and two seeds. Each used 262,144 rows, the mixed Gram, four responses, diagonal, fused request and a 96-column numeric Gram. Here the default actually used the package setting. All means the maximum request. The table sums five medians, each from three batches of four calls. Time is in ms. CPU time sums across threads. Rounding in the operating system's CPU clock matters most for short calls.

| Available CPUs | Seed | Serial wall | Default wall | All wall | Default CPU | All CPU |
|---|---:|---:|---:|---:|---:|---:|
| 8 physical | 811 | 102.63 | 45.53 | 57.53 | 156.75 | 375.25 |
| 8 physical | 812 | 91.60 | 52.75 | 44.29 | 186.00 | 330.75 |
| 16 with SMT | 811 | 90.16 | 43.12 | 58.29 | 328.00 | 760.00 |
| 16 with SMT | 812 | 90.21 | 43.34 | 74.06 | 322.50 | 985.00 |

**Serial control matters.** The OpenBLAS library reports USE_OPENMP. OPENBLAS_NUM_THREADS=1 alone did not ensure serial execution. On eight physical cores, one XtX worker took 45 ms wall and 359 ms CPU for the numeric Gram at seed 811. The [serial control](serial.csv) also set OMP_NUM_THREADS=1. Across the five jobs its wall and CPU totals agree within a millisecond. Only this separate control supplies the serial column here. The first sweep shows requested XtX counts with the host's normal BLAS interaction. Its one-worker column is unsuitable for computing pure parallel speedup. Neither measurement directly counts active BLAS threads.

**Decision.** Preserve the documented half default. On this SMT machine it gave much lower CPU consumption and better elapsed time than requesting all 16 in both fresh-process trials. Restricting the same machine to one logical CPU per physical core gave mixed elapsed times. The fraction cannot identify core topology, memory bandwidth or other callers. A concurrent-job throughput experiment and testing on more machines are needed before changing a global default. A portable improvement to investigate first is avoiding repeated worker initialization and merging where the algorithm permits independent outputs.

## Reproduction

From the repository root with R, XtX's dependencies, microbenchmark, Python 3 and taskset available, use an empty scratch directory. The scripts overwrite their own raw CSVs. Adapt affinity lists to the machine. The scoring script assumes the three allocation sizes above.

```sh
p=notes/optimization-audit/thresholds/threads
d=$(mktemp -d)
bash "$p/build.sh" "$d"
for mode in floor full eight four; do bash "$p/run.sh" "$d" "$mode"; done
mkdir "$d/stock"
cp -r r "$d/package"
R CMD INSTALL --preclean --no-byte-compile -l "$d/stock" "$d/package"
bash "$p/fixed.sh" "$d/stock"
bash "$p/serial.sh" "$d/stock"
(cd "$p" && python3 score.py)
```

The diagnostic runs used R 4.5.3, GCC 15.3 at -O2 with floating-point contraction off, OpenBLAS 0.3.33, Linux x86-64 and AMD Ryzen AI 7 PRO 450. Each input saw five shuffled rounds of policies, each with an untimed call followed by an adaptively sized batch targeting 2 ms. Worker counts were captured on the untimed call. This measures warmed user calls, including host overhead. CPU time in individual short batches can round to zero. The fixed-process runs use two different seeds and reverse the policy order for the second. They test deterministic repeatability within each configuration. The diagnostic runs additionally check all alternatives against one worker. These are local observations with limited replication.
