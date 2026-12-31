# Direct indexing and row grouping

**Keep the bounded range table, the small initial hash table and adaptive growth for now.** A simpler implementation with a fixed number of slots was much faster for distinct rows, but increased measured memory by tens of MiB even on a count-only call. Ordinary doubling hurt high-cardinality cases in both timing sweeps. None of the experiments establishes an optimum for 4, 128 or 8.

## Direct indexing of whole numbers

In [keys.c](../../../../c/src/keys.c) the map contains one int per value between the extremes, including gaps. The limit on the inclusive span is 4n, capped at INT_MAX/2. On this build the map therefore costs at most one 16-byte hash slot per row. Hashing uses at least two slots per distinct value, plus keys, counts, ordering scratch and earlier allocations. Neither width nor row count tells us how many distinct keys there are.

[170 paired comparisons](trials.csv) include integers, factor codes and integral doubles. All forced routes produced the expected ordered levels, counts and codes. Summing one median per case gave 1,081 ms always using hash, 869 ms with a one-int-per-row map ceiling, 414 ms under 4n, 219 ms under 8n and 185 ms under 16n. The grid deliberately includes many dense inputs just beyond the existing cap. A 16n policy would choose direct indexing in every test, and could use up to 64 bytes per input row on a sparse range.

| One million shuffled integers spanning 8 million values | Range table | Hash and sort |
|---|---:|---:|
| One million distinct | 26.93 ms, 40.0 MB | 103.50 ms, 100.3 MB |
| 32 distinct | 7.36 ms, 32.0 MB | 3.62 ms, 23 KB |

The current gate misses the first opportunity. For n = 262,144 and all keys distinct, widening the span from 4n to 4n+1 changed the chosen median from 2.13 to 24.49 ms. Removing the gate in favor of direct indexing cannot handle arbitrary integer ranges. A future experiment could reuse cardinality already known to the caller. An extra scan to measure cardinality would duplicate much of the work.

## Grouping by exact row values

[groups.c](../../../../c/src/groups.c) stores only representative row indices, recomputing all components of their hash on each growth. The initial 128 slots support 64 representatives. When half full the index doubles once and up to twice more, stopping at capacity for n or the supplied group limit. Growing in fewer stages can reduce both rehash work and peak scratch when the old and new tables coexist. With 1 million unique single-column keys, ordinary doubling took 72.54 ms and 12 MiB versus 46.64 ms and 10 MiB with current growth. At 32,769 distinct keys among 262,144 rows, doubling used 0.75 instead of 2.25 MiB.

The first [73 comparisons](trials.csv) include narrow and wide hash inputs with a shared double vector, bounded rejection, ordered and shuffled keys. The [50 follow-up comparisons](holdout.csv) use 300,000 rows and one integer column plus up to seven distinct double arrays. The table reports summed medians in ms for the selected workloads. The last column isolates all-distinct eight-column keys from the follow-up.

| Policy | 73 cases | 50 cases | Eight columns |
|---|---:|---:|---:|
| Current | 1,281 | 605 | 75.43 |
| Double each growth | 1,607 | 769 | 128.59 |
| Start at 2, same growth | 1,314 | 604 | 78.12 |
| Allocate maximum power-of-two capacity once | 1,153 | 448 | 24.77 |
| One bucket per possible group, chain in output | | 371 | 16.81 |
| Two slots per possible group, linear probing | | 389 | 18.46 |

Starting at 2 slots grows through 16 to 128 before following the ordinary schedule for large limits. It saves at most 504 bytes of initial allocation and adds two growths for more than eight distinct rows. Large differences for high cardinalities between those seeds should be treated as timing noise.

Both [experimental fixed tables](chain.h) use the smaller of n and the distinct limit for capacity, mapping a uniformly mixed 32-bit word to an arbitrary range by multiplication. Chaining stores the previous representative in the map and encodes duplicates by negative first-row indices. A final pass converts links to dense IDs. Chaining needs separate links for the count-only path. These prototypes lack production allocation safeguards.

[Fresh-process measurements](large.csv) on five million doubles, 32,769 distinct, count only:

| Limit | Current timing and peak RSS growth | Fixed two slots timing and peak RSS growth |
|---|---:|---:|
| 5,000,000 | 62.21 ms, 2.44 MiB | 49.31 ms, 36.90 MiB |
| 65,536 | 54.83 ms, 0.80 MiB | 34.38 ms, 0.65 MiB |

Thus even the demand-zero behavior of calloc on Linux cannot be relied upon to keep resident bytes low. At 100 million rows the fixed linear table could require 800 MB for a handful of groups. A caller with a genuinely tight upper bound is the strongest use case for preallocation.

## Replay

Run here on Linux, changing CPU 1 in the scripts if needed.

```sh
out=$(mktemp -d)
sh run.sh "$out"
python3 score.py "$out"
```

[The main harness](bench.c) uses the original static C routines in a diagnostic build. The range scan runs before each forced single-key route. The row test stops before constructing the first-occurrence vector. Timing includes allocation and release. Policies run in randomized order for five rounds after an untimed correctness comparison. For each completed row grouping the map matches the original exactly. Rejected calls return −1. Requested scratch excludes caller-owned inputs and outputs. Hash growth counts both live arrays. [The separate memory harness](large.c) takes the median of three calls, compares counts and completed maps to independently assigned IDs, and reports process high-water RSS growth from immediately before the first call. The RSS metric also includes map writes and validation when the map was requested. All tests are single-threaded. Other processes can share caches and memory bandwidth. No production files changed.
