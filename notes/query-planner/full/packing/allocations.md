# Full Gram allocation verification

This compares the immediate pre-packing source snapshot with its replacement structured.c in isolated Python release builds. The baseline already shares worker offsets and omits unused moment maps. Both extensions used the [same arena instrumentation](../storage/instrument.py), with all canonical C files copied into the temporary Python sources. The measurements describe the C full-Gram step on structured designs. They exclude graph capture, plain NumPy input dispatch, R execution and host-level allocations.

## Results

All 56 output matrices matched baseline bytes, were exactly symmetric and agreed with independent NumPy products at rtol 1e-10 and atol 1e-9. Peak live core scratch decreased in 46 cases and never increased. The ten ties were factor-only inputs at 2,048 rows or more.

| Weighted design | Rows | Columns | Workers requested | Baseline MiB | Candidate MiB |
|---|---:|---:|---:|---:|---:|
| One numeric matrix term | 16 | 1,024 | 1 | 48.000 | 0.125 |
| Separate numeric terms | 16 | 1,024 | 1 | 40.004 | 0.254 |
| Matrix plus 16 indicators | 16 | 1,040 | 1 | 48.562 | 8.684 |
| One numeric matrix term | 8,199 | 256 | 4 | 34.501 | 17.501 |
| Separate numeric terms | 8,199 | 256 | 4 | 34.002 | 33.502 |
| Matrix plus 16 indicators | 8,199 | 272 | 4 | 34.818 | 18.320 |

The counters measure live payload bytes requested through xtx_alloc. They exclude the input, output, allocator metadata, Python heap and BLAS scratch. For example, the result alone still needs 8 MiB at width 1,024. The largest reductions occur where a contiguous numeric block supplies the packed input or the design has fewer rows than the usual panel. Tall, separate numeric terms still require packing. The candidate cannot read across unrelated allocations as one matrix.

## Timing protocol

Two child processes load independent native extensions. Requests run serially on the same CPU set. Each case starts with a reference check, then 14 alternating pairs. The first two pairs warm both paths. Reported times are the medians of the last 12 calls, with batches of 32 for one-worker factor-only calls. One BLAS worker was requested. The [same-build control](allocation-control.csv) ran both processes against baseline. Its median second / first time ratios were 0.998 with one worker and 0.981 with four.

| Paired sweep | CPU set | OpenMP wait | Median candidate / baseline, one worker | Four workers |
|---|---|---|---:|---:|
| [Initial, concurrent test workers](allocations.csv) | 4–7 | default | 0.934 | 1.108 |
| [Different CPUs](allocation-repeat.csv) | 0–3 | default | 0.899 | 0.962 |
| [After competing Python workers finished](allocation-final.csv) | 4–7 | default | 0.918 | 0.934 |
| [Passive waiting](allocation-passive.csv) | 4–7 | passive | 0.926 | 0.935 |
| [Passive repeat](allocation-passive-repeat.csv) | 4–7 | passive | 0.973 | 0.933 |

The two extension processes can leave idle OpenMP teams spinning on the same CPUs while the other process runs. Concurrent test sessions also affected the initial sweeps. The passive runs reduce this interference. They do not imply any change to package thread defaults. The memory counts and output bytes were identical across the five sweeps for each build.

The wide mixed weighted request (16 × 1,040) fell from 12.65 to 1.93 ms and from 12.78 to 1.98 ms in the passive repeat. The taller 8,199 × 272 mixed weighted case with four requested workers moved from 11.06 to 9.64 ms and from 11.36 to 10.12 ms. The one-worker 2,048 × 144 weighted mixed case slowed from 1.65 to 2.08 ms, then improved from 1.57 to 1.38 ms. Across the two passive sweeps the largest observed increase for any one-worker case was 0.499 ms. With four workers it was 0.013 ms. This evidence supports reduced scratch and the wide-case gains. Timing estimates for individual small cases are noisy.

## Replay

From the repository root on Linux, supply two source directories containing c and python to [run-allocations.sh](run-allocations.sh). For example, run `OMP_WAIT_POLICY=PASSIVE CPUS=4-7 bash notes/query-planner/full/packing/run-allocations.sh /tmp/xtx-pack-base /path/to/candidate`. The script builds in a temporary directory and reports its location. Supply the baseline twice for the control. The [comparison](allocation_probe.py) uses the original storage sweep seed and input order. The column width includes indicators. sweep_p identifies the input family and is independent of width for the repeated factor-only controls.

The sole candidate substitution in the baseline snapshot was c/src/structured.c. The SHA-256 digests of the tested files were `23a2c5313479bb7971b01034b29ae04e63c64400941b5369866ae28f37da983c` (baseline) and `aa7ad4404a55bbe446a01129c7878fc039a3ee29108e712cc0ff611e654f9b4d` (candidate).
