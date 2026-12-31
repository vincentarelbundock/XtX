# Removing choices from the in-memory C kernels

The first experiment for each decision tried eliminating a route or the work that makes the decision necessary. Two changes are in the shared core. Neither introduces a fitted timing constant. The second adds a bounded BLAS path and keeps ordered evaluation for unsupported inputs.

* [Rectangular cross-products](grouped/README.md) use a single aggregate budget. A single large factor grid can no longer veto structured computation for every term. Across 258 comparisons the new choice was faster in 124 of 130 affected cases. Admitting larger tables can increase memory. The largest loss was 14.3 ms at 4,096 rows and 2,096 columns per side.
* [Selected numeric products](packed/README.md) use bounded BLAS panels. Summed time across 80 measurements fell from 1,505 to 719 ms. The 16× host decision remains because packed execution is limited to eligible inputs and did not always beat a full product.

## Decisions retained

| Decision | What prevented removal |
|---|---|
| [Check adjacent codes at both ends](runs/README.md) | Direct accumulation took 52 versus 20 ms for a sorted weighted interaction. Always using runs took 16 versus 10 ms with random codes. The endpoint test still misses some partly sorted inputs. |
| [Four integers per input row](hash/README.md) | Dense and sparse observations at identical key ranges favored different representations. Increasing the cap would reserve much larger tables for sparse inputs. |
| [Initial 128 slots and speculative growth](hash/README.md) | Starting at two saved at most 504 bytes. Ordinary doubling slowed both sweeps. Fixed allocation increased resident memory growth from 2.44 to 36.9 MiB in a five-million-row count. |
| [Row versus column partitioning](reductions/README.md) | A worker grid changed 30 of 34 doubles in the bitwise test. Preserving order required extra barriers and had large alignment-sensitive losses. |
| [2,048 rows per group](grouped/README.md) | Always partitioning the rows lost up to 172 ms with many small groups. Always using row updates lost up to 646 ms. |
| [Gram and response fusion](fusion/README.md) | Dropping the checks retained expensive unused products. Writing only requested outputs and trimming the dense accumulator won 127 of 156 comparisons in each sweep. This prototype still needs bounded term metadata and support for multiple responses and explicit response Grams in both hosts. |
| [One scan of preparation in the Gram planner](cells/README.md) | Removing the charge sped up 100 applications but tripled time for ten weight updates and slowed iterative solves overall. |

## Build and interpretation

The [hashes](core.sha256) cover the final canonical sources including prior uncommitted changes on 52fa9a86. The [patch](change.patch) isolates this pass. To reproduce the baseline, use a separate disposable copy of the current workspace and run `patch -R -p1 < notes/optimization-audit/next/change.patch` from its root. In each copy run `make sync` and `R CMD INSTALL --preclean -l "$LIB" r` with a different empty library. Use the earlier copy for studies of the original decisions. No SQL changes were made in this pass.

The studies used a single Ryzen AI 7 PRO 450. Exploratory runs used separate CPU masks but could contend for memory and CPU resources. Each sum weights tested cases equally. The grouped study scores proposed decisions from paired route measurements. The final packed measurements compare two compiled implementations. Do not combine sums across studies or infer machine-independent crossover points.
