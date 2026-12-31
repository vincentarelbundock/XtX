# Reweighting an in-memory Gram operator

Run `bash notes/optimization-audit/work/weights/replay.sh` at the repository root on Linux with R, microbenchmark and the package dependencies. Replay builds private copies of the current tree, reverses the isolated change in the comparison build and disables pair planning only for the forced control. Measurements here used GCC 15.3, R 4.5.3, one pinned CPU, one BLAS thread and private builds sharing all other object files. The kernel is serial. The machine was shared, so treat absolute timings as illustrative.

## What changed

The previous loop streamed all rows separately for each grouping, checked both factor codes at every table lookup and resolved both basis pointers for every row and coordinate. Now validate each factor once, bounds-check row maps while parsing, keep checks on occupied table slots and traverse all groupings within each existing BLOCK of rows. Reuse slot scratch across coordinates. A global reduction needs no scatter and the intercept product just sums weights. Independent partial sums keep their existing order and flush intervals. Extra scratch is one panel of integers and ones (24 KiB) plus a sum descriptor per grouping. The old two pointer arrays per widest group disappear. No changes to retained state, selection rules, worker count or serialized format.

A panel alone with a scatter for the global group regressed mixed designs. Keeping groupings outermost still streamed the same tall numeric columns repeatedly. Both alternatives were dropped. Each pair still needs its own lookup and update, so this does not reduce the asymptotic number of scatter operations.

## Measurements

- paired.csv alternates the two native build routines on the same plan over ten updates, positive and signed. Every case also checked identical returned objects on NULL, positive, signed and zero weights. Heights 12,003, 120,000 and 500,001, two, four or eight factors, pure factors, mixed continuous/integer/logical, or slopes. Only plans selecting pairs enter these results. Median of per-case median paired speedups 1.25×, 32/38 faster. Two-factor mixed is the main exception at 0.906× median and 0.858× worst. Extra code validation and panel traffic are plausible costs with little reuse. No shape exception added.
- wide.csv varies continuous width from 2 to 32 at 120,000 rows. All ten faster, 1.30–2.07×. Timings include host marshalling and exclude planning and solving.
- repeated.csv replays the earlier adoption workloads with a cold plan per sample, four alternating measurements per implementation. The four-factor 10-build single-product case fell from 25.63 to 17.16 ms. Other routes act as noise controls.
- four.csv compares the new build against forced full cells directly in a separate run, ten samples per configuration. Ten single-product updates still cost 14.98 vs 12.97 ms. One build with 100 products cost 2.85 vs 43.74 ms. Retained bytes were 17,628 vs 1,392,076. A strategy crossover remains workload dependent. All repeated workloads check direct row products.
- The R tests for Gram cells, pairs and panel tails passed 354, 58 and 18 checks respectively.

## Remaining work in cells.c

1. basis_of materializes every numeric interaction for all rows on every update. A shared panel evaluator for cells and pairs could bound that scratch. Preserve numeric product order and avoid copying directly addressable columns.
2. xtx_core_gop_build gathers moments separately into diagonal and triangle, then scans for finite values. Fusing the checks trades branch-free contiguous scans for branches on indirect loads. Measure large sparse triangles first.
3. plan_read and read_terms repeat structural validation. The serialized plan and design can be altered independently. Removing those checks would require an ownership or immutability guarantee.
4. Planning may group full keys before add_pairs constructs marginal tables and counts then fills its sparse pattern. Full grouping supplies the competing cost and byte estimates, and the count pass bounds storage. This is cold work amortized by the plan cache.
5. cell_moments mirrors triangular entries for cell_mult and the solver. Packed storage could reduce bandwidth but would complicate both consumers. Pair RHS products still use a separate host fallback. Combining them with reweighting would need explicit RHS semantics and independent tests.
