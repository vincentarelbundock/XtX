# Python regression audit · 4xve

## Reproduction

Use Linux with an OpenMP build and the project Python environment. From the repository root, after synchronizing the C sources, run

```sh
d=$(mktemp -d)
bash notes/query-planner/audit-python.sh "$d"
bash notes/query-planner/audit-python-special.sh "$d"
python/.venv/bin/python notes/query-planner/audit-python-paired.py "$d"
```

Both builds use Meson release mode in isolated directories. The reference is commit bcdb4323 and the candidate is the combined working tree. Each run checks that the extension was imported from the expected build. The tests use CPU affinity 4–7 on an AMD Ryzen AI 7 PRO 450, one BLAS worker, passive OpenMP waiting and either one or four XtX workers. CPU affinity and the workload sizes are experiment settings only.

The [broad sweep](audit-python.csv) and [special cases](audit-python-special.csv) use the [guard harness](guard/workloads.py). Each cell is run in fresh processes in AB and BA order. Each process takes the median of seven warm batches, measures memory separately, then instruments graph recording and planning for five repetitions. The CSV reports the median of the two runs and both limits of the paired ratios. End-to-end time includes graph capture, planning, execution and collection. Planning and recording times are nested measurements, so subtracting them does not give kernel time. Output checks compare aggregate sums, missing counts and sizes. They supplement the numerical test suite. The RSS sampler trims free memory before the measurement, samples at the boundaries and approximately every 250 microseconds. Peak rise is a lower bound on short-lived scratch. The host also ran tests during parts of the sweep. Inspect paired ranges before attributing a timing difference to the planner.

The [focused repeat](audit-python-paired.csv) keeps each build warm in a separate process, issuing requests to only one at a time and alternating order within each case. It reports the median of eight paired candidate/reference ratios and the count of wins. A final change grouped projected consumers by common external design, including separately spelled Grams. Only the two selection workloads in the broad sweep exercise that change. The first three affected candidate runs were repeated on cores 8–11 after rebuilding. These measurements replace the stale candidate runs and therefore lack the interleaved order of the other cases. The fourth candidate run and both the special and focused repeats used the updated build on cores 4–7. Use the focused repeat for conclusions about selection timing.

## Regression found during development

On the 100,003-row factor-interaction case with one worker, the first candidate took 7.24 ms to gather a single Gram column and one covered cell versus 0.99 ms for the old full Gram. It scanned rows in the selected kernel even though the design already had fast structured products. Dense trace on 100,003 × 16 took 5.63 ms versus 1.39 ms. The final implementation uses the existing vector products on a basis vector for one structured axis, a direct dense matrix-vector product on dense inputs, and a column contraction for dense unweighted sums of squares. It exploits symmetry to answer a covered cell from either orientation. These decisions use operation structure and require no machine-specific crossover.

## Combined results

All aggregate checks matched across 186 broad and eight special configurations. Dense dimensions were 503 × 8, 100,003 × 16 and 30,003 × 64. The interaction formula has 96 columns regardless of dense width. Reduction probes included dense, continuous, integer and Boolean inputs. Other controls included grouped operations, mixed factors, multiple designs, retained intermediates, matrix responses, large graphs, nonfinite and extreme tails, and eager evaluation.

| End-to-end case | One worker, ms before → after | Four workers, ms before → after | One-worker RSS rise, MiB before → after |
|---|---:|---:|---:|
| 73 × 1,024 Gram column, entry and diagonal | 6.94 → 0.087 | 6.66 → 0.083 | 16.20 → 0.21 |
| 1,800 × 16 prediction diagonal | 6.11 → 0.082 | 6.38 → 0.078 | 49.65 → 0.45 |
| 1,000 × 512 Gram and three solves | 13.69 → 8.73 | 12.82 → 7.90 | 4.04 → 4.09 |
| 100,003 × 8 logistic step returning fitted values | 2.79 → 2.54 | 2.62 → 1.55 | 8.09 → 2.88 |

The prediction case retains the left product and removes the square covariance, which would otherwise occupy 24.7 MiB per copy. The mixed basis-vector method can use more scratch on tall designs because it produces a length-n vector. Multiple right-hand sides also require extra packing. The largest measured incremental RSS increase among the broad controls was 2 MiB in the reductions family.

In the larger broad workloads, the median ratio improved 34% for the reductions and 49% for selection and trace. Unsupported graphs showed a 33% slowdown alongside 33% for eager controls, where the graph is absent. These broad timings are confounded by changing workstation load. For small workloads, the median elapsed increases were 21 and 3 microseconds for one and four workers. Median planning increases were 2.38 and less than 0.1 microseconds respectively. The broad timings alone cannot establish that all expensive controls are safe.

## Paired follow-up and remaining risk

The 60 focused comparisons include the later support for a separately written full Gram and transposed diagonals. Neither syntax appeared in the earlier broad workloads. Another benchmark briefly shared one core at the beginning of the focused repeat. The medians of the per-case timing ratios across worker settings and sizes were

| Case | Candidate / reference |
|---|---:|
| Eager control | 0.970 |
| Unsupported graph | 1.021 |
| Partial graph | 1.002 |
| Multi-response long graph | 1.045 |
| Grouped reductions | 1.016 |
| Panel of reductions | 0.302 |
| Dense selected column and cell | 0.423 |
| Mixed selected column and cell | 0.789 |
| Dense trace | 0.273 |
| Direct nonfinite response | 1.006 |
| Derived nonfinite response | 1.055 |

The large apparent slowdown for ordinary unsupported work did not recur consistently. The series does show a reproducible retry cost with one worker. In the expression `D.T @ (bad - D @ b)` collected with column sums and a weighted Gram diagonal, only the last response was NaN. Both builds made two planning passes. The reference attempted a row program and the candidate attempted a panel. One-worker elapsed times rose from 8.74 to 9.43 ms and 10.28 to 11.23 ms, with the candidate faster in only one of 16 pairs. The four-worker ratios were 0.99 and 1.03. The direct nonfinite response showed little penalty. Keep this as a regression case in 4xve. Check whether existing operand validation can reject this program before executing a partial panel, and measure the cost to successful programs before adopting any additional scan.

## Follow-up on derived responses

The shared panel preparation now checks input finiteness before reading the design. Direct multipliers keep the stricter product bounds. Intermediate arithmetic still has runtime checks. This does extra input reads for successful programs with derived responses, so the comparison includes finite controls.

The [additional alternating run](audit-panel-validation.csv) compares the same combined code immediately before and after changing xtx_panel_inputs. Each configuration has ten pairs. The missing last response became 20–24% faster in all four shape and worker combinations. The corresponding finite program had median ratios from 0.978 to 1.006. Some multi-worker controls were noisy, including a partial graph at 1.088. The measurements do not establish zero overhead.

To replicate, build two isolated packages as in audit-python.sh with the two versions of xtx_panel_inputs, leaving other code identical. Set PANEL_VALIDATION=1 when running audit-python-paired.py. It pins both single-worker processes to the same CPU and uses four CPUs for multi-worker runs. The earlier broad audit predates this last adjustment.
