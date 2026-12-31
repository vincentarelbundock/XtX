# Ordinary syntax and shared resources

Rechecked Kata 5cy2, 1vaa and zbjp on the in-memory planner near 59d5eb00 with the concurrent ordinary-input changes. The patches here are independent experiments. They were evaluated outside the checkout. All timing and allocation comparisons are local measurements.

## 5cy2 — Preserve the identity of the host operation

**Recommend [isolated.patch](isolated.patch) and [tests.patch](tests.patch) together.** For ordinary R matrices the two arguments in crossprod(X, X) previously acquired distinct roles. X on the left was a reader, while X on the right remained an ordinary numeric matrix. The planner therefore missed the self product. The proposed rule checks the already interned operand by address and shares a second lightweight reader for this form only. It shares the matrix storage and lives inside this graph. The host still sees the original two arguments. Equal values in different objects do not establish an identity.

On a 24 × 1024 matrix, [the control](base.csv) allocated an 8,388,656-byte matrix for either the diagonal or a selected column. [The proposed change](isolated.csv) reduced the largest single R allocation in both cases to 8,240 bytes. Separately written full and diagonal requests for the same two-argument product use the full result and a copy step. An independently allocated equal Y in crossprod(X, Y) still takes the ordinary path. The clocks here have millisecond granularity, so zeros mean sub-resolution. [self.R](self.R) checks labels including NA, duplicates and empty labels, edits, nonfinite values, magnitude extremes and simultaneous full requests. The patched plain graph test file passed 91 checks against the integrated build with a process-local replacement of xtx_plan_kind.

**Reject [self.patch](self.patch)** despite the shorter code. It aliases the one-argument and two-argument forms. In a list of both full products that caused the second result to differ from the corresponding host call on this BLAS. [Trial figures](trial.csv) precede the failing exact-equality check. Full products may use different BLAS reductions even when the mathematical answer is symmetric.

Other boundaries remain deliberate. Explicit x = calls and ordinary t(X) %*% X still bypass R projection in this probe. Rewriting them must preserve the named call or method, matching rules and matrix metadata. The Python plain trace gap is recorded in [backward-next](../backward-next/README.md) and is being handled with the ordinary-array changes. Existing design trace, diagonal and default-argument proofs remain useful. Keep direct NumPy ufunc protocol changes outside this pass for the reasons in [syntax-followup](../syntax-followup.md).

## 1vaa — Retain adjacent default solve batches

[The Python experiment](factors.py) compares four direct NumPy calls, the actual packed helper and one explicit SciPy pivoted LU resource. Each matrix is well-conditioned. The last case additionally requests a dense inverse and the signed log determinant. LU uses one solve against an identity and derives determinant sign from pivot parity and diagonal signs. Median times in ms over five rotating orders include packing, factorization, solves and extra requests. Capture and planning are excluded. Peaks use tracemalloc separately and omit untracked native scratch.

| Order 768 | Host | Packed | LU | Packed peak / LU peak |
|---|---:|---:|---:|---:|
| Four columns, one BLAS thread | 35.52 | 9.42 | 9.68 | 4.80 / 4.75 MB |
| 2,305 columns, one thread | 126.45 | 110.47 | 93.63 | 47.21 / 18.88 MB |
| Four columns + inverse + log determinant, one thread | 117.40 | 79.22 | 48.49 | 14.19 / 14.19 MB |
| Four columns + inverse + log determinant, four requested threads | 67.83 | 46.14 | 35.14 | 14.19 / 14.18 MB |

See [one thread](factors-1.csv), [four threads](factors-4.csv) and [previous R and Python results](../solver-followup.md). A resource can reduce packing and repeat decompositions. It cannot replace these calls transparently under their present contracts.

* The singular NumPy solve raises, slogdet returns zero sign and negative infinity, and the SciPy factor path warns and produces nonfinite output. Moving the decomposition ahead of its first actual consumer changes observable effects. Packing only compatible adjacent calls and replaying failures in original order preserves this boundary.
* [R probes](contracts.R) confirm that positive definiteness permits chol while solve rejects the condition estimate. Changing tolerance changes the answer. A rank-deficient base QR gives an NA coefficient while the LAPACK QR path reports full rank. A vector solve and inverse multiplication also give different ranks of output.
* Keep already shared explicit factors and the blocked triangular kernel. Avoid hidden QR or Cholesky substitutions, unconditional inverse-action rewrites and a graph-spanning factor cache. Separate native factor resources would need host-specific failure handling, including when only a determinant is requested, and a lifetime bounded by unchanged inputs. There is no evidence for a width cutoff.

## zbjp — Share exact requests within their live scope

[The resource probe](resources.py) compares four requests for the same counts, four identical grouped matrix sums and four distinct vectors. Shared means writing the computation once and reusing its result in the graph. The validation trial copies codes and checks exact equality before each reuse. For distinct vectors a single grouped product takes either an existing transposed view or a newly packed matrix. Times are seven-run medians including capture and output collection. Traced peaks are measured separately.

| 250,000 rows, 64 groups | One worker, ms | Four workers, ms |
|---|---:|---:|
| Counts, separate → shared → validated | 1.02 → 0.27 → 0.39 | 1.05 → 0.27 → 0.37 |
| Repeated eight-column sum, separate → shared | 2.84 → 0.77 | 3.09 → 0.86 |
| Distinct vectors, separate → view → packed | 0.95 → 0.61 → 1.71 | 0.57 → 0.43 → 1.42 |

[One worker](resources-1.csv) and [four workers](resources-4.csv) include a small control and 8,192 groups. One shared result saves at most three of four grouped passes. A validation snapshot added about 1 MB and still read all codes on each check. Packing distinct vectors added about 8 MB. Keep the existing direct matrix case and shared nodes. Decline automatic packing and a persistent count or panel cache.

The mutation check changes the backing codes of a read-only view and the response between computes inside the same block. Correct counts change from (2, 2) to (1, 3), and correct sums from (1, 5) to (0, 12). Group counts are eager, while the sums are deferred. Even graph-local commoning at capture can therefore be incorrect. Any future automatic reuse should combine ready readers inside one uninterrupted execution step, preserving code identity, row order, scales, group cardinality and pivot order. Use the [existing exact categorical partition proof](../factor-scopes.md) for repeated rows and keep the existing fused panel and row-program scope. Neither a matching group key nor a matching array address establishes equality across a host call.

## Replay

Run from the repository root with the corresponding integrated packages installed. The two R patches require an unmodified graph_plan.R at the candidate revision. self.R replaces one function only for that R process. Running the rejected self.patch in place of isolated.patch can fail the simultaneous full-product assertion.

```sh
d=notes/query-planner/canonical-next
for n in 1 4; do
    OPENBLAS_NUM_THREADS=$n OMP_NUM_THREADS=$n python/.venv/bin/python "$d/factors.py"
    OPENBLAS_NUM_THREADS=$n OMP_NUM_THREADS=$n python/.venv/bin/python "$d/resources.py"
done
Rscript "$d/contracts.R"
work=$(mktemp -d)
cp r/R/graph_plan.R "$work/plan.R"
patch "$work/plan.R" < "$d/isolated.patch"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript "$d/self.R" r/R/graph_plan.R
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript "$d/self.R" "$work/plan.R"
```
