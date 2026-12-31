# Public examples and execution claims

The [main README](../../../README.md) and [Python README](../../../python/README.md)
introduce repeated evaluations. The [website guide](../../../website/fused-operations.typ)
shows one-shot preparation, independent compilation, grouped scores and
selection by output name in both languages. The examples use ordinary
functions. Python requires an undecorated definition with retrievable
source, so the website presents the prepared Python example as a standalone
file and skips execution of that chunk.

## What changed

- Common subexpression elimination reuses an instruction for the same
  calculation in a row program. Shared evaluation runs several reductions
  together. Neither promises a particular physical scan count.
- A shared DuckDB row program generates SQL for its reductions together.
  Separate statements stay separate. R named arguments and Python keyword
  callbacks execute in order. The guides no longer promise two queries
  for a robust regression or one scan for independently requested products.
- The R examples keep helper calls and control flow outside captured blocks.
  The examples distinguish ordinary blocks from explicit compression and
  the experimental DuckDB block switches.

## Verification boundary

Compared signatures and accepted expressions against the R and Python
preparation sources, block readers and DuckDB dispatch. Parsed the R and
Python fences in the two READMEs and the fused operations guide, 27 in all.
This checks syntax only. The generated R help page for `design_fuse()`
already documents ordered evaluation. Reference generation, execution of
the examples and the site build remain separate checks. No generated
files or published measurements were changed in this documentation pass.

## Final integration

The later reference pass exposed inherited Python methods, rebuilt the R
help and regenerated the published site. The site build executed 321
chunks. Local links were checked against the copied output. The prepared
Python function was exercised from a source file separately. Historical
results keep their revision labels. See [the audit](README.md).
