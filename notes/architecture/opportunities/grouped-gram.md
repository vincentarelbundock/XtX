# Checked dense Grams by group

The [experimental patch](grouped-gram.patch) tests the cost of gathering dense
rows and calling the existing checked product on each group. Stable counting
sort preserves input order within a group. Empty groups get zero matrices.
Excluded rows never enter the packed matrix or weight vector. Each group
supplies its own norms and source entries for replay. A declined product
hands the entire request back to the original row reduction.

In a disposable copy of this revision with the Python build environment
installed, run the [small probe](grouped-gram.py) before and after applying
the patch from the repository root.

```sh
python/.venv/bin/python notes/architecture/opportunities/grouped-gram.py
git apply notes/architecture/opportunities/grouped-gram.patch
make sync
uv pip install --python python/.venv/bin/python --no-build-isolation -e python
python/.venv/bin/python notes/architecture/opportunities/grouped-gram.py
```

The prototype targets symmetric, dense products with unit or directly
supplied double weights. It allocates one row index, group offsets, and one
reusable buffer for the largest group and its weights. Those allocations
share a 256 MiB limit. The dense engine needs **additional** workspace.
The prototype processes groups in order and parallelizes within a group,
so many small groups can be costly. It makes no choice based on an
empirical column count or group size.

Before considering adoption, measure complete calls with equal BLAS budgets
and one and four workers, including packing, validation, repair and peak
memory. Compare narrow and wide designs, many singletons, and one dominant
group. If packing costs dominate, first investigate reuse of an existing
group index or a segmented tile reader. Do not infer a crossover rule from
a few tested shapes.

## Local checks

In an isolated intermediate build, the small Python probe passed before
and after patching. The patched build also passed the probe and the four
dense tile cases under ASan and UBSan with leak detection disabled.
A temporary trace recorded six grouped completions and two declines
for the nonfinite inputs. Separate instrumented checks initialized tile
destinations to NaN and verified that all worker sums were finite before
merging. Simulated workspace for zero, one and three additional matrices
exercised the one-call fallback and the one- and two-worker tile loops.
These checks give no performance estimate.
