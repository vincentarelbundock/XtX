# Architecture freeze

Compare the implementation at `ce3f8e43` with main at `4f94fb5e`. The
R help files regenerated at `2ed86a5d` describe that implementation.
Any correction after this point must identify a failing check or an
unacceptable regression. Record the revision actually measured.

## Finish line

1. Build isolated R and Python packages. Run the full local suites,
   R package checks, native sync verification, sanitizers and the graph
   fuzzer. Account for all failures and record skips.
2. Check the shared numerical fixtures, quadratic forms and complete
   fits against independent references. Run at one and four threads,
   with the usual BLAS and the GSL substitution. Check the arithmetic
   primitives with GCC and Clang. Report precisely what was covered.
3. Compare ordinary operations, end-to-end fits, memory, and accuracy
   against main. Include continuous, mixed and interacting designs, both
   languages, both thread counts, and 200k and 5M factor fits. Use the same
   fixtures, timing boundaries and thread budgets within each pair.
4. Resolve correctness failures. Investigate substantial, repeatable
   losses, prioritizing full fits, accidental materialization, and
   work that scales worse than the operation requires. Fix avoidable
   regressions with the existing machinery. Retain required arithmetic
   checks. If a blocker needs a new execution strategy or a weaker
   contract, report it as a blocker and stop. Include the losses in
   the assessment regardless of cause.
5. Publish the results and a ranked backlog, check the final git state,
   and stop. The evaluation can conclude with a recommendation to hold
   the PR.

Vincent approved one change to the [operation contracts](../CONTRACTS.md#computational-behavior)
after the three-column score on mixed and interacting designs regressed
by 8–28 times. A single selected score may use bounded parent-width scratch.
The [arithmetic rules](../ARITHMETIC.md) remain fixed.
There is no new timing cutoff, kernel, representation, public interface,
website work, or general optimization round in this phase.
