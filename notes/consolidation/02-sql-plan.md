# One plan for prepared and ordinary SQL

## What there is

An ordinary call describes its design to the core (variables, terms as factors and numeric products).
`moments_scan()` asks for sums by the factors that each pair of terms needs, `xtx_sqlscan_plan()` shares
expressions and grouping sets between them, and `assemble.c` contracts the cells with the contrasts.

A prepared call does none of this. `xtx_rows_sql()` writes out every column of the design, and one aggregate for each
pair of columns. Each aggregate is a `BIGNUM` sum, an `fsum` of the fractions and another of the product errors.

| `X'WX`, one factor and two numerics, 100,000 rows | ordinary | prepared |
|---|---|---|
| 5 levels | 8 ms | 143 ms |
| 20 levels | 7 ms | 2,360 ms |
| 40 levels | 7 ms | 6,528 ms |

One million rows, 12 numeric columns, 4 threads, all 78 products: `sum` 29 ms, `fsum` 76 ms, the prepared aggregate 631 ms.

## Plan

A prepared call is an ordinary scan with several results, over a source with a few more columns.

1. **Row expressions are columns of the source.** `xtx_rows_sql()` becomes `xtx_row_source()`: the staged `SELECT`s
   it writes now, over `s.*`, giving `__xtx_e<j>` for each expression that a result reads, and `__xtx_bad`, which is 1
   where a live expression is not finite. `X b` is the same expression as in an ordinary lazy column (`xtx_sqlpred`),
   with one value per level, and not a sum over dummy columns.
2. **A request is a list of products.** In place of `gram`, `transpose`, `response_gram`, `sum_y` and `diagonal`,
   `xtx_sql_request` has records `{kind, left parts, right parts, weight, response}`, over one description that holds
   the parts of all designs. Kinds: `X'diag(w)Z`, `X'y`, `y'z`, sum. Variables that two designs share are one variable, so
   that they share keys and cells. Each item has its role, its two parts and its *result*.
   `moments_scan()` builds the records of an ordinary call and goes the same way.
3. **Grouped results** have the group as the column that splits every set (`nby`), as grouped column sums have now.
4. **Assembly** stays in `assemble.c`. `X'diag(w)Z` with two designs needs a rectangular target: `gram` takes offsets for
   its rows and columns. A grouped Gram adds the group to the cells, and is assembled for one group after the other.
5. **The outer products over groups** (`then=`) read the grouped tables and multiply them in memory, with the
   arithmetic of in-memory calls. The grouped tables are as large as in an in-memory call.
   Now the database makes one aggregate for each pair of columns.

### Arithmetic

The sums are the database's `SUM`, as for an ordinary call: bound `n u sum|w x y|` and no compensation. A prepared call
then returns what the same function returns when called directly. The tests of cancellation in
`test_sql_accuracy` become checks of this bound. An expression that is not finite stays an error, by `__xtx_bad`. The range
test of products of three factors (`ROLE_RANGE`, then the guarded request) is the ordinary one.

### Deleted

The column expansion, `high_part()`, `product_error()` and the nested aggregates in C. In R and Python, the code that
unpacks p² columns. The C core keeps one path from a design to SQL.

## Order

1. `xtx_sql_request` with records, ordinary calls on top of it, SQL corpus unchanged to the byte.
2. `xtx_row_source()`, grouped and rectangular assembly, and the two hosts.
3. Delete the old path. Time the table above, a logistic step and a clustered score, in both hosts.

## Questions

- `then=` with as many groups as rows brings `n × p` numbers to the client, where the database returned `p × p` before.
  Keep a plain second aggregation in SQL for that case, or accept the same memory as in-memory calls?
- Is plain `SUM` right for prepared calls, or should DuckDB use `fsum` for both kinds of calls (1.2 to 2.7 times the time of
  the aggregation), so that `2⁶⁰, 1, −2⁶⁰` adds to 1 in both backends?
