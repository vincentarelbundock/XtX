## Statements of remote designs written by the core (Kata wby8): the
## na.pass conditions and queries, DISTINCT/count queries, the levels query
## and the compression estimate. The text is what the R engine sent before
## the generator wrote it (kept here as sprintf() templates), so that every
## host sends the same bytes; the statements also run, and the request of a
## na.pass design gives the statements the engine sends.
if (!requireNamespace("duckdb", quietly = TRUE) || !requireNamespace("DBI", quietly = TRUE))
    exit_file("duckdb is not installed")
library(XtX)
source("helpers.R")
con <- test_con()
txt <- XtX:::xtx_sql_text
D0 <- list(src = list(holder = list2env(list(con = con))))

## conditions: a factor, a numeric expression, host-evaluated inputs (doubles also tested for NaN)
expect_identical(txt(D0, "var_ok", 1L, "a b", NULL, NULL, logical()), "(s.\"a b\" IS NOT NULL)")
expect_identical(txt(D0, "var_ok", 2L, "l", NULL, NULL, logical()), "(s.l IS NOT NULL)")
expect_identical(txt(D0, "var_ok", 3L, NULL, "x + 1", NULL, logical()), "((x + 1) IS NOT NULL AND NOT isnan(x + 1))")
expect_identical(txt(D0, "var_ok", 3L, NULL, c("p1", "p2", "p1"), NULL, logical()),
                 "((p1) IS NOT NULL AND NOT isnan(p1)) AND ((p2) IS NOT NULL AND NOT isnan(p2))")
expect_identical(txt(D0, "var_ok", 4L, NULL, NULL, c("u", "group", "u", "v"), c(TRUE, FALSE, TRUE, FALSE)),
                 "(s.u IS NOT NULL AND NOT isnan(s.u)) AND (s.\"group\" IS NOT NULL) AND (s.v IS NOT NULL)")
expect_identical(txt(D0, "var_ok", 4L, NULL, NULL, NULL, logical()), "TRUE")
expect_identical(txt(D0, "all_ok", c("a", "TRUE", "b")), "(a) AND (TRUE) AND (b)")
expect_identical(txt(D0, "all_ok", character()), "TRUE")
expect_identical(txt(D0, "filter_ok", c("a", "TRUE", "b", "a")), "(a) AND (b)")
expect_identical(txt(D0, "filter_ok", c("TRUE", "TRUE")), "TRUE")
expect_identical(txt(D0, "filter_ok", character()), "TRUE")

## missing-value queries
expect_identical(txt(D0, "na_flag", "c"), "CASE WHEN COALESCE(c, FALSE) THEN 0 ELSE 1 END")
expect_identical(txt(D0, "na_terms", "SELECT * FROM t", c("c1", "c2")),
                 paste0("SELECT SUM(CASE WHEN COALESCE(c1, FALSE) THEN 0 ELSE 1 END) AS __xtx_bad1, ",
                        "SUM(CASE WHEN COALESCE(c2, FALSE) THEN 0 ELSE 1 END) AS __xtx_bad2 FROM (SELECT * FROM t) AS s"))
expect_identical(txt(D0, "count", "SELECT 1", NULL), "SELECT COUNT(*) AS n FROM (SELECT 1) AS s")
expect_identical(txt(D0, "count", "SELECT 1", "x > 0"), "SELECT COUNT(*) AS n FROM (SELECT 1) AS s WHERE x > 0")
expect_identical(txt(D0, "count_missing", "SELECT 1", "x + 1"),
                 "SELECT COUNT(*) AS n FROM (SELECT 1) AS s WHERE (x + 1) IS NULL OR isnan(x + 1)")

## DISTINCT and the levels
expect_identical(txt(D0, "distinct", "SELECT 1", "TRUE", c("a", "order"), NULL),
                 "SELECT DISTINCT s.a, s.\"order\" FROM (SELECT 1) AS s WHERE TRUE")
expect_identical(txt(D0, "distinct", "SELECT 1", "TRUE", "a", "v"), "SELECT DISTINCT s.a AS v FROM (SELECT 1) AS s WHERE TRUE")
expect_identical(txt(D0, "levels", "SELECT 1", "TRUE", c("s.a", "s.b"), FALSE),
                 "SELECT DISTINCT s.a AS k1, s.b AS k2 FROM ( SELECT 1 ) AS s WHERE TRUE ")
expect_identical(txt(D0, "levels", "SELECT 1", "f", "s.a", TRUE),
                 "SELECT s.a AS k1, COUNT(*) AS n FROM ( SELECT 1 ) AS s WHERE f GROUP BY ALL")
expect_identical(txt(D0, "levels", "SELECT 1", "f", c("s.a", "s.b"), TRUE),
                 paste0("SELECT s.a AS k1, s.b AS k2, hex(create_sort_key(s.a, 'ASC NULLS LAST', s.b, 'ASC NULLS LAST')) AS tuple, ",
                        "COUNT(*) AS n FROM ( SELECT 1 ) AS s WHERE f GROUP BY ALL"))
expect_identical(txt(D0, "tuple", c("s.a", "s.b")), "hex(create_sort_key(s.a, 'ASC NULLS LAST', s.b, 'ASC NULLS LAST'))")

## the compression estimate and the weighted pass
expect_identical(txt(D0, "est_sample", "SELECT 1", NULL, 100, c("x", "y z"), "TRUE"),
                 paste0("SELECT COUNT(*) AS n, approx_count_distinct(s.x) AS d1, approx_count_distinct(s.\"y z\") AS d2 ",
                        "FROM (SELECT 1) AS s TABLESAMPLE 10000 ROWS WHERE TRUE"))
expect_identical(txt(D0, "est_sample", "SELECT 1", "tbl", 2e6, "x", "f"),
                 "SELECT COUNT(*) AS n, approx_count_distinct(s.x) AS d1 FROM tbl AS s TABLESAMPLE 0.1% (system) WHERE f")
expect_identical(txt(D0, "est_patterns", "SELECT 1", "TRUE", c("x", "g"), c("z + 1")),
                 "SELECT COUNT(*) AS n, approx_count_distinct(hash(s.x, s.g, (z + 1))) AS est FROM (SELECT 1) AS s WHERE TRUE")
expect_identical(txt(D0, "est_patterns", "SELECT 1", "TRUE", character(), "z"),
                 "SELECT COUNT(*) AS n, approx_count_distinct(hash((z))) AS est FROM (SELECT 1) AS s WHERE TRUE")
expect_identical(txt(D0, "within", "BASE", c("__xtx_c1", "k")),
                 paste0("WITH b AS (BASE), p AS (SELECT __xtx_c1, k, SUM(__xtx_w * __xtx_y1) / SUM(__xtx_w) AS __xtx_m FROM b GROUP BY ALL) ",
                        "SELECT b.__xtx_c1, b.k, SUM(b.__xtx_w * pow(b.__xtx_y1 - p.__xtx_m, 2)) AS __xtx_within FROM b JOIN p ",
                        "ON b.__xtx_c1 IS NOT DISTINCT FROM p.__xtx_c1 AND b.k IS NOT DISTINCT FROM p.k WHERE b.__xtx_w <> 0 GROUP BY ALL"))
expect_identical(txt(D0, "within", "BASE", character()),
                 paste0("WITH b AS (BASE), p AS (SELECT SUM(__xtx_w * __xtx_y1) / SUM(__xtx_w) AS __xtx_m FROM b) ",
                        "SELECT SUM(b.__xtx_w * pow(b.__xtx_y1 - p.__xtx_m, 2)) AS __xtx_within FROM b JOIN p ON TRUE WHERE b.__xtx_w <> 0"))

## on a design: the statements run, and the na.pass request leaves out the terms with a missing value
set.seed(1)
n <- 200
dd <- data.frame(y = rnorm(n), x = rnorm(n), z = rnorm(n), f = sample(c("a", "b", "c"), n, TRUE),
                 g = sample(c("u", "v"), n, TRUE), stringsAsFactors = FALSE)
dd$x[c(3, 50)] <- NA
dd$f[7] <- NA
DBI::dbWriteTable(con, "d", dd)
spec <- design_matrix(~ x + z + f + g, dd[-c(3, 7, 50), ])
Dp <- design_matrix(spec, con, table = "d")
expect_identical(Dp$na, "pass")
bad <- XtX:::xtx_sql_na_parts(Dp)
expect_true(any(bad) && !all(bad))
expect_identical(Dp$n, as.numeric(n))
expect_identical(XtX:::xtx_remote_filter(Dp), "TRUE")
ys <- "s.y"
q <- list(ys = ys, gram = TRUE, bad = bad)
want <- XtX:::xtx_sql_moments(Dp, ys, sql_only = TRUE)
expect_identical(XtX:::xtx_sql_request(Dp, "moments", q)$sql, want)
## (without the exclusion the request has more sums)
expect_false(identical(XtX:::xtx_sql_request(Dp, "moments", list(ys = ys, gram = TRUE))$sql, want))
## the products are those of the dense computation (NA where it has NA)
M <- design_matrix(spec, dd)
expect_identical(is.na(crossprod(Dp)), is.na(crossprod(M)))
expect_equal(colSums(Dp)[!is.na(colSums(M))], colSums(M)[!is.na(colSums(M))])

## na.omit: the filter is the conditions of the variables, the same statement as before
Do <- design_matrix(y ~ x + f, con, table = "d")
expect_identical(Do$n, as.numeric(sum(complete.cases(dd[c("y", "x", "f")]))))
expect_identical(XtX:::xtx_remote_distinct(Do, "g")[[1L]][order(XtX:::xtx_remote_distinct(Do, "g")[[1L]])], c("u", "v"))
est <- XtX:::xtx_compress_estimate(Do, c("f", "g"), Do$n)
expect_equal(unname(est[["rows"]]), Do$n)
expect_true(est[["est"]] >= 1 && est[["est"]] <= 12)
est <- XtX:::xtx_compress_estimate(Do, "z", Do$n)
expect_true(is.finite(est[["est"]]) || is.infinite(est[["est"]]))
test_con_done(con)
