# The tables of the corpus, in DuckDB, one statement per line. fuse.txt and refuse.txt read d, e, twice and lk; requests.txt reads obs
# and empty; translate.txt reads xtx_t, which the tests copy to the other databases.
CREATE TABLE d AS SELECT i AS id, CASE WHEN i % 11 = 0 THEN NULL WHEN i % 13 = 0 THEN CAST('NaN' AS DOUBLE) ELSE i / 4.0 END AS x, CASE WHEN i % 7 = 0 THEN NULL ELSE 2.0::DOUBLE - i / 8.0 END AS z, i * 100000 AS y, CASE WHEN i % 9 = 0 THEN NULL ELSE substr('abAc', 1 + i % 4, 1) END AS f, i % 3 AS g, i % 2 = 0 AS b, i % 5 AS "Big" FROM (SELECT CAST(i AS INTEGER) AS i FROM range(1, 61) t(i))
CREATE TABLE e AS SELECT id + 1 AS id, z AS x, x AS z, y, f, g, b, "Big" FROM d
CREATE TABLE twice AS SELECT i AS k, j / 2.0::DOUBLE AS v FROM range(0, 3) a(i), range(0, 4) b(j)
CREATE TABLE lk AS SELECT i AS k, i * 1.5::DOUBLE AS v, i + 0.25::DOUBLE AS w FROM range(0, 2) a(i)
CREATE TYPE mood AS ENUM ('lo', 'mid', 'hi')
CREATE TABLE obs AS SELECT i AS id, (i % 7)::DOUBLE AS y, 3 - i / 5.0::DOUBLE AS y2, i * 0.5::DOUBLE AS x, (i % 4)::DOUBLE AS k, (1 + i % 4)::DOUBLE AS w, (i % 5) - 1.5::DOUBLE AS signed, (i % 4)::DOUBLE AS v1, CASE WHEN i <> 5 THEN (i % 7)::DOUBLE END AS gap, i * 100000 AS int, (['a', 'b', 'c'])[i % 3 + 1] AS f, i % 5 AS g, (['lo', 'mid', 'hi'])[i % 3 + 1]::mood AS en, 9007199254740992 + i % 3 AS big, (i % 3)::DECIMAL(18, 7) AS dec, i % 4 = 1 AS lgl FROM (SELECT CAST(i AS INTEGER) AS i FROM range(30) t(i))
CREATE TABLE empty AS SELECT * FROM obs WHERE id < 0
CREATE TABLE xtx_t AS SELECT CASE WHEN i % 11 <> 0 THEN i % 5 END AS i, CASE WHEN i % 7 <> 0 THEN i / 4.0::DOUBLE END AS x, 0.25::DOUBLE + i / 3.0::DOUBLE AS z, i % 2 = 0 AS b, i / 2.0::DOUBLE AS b2, ([NULL, 'a', 'A', 'it''s', 'q\', 'é'])[i % 6 + 1] AS f, 300 + i % 4 AS f2, i * 1.5::DOUBLE AS "q""x", i / 8.0::DOUBLE AS "order", i / 16.0::DOUBLE AS fl, i % 3 = 0 AS flag FROM (SELECT CAST(i AS INTEGER) AS i FROM range(60) t(i))
