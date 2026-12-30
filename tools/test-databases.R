# The tests of remote designs of the installed package on PostgreSQL, MySQL and
# MariaDB: Rscript tools/test-databases.R, with the servers of
# tools/databases.yml (`make databases` starts them, runs this and stops them).
#
# The tests skip a server that they cannot use. Here each server and each
# driver must answer first: exit status 1 when one does not, or a test fails.
Sys.setenv(
    XTX_TEST_R_POSTGRES = 'host = "127.0.0.1", port = 55432L, user = "postgres"',
    XTX_TEST_R_MYSQL = 'host = "127.0.0.1", port = 53306L, user = "root", dbname = "test"',
    XTX_TEST_R_MARIADB = 'host = "127.0.0.1", port = 53307L, user = "root", dbname = "test"'
)
drivers <- c(POSTGRES = "RPostgres::Postgres()", MYSQL = "RMariaDB::MariaDB()", MARIADB = "RMariaDB::MariaDB()")
for (s in names(drivers)) {
    arguments <- Sys.getenv(paste0("XTX_TEST_R_", s))
    con <- eval(str2lang(sprintf("DBI::dbConnect(%s, %s)", drivers[[s]], arguments)))
    cat(s, DBI::dbGetQuery(con, "SELECT version() AS version")$version, "\n")
    DBI::dbDisconnect(con)
}
for (package in c("duckdb", "RSQLite")) loadNamespace(package)
cat("XtX:", find.package("XtX"), "\n")
files <- system.file("tinytest", c("test_dialects.R", "test_sql_corpus.R"), package = "XtX", mustWork = TRUE)
results <- lapply(files, tinytest::run_test_file, verbose = 0)
for (r in results) print(summary(r))
for (r in results) print(r, passes = FALSE)
if (any(vapply(results, tinytest::any_fail, NA))) quit(status = 1L)
