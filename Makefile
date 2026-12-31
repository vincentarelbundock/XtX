.PHONY: sync sync-check fuzz-plan plan-oracle hooks install test py-install py-test databases databases-up databases-down test-databases py-test-databases bench-py bench-py-quick install-fit reference website serve bench bench-ols bench-quick

# The C core is edited in c/ only: r/src/core and python/src/XtX/core are
# copies (committed, so that each package builds from its own directory).
CORE_FILES = c/include/xtx_core.h c/include/xtx_accelerate.h c/include/xtx_sbuf.h c/src/tiles.c c/src/cells.c c/src/structured.c c/src/gsum.c c/src/contract.c c/src/rows.c c/src/groups.c c/src/keys.c c/src/chol.c c/src/assemble.c c/src/sql.c c/src/sqltext.c c/src/dialect.c c/src/fuse.c c/src/plan.c
CORE_COPIES = r/src/core python/src/XtX/core

sync: ## Copy the files of the C core (c/) that changed into the R and Python packages
	@# (an equal copy keeps its date: make and ninja compile again only what a change touches)
	@set -e; for d in $(CORE_COPIES); do mkdir -p $$d; for f in $(CORE_FILES); do \
	  to=$$d/$$(basename $$f); cmp -s $$f $$to || { cp $$f $$to; echo "$$f -> $$d"; }; \
	done; done

sync-check: ## Fail if a copy of the C core differs from c/
	@for d in $(CORE_COPIES); do for f in $(CORE_FILES); do \
	  cmp -s $$f $$d/$$(basename $$f) || { echo "$$d/$$(basename $$f) differs from $$f: run make sync"; exit 1; }; \
	done; done
	@# MSVC's OpenMP 2.0 (the Windows wheel) rejects a declaration in an omp for's init (C3015)
	@! grep -n -A3 'pragma omp .*for' $(CORE_FILES) | grep -E '^[^ ]+-[0-9]+-[[:space:]]*for \([A-Za-z_]+ [A-Za-z_]+ =' \
	  || { echo "declare the loop variable of each omp for before the loop (MSVC OpenMP 2.0)"; exit 1; }

# About a minute; FUZZ_GRAPHS=100000 for less.
FUZZ_GRAPHS ?= 5000000
FUZZ_PLAN = $(or $(TMPDIR),/tmp)/xtx-fuzz-plan

fuzz-plan: ## Random graphs for the planner of design_fuse(), with ASan and UBSan
	$(CC) -g -O1 -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all -Ic/include tools/fuzz-plan.c c/src/plan.c -o $(FUZZ_PLAN)
	ASAN_OPTIONS=detect_leaks=0 $(FUZZ_PLAN) $(FUZZ_GRAPHS)

# Evaluate small valid graphs twice, with the R and NumPy shape rules.
ORACLE_GRAPHS ?= 1000000
ORACLE_SEED ?= 7

plan-oracle: ## Check numeric values, types and shapes against eager graph evaluation
	@set -eu; d=$$(mktemp -d); trap 'rm -f "$$d/plan.o" "$$d/oracle"; rmdir "$$d"' EXIT; \
	  $(CC) -std=c99 -O2 -Wall -Wextra -Ic/include -c c/src/plan.c -o "$$d/plan.o"; \
	  $(CXX) -std=c++17 -O2 -Wall -Wextra -Ic/include tools/plan-oracle.cpp "$$d/plan.o" -o "$$d/oracle"; \
	  "$$d/oracle" $(ORACLE_GRAPHS) $(ORACLE_SEED)

hooks: ## Use tools/hooks as git hooks (core.hooksPath; shared by all worktrees of the repo)
	git config core.hooksPath tools/hooks

install: sync ## Install the R package
	R CMD INSTALL r

test: install ## Run the R tests (tinytest), in parallel workers (XTX_TESTS=full for the full tier)
	Rscript tools/test-r.R

# The Python package, in a virtual environment of its own (python/.venv,
# made with uv): editable, so that python/src is what runs. The site's
# Python chunks run with this interpreter too (CALEPIN_PYTHON).
PYTHON ?= python/.venv/bin/python

py-install: sync ## Install the Python package (editable) into python/.venv
	test -x $(PYTHON) || uv venv python/.venv
	uv pip install --python $(PYTHON) meson-python meson ninja numpy scipy pandas formulaic pytest pytest-xdist polars pyarrow "dask[dataframe]" sqlframe "duckdb>=2" sqlalchemy "psycopg[binary]" pymysql cryptography "pyfixest>=0.70"
	uv pip install --python $(PYTHON) --no-build-isolation -e python

py-test: sync-check ## Run the Python tests in parallel workers (after checking the copies of the C core)
	$(PYTHON) -m pytest -n auto python/tests

# The tests of remote designs on PostgreSQL, MySQL and MariaDB, in containers
# (docker compose) whose images are those of CI, which uses the same targets.
# R needs RPostgres, RMariaDB and RSQLite. A driver or a server that is
# missing is an error. databases-up keeps the servers, to run the tests often.
SERVERS = docker compose -f tools/databases.yml

databases: install ## Start the database servers, run the tests of both packages on them, and remove them
	@# (one language after the other, also with make -j: the tests of both use tables of the same names)
	$(MAKE) databases-up; status=$$?; \
	if [ $$status -eq 0 ]; then for t in test-databases py-test-databases; do $(MAKE) $$t || status=1; done; fi; \
	$(MAKE) databases-down; exit $$status

databases-up: ## Start PostgreSQL, MySQL and MariaDB, and wait until they answer
	$(SERVERS) up --detach --wait

databases-down: ## Remove the database servers and their data
	$(SERVERS) down --volumes

test-databases: ## Run the R tests of the databases (after databases-up)
	Rscript tools/test-databases.R

py-test-databases: ## Run the Python tests of the databases (after databases-up)
	$(PYTHON) -c "import duckdb, psycopg, pymysql, sqlalchemy"  # (else some tests would be skipped)
	XTX_TEST_POSTGRES="host=127.0.0.1 port=55432 user=postgres" \
	XTX_TEST_MYSQL=mysql+pymysql://root@127.0.0.1:53306/test \
	XTX_TEST_MARIADB=mysql+pymysql://root@127.0.0.1:53307/test \
	$(PYTHON) -m pytest -ra $(addprefix python/tests/test_,golden_presence.py dialects.py sql_corpus.py sql_semantics.py source_identity.py)

# The website covers XtX only. The xtx.fit pages (website/fit,
# website/reference-fit, website/recipes/bootstrap.typ) stay in the sources
# but are excluded from the build (calepin.toml), and their benchmarks
# (lm, glm, fixed_effects, bootstrap, bench/ols) run only when named, with
# xtx.fit installed: make install-fit bench B=lm.
XTX_FIT_DIR ?= ../xtx.fit

install-fit: ## Install xtx.fit from XTX_FIT_DIR (after xtx)
	R CMD INSTALL $(XTX_FIT_DIR)

reference: ## Reference pages with typst-doc: r/man into website/reference/r, python/src/XtX into website/reference/python
	./website/reference.sh

# Benchmarks never run when the site builds: the pages read saved results.
# BENCH_SIZE=full (default) saves the published results; BENCH_SIZE=quick
# runs small grids and saves them in $BENCH_OUT/website and $BENCH_OUT/ols
# (default BENCH_OUT: $TMPDIR/xtx-bench-quick), never over the
# published ones. The fixed-effects data cache is outside the repository too
# (FE_BENCH_CACHE, see website/benchmarks/fixed_effects.R).
BENCH_SIZE ?= full

bench: install ## Run website benchmarks (all, or B="crossprod qr"; BENCH_SIZE=quick|full)
	BENCH_SIZE=$(BENCH_SIZE) Rscript website/benchmarks/run.R $(B)

bench-ols: install ## Run the least squares comparison (fresh process per method; BENCH_SIZE=quick|full)
	BENCH_SIZE=$(BENCH_SIZE) ./bench/ols/run.sh

bench-quick: install ## Quick check of every published benchmark; results outside the repository
	BENCH_SIZE=quick Rscript website/benchmarks/run.R $(B)

bench-py: py-install ## Run the Python benchmarks (all, or B=operations; BENCH_SIZE=quick|full)
	BENCH_SIZE=$(BENCH_SIZE) $(PYTHON) website/benchmarks/python/run.py $(B)

bench-py-quick: py-install ## Quick check of the Python benchmarks; results outside the repository
	BENCH_SIZE=quick $(PYTHON) website/benchmarks/python/run.py $(B)

# DUCKDB_R_HOME: duckdb's own default folder, named explicitly so that it
# does not print a notice about it (with its path) in the output of the pages.
# GitHub Pages serves docs/ on main: the built site is committed there
# (.nojekyll: files and folders that start with an underscore are served).
website: install py-install reference ## Build the site into docs/ (GitHub Pages)
	CALEPIN_PYTHON=$(abspath $(PYTHON)) DUCKDB_R_HOME=$$HOME/.duckdb calepin compile website docs
	touch docs/.nojekyll
	mkdir -p docs/python && cp website/redirects/formulaic.html docs/python/ # (an address that is in public posts)

serve: ## Serve the built site
	calepin serve docs --open
