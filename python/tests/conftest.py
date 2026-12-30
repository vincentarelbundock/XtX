"""What all the tests share. (pytest reads this file before it starts the workers of pytest-xdist: importing XtX here
compiles an editable install once, and not in each of them.)"""

import importlib
import os

import pytest

# The workers share the processors: with all the threads in each, the BLAS spends most of the time waiting. Two at least,
# which test_blas_threads.py needs. (NumPy and Polars read these when they are imported.)
if "PYTEST_XDIST_WORKER_COUNT" in os.environ:
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    threads = str(max(2, cpus // int(os.environ["PYTEST_XDIST_WORKER_COUNT"])))
    for name in ("OPENBLAS_NUM_THREADS", "POLARS_MAX_THREADS"):
        os.environ.setdefault(name, threads)

from XtX import _remote  # noqa: E402

_remote._LOG_SQL = True  # (the remote designs keep the statements that they send: D._log)

# A server that the environment names must be tested: without its driver, its tests fail, and are not skipped. Any other
# package that is missing skips the tests that use it, as in an ordinary run.
DRIVERS = {"POSTGRES": "psycopg", "MYSQL": "sqlalchemy", "MARIADB": "sqlalchemy", "TRINO": "trino", "SPARK": "pyspark"}
NEEDED = {driver for server, driver in DRIVERS.items() if f"XTX_TEST_{server}" in os.environ}
_importorskip = pytest.importorskip


def importorskip(modname, *args, **kwargs):
    if modname.split(".")[0] in NEEDED:
        importlib.import_module(modname)
    return _importorskip(modname, *args, **kwargs)


pytest.importorskip = importorskip
