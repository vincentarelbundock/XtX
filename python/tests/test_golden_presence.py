"""In the repository the fixtures shared with R must be there: the tests that read them skip themselves without them,
which is right only for a standalone checkout of the Python package."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
REPOSITORY = (ROOT / "r" / "DESCRIPTION").is_file() and (ROOT / "c" / "src").is_dir()


@pytest.mark.skipif(not REPOSITORY, reason="not the repository layout (standalone checkout)")
def test_fixtures_present():
    files = {"golden": ("data.txt", "cases.txt", "results.txt", "scales.csv", "qr.csv", "gram.csv", "selected.csv", "qr_remote.csv",
                        "qr_remote_data.csv", "plans.txt", "groups.txt"),
             "remote-golden": ("data.csv", "statements.txt", "products.txt"),
             "sql-corpus": ("data.sql", "requests.txt", "names.txt", "fuse.txt", "refuse.txt", "translate.txt")}
    missing = [f"{d}/{f}" for d, names in files.items() for f in names if not (ROOT / "r" / "inst" / d / f).is_file()]
    assert not missing, f"fixtures missing from {ROOT / 'r' / 'inst'}: {missing}"
