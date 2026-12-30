"""In the repository the golden fixtures must be there: test_golden.py skips
itself without them, which is right only for a standalone checkout of the
Python package."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
REPOSITORY = (ROOT / "r" / "DESCRIPTION").is_file() and (ROOT / "c" / "src").is_dir()


@pytest.mark.skipif(not REPOSITORY, reason="not the repository layout (standalone checkout)")
def test_golden_fixtures_present():
    golden = ROOT / "r" / "inst" / "golden"
    missing = [f for f in ("data.txt", "cases.txt", "results.txt", "scales.csv", "groups.txt", "qr.csv", "gram.csv", "selected.csv",
                           "qr_remote.csv", "qr_remote_data.csv", "plans.txt") if not (golden / f).is_file()]
    assert not missing, f"golden fixtures missing from {golden}: {missing}"
