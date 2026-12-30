"""XtX.options(): the settings of the package, under the names of the R options without `xtx.` (xtx#nzb8)."""

import math
import re
from pathlib import Path

import pytest

import XtX
from XtX import _options

ROOT = Path(__file__).resolve().parents[2]
REPOSITORY = (ROOT / "r" / "DESCRIPTION").is_file() and (ROOT / "c" / "src").is_dir()
NAMES = ["threads", "remote_compress_max"]
THREADS = "number of threads"


@pytest.fixture(autouse=True)
def defaults():
    """Every test starts from the defaults, and leaves the options as it found them."""
    state = dict(_options._STATE)
    XtX.options(**dict.fromkeys(NAMES))
    yield
    _options._STATE.update(state)


def test_defaults_and_names():
    m = _options._max_threads()
    cur = XtX.options()
    assert list(cur) == NAMES
    assert cur == {"threads": max(1, math.ceil(m / 2)), "remote_compress_max": 1e6}
    assert type(cur["threads"]) is int
    cur["threads"] = 0  # (a copy: the options do not change)
    assert XtX.options()["threads"] == max(1, math.ceil(m / 2))


def test_set_returns_the_previous_values():
    before = XtX.options()
    old = XtX.options(remote_compress_max=7, threads=1)
    assert old == {"remote_compress_max": 1e6, "threads": before["threads"]}
    assert list(old) == ["remote_compress_max", "threads"]  # (the names given, in their order)
    assert XtX.options() == {**before, "threads": 1, "remote_compress_max": 7}
    assert XtX.options(**old) == {"remote_compress_max": 7, "threads": 1}
    assert XtX.options() == before
    # None is the default of the option, as options(xtx.threads = NULL) in R
    XtX.options(threads=1, remote_compress_max=5)
    assert XtX.options(**dict.fromkeys(NAMES)) == {"threads": 1, "remote_compress_max": 5}
    assert XtX.options() == before and _options._STATE["threads"] is None


def test_threads(monkeypatch):
    # the rule of R's xtx_resolve_threads(): a count (capped), 0 for all, a fraction of them rounded up
    monkeypatch.delenv("OMP_THREAD_LIMIT", raising=False)
    m = _options._max_threads()
    for n, expected in ((1, 1), (0, m), (0.5, max(1, math.ceil(m / 2))), (0.25, max(1, math.ceil(m / 4))),
                        (1e-9, 1), (2.0, min(2, m)), (m + 5, m), (10**400, m)):
        XtX.options(threads=n)
        assert XtX.options()["threads"] == expected == _options.n_threads(), n
    for bad in (-1, 1.5, True, "2", [1], float("nan"), float("inf"), -0.5):
        with pytest.raises(ValueError, match=THREADS):
            XtX.options(threads=bad)
    assert XtX.options()["threads"] == m  # (the last valid value)
    # the available threads are capped by OMP_THREAD_LIMIT
    monkeypatch.setenv("OMP_THREAD_LIMIT", "1")
    assert XtX.options()["threads"] == 1
    XtX.options(threads=0)
    assert XtX.options()["threads"] == 1


def test_values():
    for ok in (0, 5, 2.5, math.inf):
        XtX.options(remote_compress_max=ok)
        assert XtX.options()["remote_compress_max"] == ok
    for bad in (-1, float("nan"), "5", True):
        with pytest.raises(ValueError, match="remote_compress_max"):
            XtX.options(remote_compress_max=bad)


def test_errors_change_nothing():
    before = XtX.options()
    with pytest.raises(ValueError):
        XtX.options(threads=1, remote_compress_max=-1)
    with pytest.raises(TypeError, match="unknown option 'thread'.*remote_compress_max"):
        XtX.options(threads=1, thread=2)
    with pytest.raises(TypeError):
        XtX.options({"threads": 1})
    assert XtX.options() == before


def test_the_functions_it_replaces_are_gone():
    assert not hasattr(XtX, "threads") and "threads" not in XtX.__all__ and "options" in XtX.__all__


@pytest.mark.skipif(not REPOSITORY, reason="not the repository layout (standalone checkout)")
def test_names_and_defaults_are_those_of_r():
    # each option is the R option `xtx.<name>`: listed in the section Options of ?XtX, and read by the R code
    # with the same default (written as R writes it; None: no default in getOption(), the option is unset)
    listed = re.findall(r"^#' \* `xtx\.([a-z_]+)` \(", (ROOT / "r" / "R" / "xtx-package.R").read_text(), re.M)
    assert set(NAMES) <= set(listed) and len(listed) == len(set(listed))
    code = "\n".join(re.sub(r"^\s*#.*$", "", p.read_text(), flags=re.M) for p in sorted((ROOT / "r" / "R").glob("*.R")))
    as_r = {None: None, 1e6: "the$compress_max"}
    for name in NAMES:
        found = set(re.findall(r'getOption\("xtx\.%s"(?:,\s*([^()]+))?\)' % name, code))
        assert found == {as_r[_options._DEFAULTS[name]] or ""}, name


def test_core_table_cap():
    from XtX import _core

    assert _core.TABLE_CAP == 2**23
