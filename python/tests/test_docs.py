"""The examples in the docstrings and in the READMEs run."""

import doctest
import inspect
import re
from pathlib import Path

import pytest

import XtX

ROOT = Path(__file__).resolve().parents[2]


def _tests():
    finder = doctest.DocTestFinder()
    for name in [*XtX.__all__, "FormulaicMaterializer"]:
        for t in finder.find(getattr(XtX, name), name, globs={}):
            if t.examples:
                yield t


@pytest.mark.parametrize("test", list(_tests()), ids=lambda t: t.name)
def test_docstring_examples(test):
    if any("duckdb" in e.source for e in test.examples):
        pytest.importorskip("duckdb")
    runner = doctest.DocTestRunner(optionflags=doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE)
    runner.run(test)
    assert runner.failures == 0


@pytest.mark.parametrize("path", ["README.md", "python/README.md"])
def test_readme_blocks(path):
    # the blocks of a README share one namespace, as a reader's session does
    ns = {}
    text = (ROOT / path).read_text()
    for block in re.findall(r"```python\n(.*?)```", text, re.S):
        if "import duckdb" in block:
            pytest.importorskip("duckdb")
        exec(compile(block, path, "exec"), ns)
