"""Run at the root. Count physical source lines and flag symbols for review."""
from collections import Counter
from pathlib import Path
import re
from subprocess import check_output


def git(*args):
    return check_output(["git", *args], text=True)


def count(ref):
    paths = git("ls-tree", "-r", "--name-only", ref).splitlines()
    counts = Counter()
    for path in paths:
        if re.fullmatch(r"(?:c/(?:src|include)|r/(?:R|src|inst/include)|python/src/XtX)/[^/]+\.(?:[ch]|py|R)", path):
            counts[path.split("/")[0]] += len(git("show", f"{ref}:{path}").splitlines())
    print(ref, dict(counts), "total", sum(counts.values()))


def text(pattern):
    return "\n".join(p.read_text() for p in Path(".").glob(pattern))


def classify(names, code, tests):
    test_only, neither = [], []
    for name in sorted(names):
        key = r"\b" + name + r"\b"
        if not re.search(key, code):
            (test_only if re.search(key, tests) else neither).append(name)
    print(len(names), "entries. Only tests", test_only, "inspect", neither)


if __name__ == "__main__":
    for ref in ("4f94fb5e", "831b667e", "77166d73", "HEAD"):
        count(ref)
    c = text("c/src/*.c")
    adapters = text("r/src/*.c") + text("python/src/XtX/_core.c")
    # Pointers in method tables count. Macros, generated name lookups
    # and callbacks still require manual inspection.
    decl = re.compile(r"^(?:\w+[\t ]+)+\**(xtx_\w+)\s*\([^;{}]*\)\s*\{", re.M)
    body = re.sub(r"/\*.*?\*/|//[^\n]*", "", c + adapters, flags=re.S)
    names = set(decl.findall(body))
    tokens = Counter(re.findall(r"\bxtx_\w+\b", body))
    print(len(names), "C definitions. Single occurrence", sorted(n for n in names if tokens[n] < 2))
    print("R calls")
    calls = re.findall(r'\{"(xtx_\w+)",\s*\(DL_FUNC\)', Path("r/src/init.c").read_text())
    classify(["C_"+n for n in calls], text("r/R/*.R"), text("r/inst/tinytest/*.R"))
    print("Python methods")
    methods = re.findall(r'\{\s*"(\w+)"\s*,\s*(?:\(PyCFunction\)\s*)?\w+\s*,\s*METH_', adapters)
    classify(methods, text("python/src/XtX/*.py"), text("python/tests/*.py"))
    for pattern in ("r/inst/tinytest/*.R", "python/tests/*.py", "website/**/*.typ"):
        files = [p for p in Path(".").glob(pattern) if "reference" not in p.parts and "design_fuse" in p.read_text()]
        print(pattern, "files mentioning design_fuse", len(files))
