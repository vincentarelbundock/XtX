"""Compare the maintained source of PR 41. Python 3.11+, standard library only.

Usage: python3 inventory.py --repo /path/to/XtX --after /path/to/archive [--trimmed /path]
Paths point to repository roots. No checkout, diff drivers, build or test execution.
"""
import argparse
import csv
import io
import re
import subprocess
import sys
import tokenize
from collections import Counter, defaultdict
from pathlib import Path

DIRS = ("c/src", "c/include", "r/src", "r/R", "r/inst/include", "python/src/XtX")
SOURCE = re.compile(r"[^/]+\.(?:[ch]|R|py)$")
METRICS = ("loc", "branches", "loops", "short_circuit", "literals", "decline_mentions", "clone_lines")
WINDOW = 5
# Keep strings verbatim for clone identity but ignore contents for branch and literal counts.
QUOTED = r"""'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*" """
C = re.compile(r"/\*.*?\*/|//[^\n]*|" + QUOTED.rstrip(), re.S)
R = re.compile(r"#[^\n]*|`[^`]*`|" + QUOTED.rstrip(), re.S)
TOKENS = re.compile(r"\b(?:0[xX][\da-fA-F]+|(?:\d+\.?\d*|\.\d+)(?:[Ee][+\-]?\d+)?)[LUFluf]*\b|[A-Za-z_]\w*|&&|\|\||\?")
NUM = re.compile(r"^(?:[0-9]|\.[0-9])")


def load(repo, ref=None):
    if ref:
        def git(*args):
            return subprocess.check_output(["git", "-C", str(repo), *args])
        paths = git("ls-tree", "-r", "--name-only", ref, "--", *DIRS).decode().splitlines()
        paths = sorted(p for p in paths if str(Path(p).parent) in DIRS and SOURCE.fullmatch(Path(p).name))
        data = subprocess.check_output(["git", "-C", str(repo), "cat-file", "--batch"],
                                       input="".join(f"{ref}:{p}\n" for p in paths).encode())
        stream = io.BytesIO(data)
        files = {}
        for p in paths:
            size = int(stream.readline().split()[-1])
            files[p] = stream.read(size).decode()
            assert stream.read(1) == b"\n"
        return files
    for d in ("c/src", "r/R", "python/src/XtX"):
        if not (repo / d).is_dir():
            raise ValueError(f"{repo} missing {d}")
    return {str(p.relative_to(repo)): p.read_text() for d in DIRS for p in sorted((repo/d).glob("*"))
            if SOURCE.fullmatch(p.name) and p.is_file()}


def parse(path, source):
    stats = Counter(loc=len(source.splitlines()))
    literals = Counter()
    lines = defaultdict(list)
    if path.endswith(".py"):
        tokens = []
        skip = {tokenize.INDENT, tokenize.DEDENT, tokenize.NL, tokenize.NEWLINE, tokenize.COMMENT, tokenize.ENDMARKER}
        for item in tokenize.generate_tokens(io.StringIO(source).readline):
            if item.type in skip:
                continue
            lines[item.start[0]].append(item.string)
            if item.type in (tokenize.NAME, tokenize.NUMBER):
                tokens.append(item.string)
    else:
        c = path.endswith((".c", ".h"))
        def replace(match):
            raw = match[0]
            string = raw[0] in "'\"`"
            return (raw if string else " " + "\n"*raw.count("\n"))
        stripped = (C if c else R).sub(replace, source)
        for i, line in enumerate(stripped.splitlines(), 1):
            if line.strip():
                lines[i].append(line.strip())
        stripped = (C if c else R).sub(" ", stripped)
        if c:
            stripped = re.sub(r"^\s*#\s*(?:if|elif|ifdef|ifndef)\b.*$", "", stripped, flags=re.M)
        tokens = TOKENS.findall(stripped)
    for t in tokens:
        if t in ("if", "elif", "case", "?", "switch"):
            stats["branches"] += int(t != "switch" or path.endswith(".R"))
        if t in ("while", "for", "repeat"):
            stats["loops"] += 1
        if t in ("and", "or", "&&", "||"):
            stats["short_circuit"] += 1
        if t == "XTX_ROW_DECLINED":
            stats["decline_mentions"] += 1
        if NUM.match(t) and not re.fullmatch(r"[012](?:\.0*)?[LUFluf]*", t):
            stats["literals"] += 1
            literals[t] += 1
    return stats, [(i, " ".join(s)) for i, s in lines.items()], literals


def measure(files):
    stats = {}
    seen, clones, literals = {}, {}, {}
    for p in sorted(files):
        stats[p], lines, literals[p] = parse(p, files[p])
        marked = set()
        lang = "R" if p.endswith(".R") else "py" if p.endswith(".py") else "c"
        for i in range(len(lines)-WINDOW+1):
            w = lines[i:i+WINDOW]
            key = (lang, tuple(line for _, line in w))
            if sum(map(len, key[1])) < 90:
                continue
            if key in seen:
                marked.update(n for n, _ in w)
                clones[key] = (seen[key], (p, w[0][0]))
            else:
                seen[key] = (p, w[0][0])
        stats[p]["clone_lines"] = len(marked)
    return stats, clones, literals


def totals(stats):
    sums = defaultdict(Counter)
    for p, row in stats.items():
        sums[p.split("/")[0]].update(row)
        sums["total"].update(row)
    return sums


def delta(old, new):
    return [new[k] - old[k] for k in METRICS]


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--repo", type=Path, default=Path("."))
    a.add_argument("--main", default="4f94fb5e668f7cc51340744b0f04467160524bee")
    a.add_argument("--head", default="65af05245d443a01e54d69da507a13f374384803")
    a.add_argument("--after", type=Path, required=True)
    a.add_argument("--trimmed", type=Path)
    args = a.parse_args()
    versions = [("main", args.repo, args.main), ("head", args.repo, args.head), ("after", args.after, None)]
    if args.trimmed:
        versions.append(("trimmed", args.trimmed, None))
    out = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    out.writerow(["version", "scope", *METRICS])
    previous = None
    for label, root, ref in versions:
        files = load(root, ref)
        stats, clones, literals = measure(files)
        total = totals(stats)
        for area in ("c", "python", "r", "total"):
            out.writerow([label, area, *delta(Counter(), total[area])])
        if previous is not None:
            last, base, old, oldclones, oldlit = previous
            name = f"{last}->{label}"
            for area in ("c", "python", "r", "total"):
                out.writerow([name, area, *delta(totals(old)[area], total[area])])
            if label != "head":
                for p in sorted(set(files) | set(base)):
                    if files.get(p) == base.get(p):
                        continue
                    row = delta(old.get(p, Counter()), stats.get(p, Counter()))
                    out.writerow([name, p, *row])
                    diff = literals.get(p, Counter()).copy()
                    diff.subtract(oldlit.get(p, Counter()))
                    print(name, p, "literal changes", {k:v for k,v in diff.items() if v}, file=sys.stderr)
                for key in sorted(clones.keys() - oldclones.keys()):
                    print(name, "new duplicate", clones[key], key[1][0][:90], file=sys.stderr)
        previous = label, files, stats, clones, literals


if __name__ == "__main__":
    main()
