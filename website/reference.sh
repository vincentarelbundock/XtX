#!/usr/bin/env bash
# Write the reference pages of the website with typst-doc: the Rd files of
# the R package (r/man) into website/reference/r, and the docstrings of the
# Python package (python/src/XtX) into website/reference/python. typst-doc
# writes one Typst file per topic; this adds what a calepin page needs:
# the runtime import and <website-metadata> with a short sidebar title.
# Set TYPST_DOC to use another typst-doc binary.
set -euo pipefail
cd "$(dirname "$0")/.."
TYPST_DOC=${TYPST_DOC:-typst-doc}

# sidebar titles of the pages that gather several methods; the others are
# the name of their function
title_of() {
    case "$1" in
        design_methods) echo "Base R methods" ;;
        XtX.Design) echo "Design" ;;
        XtX.*) echo "${1#XtX.}" ;;
        *) echo "$1" ;;
    esac
}

# convert <inputs> <out dir>
convert() {
    local input=$1 out=$2
    rm -rf "$out"
    "$TYPST_DOC" "$input" -o "$out"
    rm -f "$out/index.typ" "$out/XtX.typ"
    # the methods of a class, on the page of the class, one level down
    for cls in "$out"/XtX.[A-Z]*.typ; do
        [ -e "$cls" ] || continue
        base=$(basename "$cls" .typ)
        case "$base" in *.*.*) continue ;; esac
        methods=$(ls "$out/$base".*.typ 2>/dev/null || true)
        [ -n "$methods" ] || continue
        printf '\n#set heading(offset: 1)\n\n' >> "$cls"
        for m in $methods; do
            cat "$m" >> "$cls"
            printf '\n' >> "$cls"
            rm "$m"
        done
    done
    for f in "$out"/*.typ; do
        name=$(sed -n 's/^#let doc-name = "\(.*\)"$/\1/p' "$f" | head -1)
        {
            printf '#import "/.calepin/calepin.typ" as calepin\n#show: calepin.document\n\n'
            printf '#metadata((title: "%s")) <website-metadata>\n\n' "$(title_of "$name")"
            case "$out" in
                */r) printf '```r\n#| echo: false\nlibrary(XtX)\n```\n\n' ;;
                */python) printf '```python\n#| echo: false\nimport numpy as np\nimport pandas as pd\nimport XtX\n```\n\n' ;;
            esac
            # a cross-reference is a link to the page of its topic: each page
            # is compiled on its own, so labels of other pages do not exist
            # signatures are shown, not run
            sed -e 's/#link(label("\([^"]*\)"))/#link("\1.html")/g' \
                -e '/^#let doc-signature = ```\(r\|python\)$/a #| eval: false' "$f"
        } > "$f.tmp"
        mv "$f.tmp" "$f"
        # - roxygen2 puts a <div> around code, whose end typst-doc prints as text
        # - the lists and code of docstrings that mark_up() marked
        perl -0pi -e '
            s/#context \{\n  if target\(\) == "html" \[#(?:raw\("<\/div>"\)|context \{ if target\(\) == "html" \{ html\.elem\("div", attrs: \(class: "sourceCode[^"]*"\)\) \} \})\]\n\}\n//g;
            s/^( *)XTXITEM /$1- /mg;
            s/XTXCODE([0-9a-f]+)/"```\n" . pack("H*", $1) . "```"/ge;
        ' "$f"
    done
}

# typst-doc joins the lines of a paragraph of a docstring: mark the items of
# lists and the code after `::`, which convert() then writes
mark_up() {
    perl -0pi -e '
        s{::\n\n((?:(?: {8,}[^\n]*)?\n)+)}{
            my $code = $1; $code =~ s/\n+\z/\n/; $code =~ s/^ {8}//mg;
            ":\n\n    XTXCODE" . unpack("H*", $code) . "\n\n"
        }ge;
        1 while s/^(( *)[*-] \S.*)\n\2  (?=[^\s"])/$1 /mg;
        s/^( *)[*-] (?=\S)/\n$1XTXITEM /mg;
    ' "$@"
}

convert r/man website/reference/r
# XtX.FormulaicMaterializer is imported on first use, so typst-doc does not see
# it in __init__.py: give it a copy that imports the class with the others
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/XtX"
cp python/src/XtX/*.py "$tmp/XtX"
perl -pi -e 's/^__all__ = \[$/from ._formulaic import FormulaicMaterializer\n__all__ = [\n    "FormulaicMaterializer",/' "$tmp/XtX/__init__.py"
# typst-doc indexes class bodies without following private base classes.
# Document inherited operations once on Design in the temporary sources.
python3 - "$tmp/XtX/_design.py" <<'PY'
import ast
from pathlib import Path
import sys

path = Path(sys.argv[1])
source = path.read_text()
lines = source.splitlines(keepends=True)
classes = {c.name: c for c in ast.parse(source).body if isinstance(c, ast.ClassDef)}
end = classes["Design"].end_lineno
for method in classes["_LocalMatrix"].body:
    if isinstance(method, ast.FunctionDef) and not method.name.startswith("_") and ast.get_docstring(method):
        start = min([method.lineno] + [d.lineno for d in method.decorator_list])
        lines[end:end] = ["\n", *lines[start - 1:method.end_lineno]]
path.write_text("".join(lines))
PY
mark_up "$tmp"/XtX/*.py
convert "$tmp/XtX" website/reference/python
if grep -rlE 'XTXITEM|XTXCODE' website/reference; then
    echo "a list or code of these docstrings was not converted" >&2
    exit 1
fi
