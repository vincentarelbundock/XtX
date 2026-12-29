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
    done
}

convert r/man website/reference/r
# XtX.FormulaicMaterializer is imported on first use, so typst-doc does not see
# it in __init__.py: give it a copy that imports the class with the others
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/XtX"
cp python/src/XtX/*.py "$tmp/XtX"
perl -pi -e 's/^__all__ = \[$/from ._formulaic import FormulaicMaterializer\n__all__ = [\n    "FormulaicMaterializer",/' "$tmp/XtX/__init__.py"
convert "$tmp/XtX" website/reference/python
