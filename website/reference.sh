#!/usr/bin/env bash
# Convert the Rd files of xtx to Typst reference pages for the website:
# r/man/*.Rd into website/reference/. (website/reference-fit/, the pages of
# xtx.fit, is no longer built or regenerated.) rd2qmd writes plain Typst;
# this adds what a calepin site page needs: the runtime import,
# <website-metadata> with a short sidebar title, and a hidden chunk that
# attaches the package before the examples run.
set -euo pipefail
cd "$(dirname "$0")/.."

# convert <man dir> <out dir> <R code of the hidden setup chunk>
convert() {
    local man=$1 out=$2 setup=$3
    rm -rf "$out"
    rd2qmd convert "$man" -o "$out" -f typ -q
    # pages marked internal (\keyword{internal}: functions exported for
    # xtx.fit, package pages) are documented but not part of the reference
    for rd in "$man"/*.Rd; do
        if grep -q '\\keyword{internal}' "$rd"; then
            rm -f "$out/$(basename "$rd" .Rd).typ"
        fi
    done
    for f in "$out"/*.typ; do
        # sidebar title: the first alias, e.g. "design_matrix"
        alias=$(grep -m1 -o 'aliases: ("[^"]*"' "$f" | sed 's/.*("//; s/"$//')
        {
            printf '#import "/.calepin/calepin.typ" as calepin\n#show: calepin.document\n\n'
            sed -e "s/^#metadata((\$/#metadata((\n  title: \"${alias}\",/" \
                -e "s/^))<rd2qmd>\$/)) <website-metadata>\n\n#calepin.setup(echo: true, eval: true, results: \"verbatim\", warning: false, message: false)\n\n#calepin.chunk(echo: false, results: \"hide\")[\n\`\`\`r\n${setup}\n\`\`\`\n]/" \
                "$f"
        } > "$f.tmp"
        mv "$f.tmp" "$f"
    done
}

convert r/man website/reference 'library(xtx)'
