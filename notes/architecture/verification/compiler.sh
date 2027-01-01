#!/usr/bin/env bash
# bash notes/architecture/verification/compiler.sh [gcc clang ...]
# Single-threaded Linux checks. No host bindings, BLAS or generated copies.
ulimit -c 0
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p .arch/verification
work=$(mktemp -d .arch/verification/compiler.XXXXXX)
trap 'rm -rf -- "$work"' EXIT
src=notes/architecture/verification/arithmetic.c
common=(-std=c11 -Ic/include)
strict=(-ffp-contract=off -DXTX_NO_CONTRACTION=1)

verify() {
    local mode=$1
    shift
    # Standalone compilers may lack a platform linker configuration.
    # Allow the host driver to link both compiler-specific objects.
    "$compiler" "${common[@]}" "$@" -c "$src" -o "$work/driver.o"
    "$compiler" "${common[@]}" "$@" -c c/src/exact.c -o "$work/exact.o"
    "${CC:-$compiler}" "$work/driver.o" "$work/exact.o" -lm -o "$work/check"
    if [[ $mode == ld64 ]]; then
        # Only the local arithmetic changes format. Never pass a binary64
        # long double to the system's extended-precision library routines.
        # No long-double variadic arguments are used by the driver.
        nm -u "$work/check" | awk '$1 == "U" {sub(/@.*/, "", $2); print $2}' > "$work/imports"
        if grep -Ev '^(__libc_start_main|__stack_chk_fail|__printf_chk|__fprintf_chk|printf|fprintf|stderr|exit|memcpy|memset|frexp|ldexp|fma|sqrt|fabs)$' "$work/imports"; then
            echo "Review unexpected binary64 long-double imports before running." >&2
            exit 1
        fi
    fi
    local result
    result=$("$work/check")
    printf '%s\t%s\t%s\t%s\n' "$compiler" "$version" "$mode" "$result"
}

if (( !$# )); then
    for cc in gcc clang; do
        if command -v "$cc" >/dev/null; then set -- "$@" "$cc"; fi
    done
    if (( !$# )); then set -- cc; fi
fi
printf 'compiler\tversion\tmode\tldbl_mant_dig\tflt_eval_method\taccepted\treplayed\n'
for compiler in "$@"; do
    version=$("$compiler" --version | sed -n '1p')
    for flag in -ffast-math -ffinite-math-only; do
        if "$compiler" "${common[@]}" "$flag" -fsyntax-only c/src/exact.c 2>"$work/diagnostic" ||
           ! grep -q 'XtX requires strict floating-point semantics' "$work/diagnostic"; then
            cat "$work/diagnostic" >&2
            echo "$compiler failed to reject $flag with the core guard" >&2
            exit 1
        fi
    done
    echo "$compiler rejected fast math and finite-only math" >&2
    verify debug -O0 "${strict[@]}"
    verify library-fma -O3 "${strict[@]}" -fno-builtin-fma
    verify volatile -O3 -ffp-contract=fast
    if [[ $(uname -m) == x86_64 ]]; then
        if grep -qw fma /proc/cpuinfo; then
            verify hardware-fma -O3 "${strict[@]}" -mfma
        fi
        verify ld64 -O2 "${strict[@]}" -mlong-double-64 -DREQUIRE_LD64
    fi
done
