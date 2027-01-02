#!/usr/bin/env bash
# From the repository root on Linux: bash notes/architecture/verification/gsl.sh REV NAME
# Use pkg-config gsl, or set GSL_PREFIX to the install prefix (dev prefix on Nix).
# Only XtX's GEMM and SYRK change. R, SciPy and all other operations keep their BLAS.
ulimit -c 0
set -euo pipefail
if [[ -n ${GSL_PREFIX:-} && ! -f $GSL_PREFIX/lib/pkgconfig/gsl.pc ]]; then
    inc=$GSL_PREFIX/include
    lib=$GSL_PREFIX/lib
else
    if [[ -n ${GSL_PREFIX:-} ]]; then
        export PKG_CONFIG_PATH="$GSL_PREFIX/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
    fi
    inc=$(pkg-config --variable=includedir gsl)
    lib=$(pkg-config --variable=libdir gsl)
fi
gsl_header=$(realpath -e "$inc/gsl/gsl_cblas.h")
gsl_library=$(realpath -e "$lib/libgslcblas.so")

patch_gsl_adapters() {
    [[ $PWD == "$root/src" ]] || exit 2
    sha256sum "$gsl_header" "$gsl_library" > "$root/gsl.sha256"
    python -S - "$gsl_header" "$gsl_library" <<'PY'
import json
from pathlib import Path
import re
import sys

# Resolve through the specific GSL handle, avoiding interposition by the
# host's already-loaded BLAS. Take both function types from the GSL header.
header, library = map(json.dumps, sys.argv[1:])
common = f'#include {header}\nstatic const char gsl_so[] = {library};\n' + r'''
#include <pthread.h>
static pthread_once_t gsl_once = PTHREAD_ONCE_INIT;
static __typeof__(&cblas_dgemm) gsl_gemm;
static __typeof__(&cblas_dsyrk) gsl_syrk;

static void gsl_init(void)
{
    void *handle = dlopen(gsl_so, RTLD_NOW | RTLD_LOCAL);
    if (handle) {
        gsl_gemm = (__typeof__(gsl_gemm))dlsym(handle, "cblas_dgemm");
        gsl_syrk = (__typeof__(gsl_syrk))dlsym(handle, "cblas_dsyrk");
    }
}

static enum CBLAS_TRANSPOSE gsl_trans(const char *flag)
{
    if (*flag == 'N') return CblasNoTrans;
    if (*flag != 'T' && *flag != 'C') xtx_error("Unrecognized transpose flag");
    return CblasTrans;
}
'''
calls = {
    "dgemm": """gsl_gemm(CblasColMajor, gsl_trans(transa), gsl_trans(transb), m, n, k,
             alpha, A, lda, B, ldb, beta, C, ldc);""",
    "dsyrk": """if (*uplo != 'U' && *uplo != 'L') xtx_error("Unrecognized triangle");
    gsl_syrk(CblasColMajor, *uplo == 'U' ? CblasUpper : CblasLower, gsl_trans(trans),
             n, k, alpha, A, lda, beta, C, ldc);""",
}
for host, filename in (("R", "r/src/host.c"), ("Python", "python/src/XtX/_core.c")):
    path = Path(filename)
    path.resolve().relative_to(Path.cwd())
    source = path.read_text()
    for op, call in calls.items():
        pattern = r'(void xtx_' + op + r'\([^{}]*\)\n\{)\n[^{}]*\n\}'
        body = f'''
    pthread_once(&gsl_once, gsl_init);
    if (!gsl_gemm || !gsl_syrk) xtx_error("Could not load GSL CBLAS from %s", gsl_so);
    {call}
    static int reported;
    if (!__atomic_exchange_n(&reported, 1, __ATOMIC_RELAXED))
        fprintf(stderr, "XtX {host} cblas_{op} via %s\\n", gsl_so);
}}'''
        source, count = re.subn(pattern, lambda m: m[1] + body, source)
        if count != 1:
            raise SystemExit(f"Unexpected {op} adapter in {path}")
    path.write_text(source.replace("void xtx_dgemm(", common + "\nvoid xtx_dgemm(", 1))
PY
}

# Reuse the normal archive, provenance and install steps, inserting the adapter
# after sync-check and before the source hashes. The builder enters the archive.
builder=notes/architecture/study/build.sh
[[ $(grep -cx 'make sync-check' "$builder") == 1 ]] || exit 2
source <(sed '/^make sync-check$/a patch_gsl_adapters' "$builder") "$@"

# Check actual calls and two exact integer products in the archived installations.
Rscript -e 'options(xtx.threads=1L); library(XtX)
X <- design_matrix(matrix(as.double(1:24), 8))
Z <- design_matrix(matrix(as.double(1:16), 8))
stopifnot(crossprod(X)[1,1] == 204, crossprod(X,Z)[1,2] == 492)
' 2>"$root/gsl-R.log" || { cat "$root/gsl-R.log" >&2; exit 1; }
python -c 'import numpy as np, XtX
XtX.options(threads=1)
X = XtX.from_array(np.arange(1., 25.).reshape(8, 3, order="F"))
Z = XtX.from_array(np.arange(1., 17.).reshape(8, 2, order="F"))
assert (X.T @ X)[0, 0] == 204 and (X.T @ Z)[0, 1] == 492
' 2>"$root/gsl-Python.log" || { cat "$root/gsl-Python.log" >&2; exit 1; }
for host in R Python; do
    for op in dgemm dsyrk; do
        grep -Fx "XtX $host cblas_$op via $gsl_library" "$root/gsl-$host.log" >&2
    done
done
