/*
 *  XtX._core: the shared C core of XtX (core/xtx_core.h) for Python.
 *
 *  The host hooks: scratch memory is a per-thread arena freed when the
 *  call returns, errors jump back to the wrapper (which raises), and the
 *  BLAS is SciPy's (scipy.linalg.cython_blas, the library NumPy and SciPy
 *  already load).
 *
 *  A design reaches the core as a list of terms, each a tuple
 *  (off, count, components); a component is ("f", var, codes, logical,
 *  contrast) -- int32 codes (1-based, 0 for missing) and a Fortran-ordered
 *  float64 contrast matrix -- or ("n", var, values) with values a
 *  Fortran-ordered float64 matrix (n x columns).  A term with no
 *  component is the intercept.
 *
 *  Copyright (C) 2026 Vincent Arel-Bundock.  GPL (>= 2).
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>
#include <limits.h>
#include <math.h>
#include <setjmp.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define PSAPI_VERSION 2  /* (EnumProcessModules() from kernel32) */
#include <psapi.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#endif
#include "core/xtx_core.h"
#include "core/xtx_accelerate.h"
#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(_MSC_VER)
# define XTX_TLS __declspec(thread)
#else
# define XTX_TLS _Thread_local
#endif

/* ------------------------------------------------------------------------
   Host hooks
   ------------------------------------------------------------------------ */

/* The core runs without the GIL. */
void (*const xtx_check_interrupt)(void) = NULL;

typedef struct arena_block {
    struct arena_block *prev;
    /* (max_align_t padding: the data that follows is aligned for doubles) */
    union { double d; void *p; long long l; } align;
} arena_block;

static XTX_TLS arena_block *arena_head = NULL;
static XTX_TLS jmp_buf *error_env = NULL;
static XTX_TLS char error_msg[512];

static void arena_free_to(arena_block *mark)
{
    while (arena_head && arena_head != mark) {
	arena_block *b = arena_head;
	arena_head = b->prev;
	free(b);
    }
}

void *xtx_alloc(size_t n, size_t size)
{
    size_t bytes = n * size;
    if (size && bytes / size != n) xtx_error("cannot allocate %zu x %zu bytes", n, size);
    arena_block *b = (arena_block *) malloc(sizeof(arena_block) + (bytes ? bytes : 1));
    if (!b) xtx_error("cannot allocate %zu bytes", bytes);
    b->prev = arena_head;
    arena_head = b;
    return (void *) (b + 1);
}

void *xtx_mark(void)
{
    return (void *) arena_head;
}

void xtx_release(void *mark)
{
    arena_free_to((arena_block *) mark);
}

void xtx_error(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(error_msg, sizeof error_msg, fmt, ap);
    va_end(ap);
    if (error_env) longjmp(*error_env, 1);
    /* (never reached: every call into the core sets error_env) */
    abort();
}

typedef void (*dgemm_t)(char *, char *, int *, int *, int *, double *, double *, int *,
			double *, int *, double *, double *, int *);
typedef void (*dgemv_t)(char *, int *, int *, double *, double *, int *, double *, int *,
			double *, double *, int *);
typedef void (*dsyrk_t)(char *, char *, int *, int *, double *, double *, int *, double *,
			double *, int *);
typedef double (*ddot_t)(int *, double *, int *, double *, int *);
typedef void (*dtrmm_t)(char *, char *, char *, char *, int *, int *, double *, double *,
			int *, double *, int *);

static dgemm_t blas_dgemm;
static dgemv_t blas_dgemv;
static dsyrk_t blas_dsyrk;
static ddot_t blas_ddot;
static dtrmm_t blas_dtrmm;

void xtx_dgemm(const char *transa, const char *transb, int m, int n, int k,
	       double alpha, const double *A, int lda, const double *B, int ldb,
	       double beta, double *C, int ldc)
{
    int threads = accelerate_begin();
    blas_dgemm((char *) transa, (char *) transb, &m, &n, &k, &alpha, (double *) A, &lda,
	       (double *) B, &ldb, &beta, C, &ldc);
    accelerate_end(threads);
}

void xtx_dgemv(const char *trans, int m, int n, double alpha, const double *A,
	       int lda, const double *x, int incx, double beta, double *y, int incy)
{
    int threads = accelerate_begin();
    blas_dgemv((char *) trans, &m, &n, &alpha, (double *) A, &lda, (double *) x, &incx,
	       &beta, y, &incy);
    accelerate_end(threads);
}

void xtx_dsyrk(const char *uplo, const char *trans, int n, int k, double alpha,
	       const double *A, int lda, double beta, double *C, int ldc)
{
    int threads = accelerate_begin();
    blas_dsyrk((char *) uplo, (char *) trans, &n, &k, &alpha, (double *) A, &lda, &beta, C, &ldc);
    accelerate_end(threads);
}

double xtx_ddot(int n, const double *x, int incx, const double *y, int incy)
{
    int threads = accelerate_begin();
    double out = blas_ddot(&n, (double *) x, &incx, (double *) y, &incy);
    accelerate_end(threads);
    return out;
}

void xtx_dtrmm(const char *side, const char *uplo, const char *transa, const char *diag,
	       int m, int n, double alpha, const double *A, int lda, double *B, int ldb)
{
    int threads = accelerate_begin();
    blas_dtrmm((char *) side, (char *) uplo, (char *) transa, (char *) diag, &m, &n, &alpha,
	       (double *) A, &lda, B, &ldb);
    accelerate_end(threads);
}

static void *blas_pointer(PyObject *capi, const char *name)
{
    PyObject *cap = PyDict_GetItemString(capi, name);
    if (!cap) {
	PyErr_Format(PyExc_ImportError, "scipy.linalg.cython_blas has no %s", name);
	return NULL;
    }
    return PyCapsule_GetPointer(cap, PyCapsule_GetName(cap));
}

/* The threads of the BLAS. OpenBLAS as SciPy ships it has threads of its own:
   it does not know that it is called from a parallel region of OpenMP, and
   every worker would start them for each block of rows. Its setting is one
   for the process, so it changes once around a region, not in the workers,
   and it is restored when the last Python thread in such a region leaves
   it. Accelerate, in SciPy's wheels for macOS 14 and later, is in
   xtx_accelerate.h. Without the functions of either (MKL, or an OpenBLAS
   built with OpenMP, which knows), nothing is done. */
typedef void (*blas_set_t)(int);
typedef int (*blas_get_t)(void);
static blas_set_t blas_set_threads;
static blas_get_t blas_get_threads;
static PyThread_type_lock blas_lock;
static int blas_regions, blas_saved;

static void blas_one_thread(int one)
{
    accelerate_region(one);
    if (!blas_set_threads) return;
    PyThread_acquire_lock(blas_lock, WAIT_LOCK);
    if (one) {
	if (blas_regions++ == 0) {
	    blas_saved = blas_get_threads();
	    if (blas_saved > 1) blas_set_threads(1);
	}
    } else if (--blas_regions == 0 && blas_saved > 1) {
	blas_set_threads(blas_saved);
    }
    PyThread_release_lock(blas_lock);
}

void (*const xtx_blas_threads)(int one) = blas_one_thread;

/* A function of the library of SciPy's BLAS: a dependency of the module
   cython_blas, already loaded (on Windows, one of the loaded libraries). */
static void *blas_symbol(void *lib, const char *name)
{
#ifdef _WIN32
    HMODULE mods[1024];
    DWORD size;
    (void) lib;
    if (!EnumProcessModules(GetCurrentProcess(), mods, sizeof mods, &size)) return NULL;
    size_t n = size / sizeof(HMODULE);
    if (n > 1024) n = 1024;
    for (size_t i = 0; i < n; i++) {
	void *f = (void *) GetProcAddress(mods[i], name);
	if (f) return f;
    }
    return NULL;
#else
    return dlsym(lib, name);
#endif
}

static void find_blas_threads(PyObject *mod)
{
    static const char *const prefix[] = { "scipy_openblas", "openblas" };
    void *lib = NULL;
#ifdef _WIN32
    (void) mod;
#else
    PyObject *file = PyModule_GetFilenameObject(mod);
    PyObject *path = NULL;
    if (file && PyUnicode_FSConverter(file, &path))
	lib = dlopen(PyBytes_AS_STRING(path), RTLD_LAZY | RTLD_NOLOAD);
    Py_XDECREF(path);
    Py_XDECREF(file);
    PyErr_Clear();
    if (!lib) return;
#endif
    for (int i = 0; i < 2; i++) {
	char name[64];
	snprintf(name, sizeof name, "%s_get_parallel", prefix[i]);
	blas_get_t kind = (blas_get_t) blas_symbol(lib, name);
	snprintf(name, sizeof name, "%s_get_num_threads", prefix[i]);
	blas_get_t get = (blas_get_t) blas_symbol(lib, name);
	snprintf(name, sizeof name, "%s_set_num_threads", prefix[i]);
	blas_set_t set = (blas_set_t) blas_symbol(lib, name);
	if (!kind || !get || !set) continue;
	/* 0: sequential, 1: its own threads, 2: OpenMP */
	if (kind() == 1 && (blas_lock = PyThread_allocate_lock())) {
	    blas_get_threads = get;
	    blas_set_threads = set;
	}
	return;
    }
#ifdef __APPLE__
    accelerate_find(lib);
#endif
}

/* For the tests: the number of threads of SciPy's BLAS, set to n unless it
   is 0; None when the package does not control them. */
static PyObject *py_blas_threads(PyObject *self, PyObject *args)
{
    int n = 0;
    (void) self;
    if (!PyArg_ParseTuple(args, "|i", &n)) return NULL;
    if (!blas_set_threads) Py_RETURN_NONE;
    int old = blas_get_threads();
    if (n > 0) blas_set_threads(n);
    return PyLong_FromLong(old);
}

/* For the tests: whether this thread's Accelerate is on one thread, and
   whether a kernel has kept a BLAS call to one thread since the last call;
   None when the package does not control Accelerate. */
static PyObject *py_accelerate_state(PyObject *self, PyObject *noargs)
{
    (void) self; (void) noargs;
#ifdef __APPLE__
    if (accelerate_set)
	return Py_BuildValue("(NN)", PyBool_FromLong(accelerate_get() == ACCELERATE_ONE_THREAD),
			     PyBool_FromLong(atomic_exchange(&accelerate_used, 0)));
#endif
    Py_RETURN_NONE;
}

static int load_blas(void)
{
    PyObject *mod = PyImport_ImportModule("scipy.linalg.cython_blas");
    if (!mod) return -1;
    PyObject *capi = PyObject_GetAttrString(mod, "__pyx_capi__");
    if (capi && !blas_lock) find_blas_threads(mod);
    Py_DECREF(mod);
    if (!capi) return -1;
    blas_dgemm = (dgemm_t) blas_pointer(capi, "dgemm");
    blas_dgemv = blas_dgemm ? (dgemv_t) blas_pointer(capi, "dgemv") : NULL;
    blas_dsyrk = blas_dgemv ? (dsyrk_t) blas_pointer(capi, "dsyrk") : NULL;
    blas_ddot = blas_dsyrk ? (ddot_t) blas_pointer(capi, "ddot") : NULL;
    blas_dtrmm = blas_ddot ? (dtrmm_t) blas_pointer(capi, "dtrmm") : NULL;
    Py_DECREF(capi);
    return blas_dtrmm ? 0 : -1;
}

/* Run job(arg) with the core's error handling: the GIL is released while
   the core runs; on xtx_error(), the arena is freed and RuntimeError set.
   The setjmp() is here, in a function of its own, so that no caller's
   local variable lives across it. */
static int run_core(void (*job)(void *), void *arg)
{
    jmp_buf env;
    volatile int failed = 0;
    PyThreadState *volatile ts = PyEval_SaveThread();
    error_env = &env;
    if (setjmp(env) == 0) job(arg);
    else failed = 1;
    error_env = NULL;
    arena_free_to(NULL);
    PyEval_RestoreThread(ts);
    if (failed) {
	PyErr_SetString(PyExc_RuntimeError, error_msg);
	return -1;
    }
    return 0;
}

/* The calls into the core, as jobs for run_core(). */
typedef struct { const sctx *S; int T; double *X; } fill_job;
static void do_fill(void *v) { fill_job *a = v; xtx_core_fill(a->S, a->T, a->X); }

/* The compressed sparse columns of the dense matrix, from the row entries
   (xtx_rows_sparse_count() and _fill(): the values of xtx_core_fill(), bit
   for bit, exact zeros (+0 and -0) dropped as scipy.sparse.csc_matrix()
   does on the dense matrix, NaN kept), in O(n + nnz + p).  The arrays are
   malloc'd once their sizes are known (int32 indices, or int64 when `wide`,
   the rows or the entries exceed int32); the caller hands them to NumPy or
   frees them.  status: 0, or 1 out of memory. */
typedef struct {
    const sctx *S; int T, wide; int64_t *cp;
    void *indptr, *ii; double *xx; int64_t nnz; int status;
} sparse_job;

static void do_sparse(void *v)
{
    sparse_job *a = v;
    xtx_len n = a->S->n;
    int p = a->S->p;
    xtx_rows *R = xtx_rows_new(a->S, XTX_ROWS_FORMULAIC, NAN, NULL, NULL);
    xtx_jrows J;
    xtx_jrows_init(&J, R, NULL, n, NULL, NULL, n);
    xtx_sparse *P = xtx_rows_sparse_count(&J, a->T, a->cp);
    a->nnz = a->cp[p];
    a->wide = a->wide || a->nnz > (int64_t) INT32_MAX || n > INT32_MAX;
    size_t w = a->wide ? sizeof(int64_t) : sizeof(int32_t), m = a->nnz > 0 ? (size_t) a->nnz : 1;
    a->indptr = malloc(((size_t) p + 1) * w);
    a->ii = malloc(m * w);
    a->xx = (double *) malloc(m * sizeof(double));
    if (!a->indptr || !a->ii || !a->xx) { a->status = 1; return; }
    xtx_rows_sparse_fill(P, a->cp, a->wide, a->ii, a->xx);
    if (a->wide) memcpy(a->indptr, a->cp, ((size_t) p + 1) * sizeof(int64_t));
    else for (int j = 0; j <= p; j++) ((int32_t *) a->indptr)[j] = (int32_t) a->cp[j];
}

static void free_capsule(PyObject *cap) { free(PyCapsule_GetPointer(cap, NULL)); }

/* A 1-d array of len elements of `type` over malloc'd x, which it frees
   (x is freed here on failure). */
static PyObject *owned_array(void *x, npy_intp len, int type)
{
    PyObject *cap = PyCapsule_New(x, NULL, free_capsule);
    if (!cap) { free(x); return NULL; }
    PyObject *out = PyArray_SimpleNewFromData(1, &len, type, x);
    if (!out) { Py_DECREF(cap); return NULL; }
    if (PyArray_SetBaseObject((PyArrayObject *) out, cap) < 0) { Py_DECREF(out); return NULL; }
    return out;
}

typedef struct { const sctx *S; double cap; xtx_scan *scans; int ok; } ok_job;
static void do_ok(void *v) { ok_job *a = v; a->ok = xtx_core_struct_ok(a->S, a->cap, a->scans); }

typedef struct { const sctx *S; const double *w, *Y; int K, T; double *G; } gram_job;
static void do_gram(void *v) { gram_job *a = v; xtx_core_struct_gram(a->S, a->w, a->Y, a->K, a->T, a->G); }

typedef struct { const sctx *S; const double *Y; int K, T; double **acc; } xty_job;
static void do_xty(void *v) { xty_job *a = v; xtx_core_struct_xty(a->S, a->Y, a->K, a->T, a->acc); }

typedef struct { const sctx *S; const double *const *P; int K, T; double *o; } mult_job;
static void do_mult(void *v) { mult_job *a = v; xtx_core_struct_mult(a->S, a->P, a->K, a->T, a->o); }

typedef struct {
    const sctx *S; const double *Sdd; const double *const *A, *const *M, *const *Mp;
    int np; const int *pairs; int T; double *o;
} quad_job;
static void do_quad(void *v)
{
    quad_job *a = v;
    xtx_core_struct_quad(a->S, a->Sdd, a->A, a->M, a->np, a->pairs, a->Mp, a->T, a->o);
}

typedef struct { const sctx *S; int *cols; int q; } dense_job;
static void do_dense(void *v) { dense_job *a = v; a->q = xtx_core_dense_columns(a->S, a->cols); }

typedef struct { const sctx *S; int Q; } rows_job;
static void do_rows(void *v) { rows_job *a = v; a->Q = xtx_core_gsum_rows(a->S); }

typedef struct {
    const sctx *S; int nk; const int *const *codes; const int *G; const double *w, *Y;
    int K, T; double **mats;
} gsum_job;
static void do_gsum(void *v)
{
    gsum_job *a = v;
    xtx_core_struct_gsum(a->S, a->nk, a->codes, a->G, a->w, a->Y, a->K, 0, NULL, NULL, a->T, a->mats, NULL);
}

typedef struct { const double *X; xtx_len R; int l; const double *A; int ka; const double *B; int kb; double *o; } kron_job;
static void do_kron(void *v) { kron_job *a = v; xtx_core_kron_mode(a->X, a->R, a->l, a->A, a->ka, a->B, a->kb, a->o); }

typedef struct { const double *X; xtx_len R; int k, levels; const int *col; const double *val; double *o; } sel_job;
static void do_sel(void *v) { sel_job *a = v; xtx_core_selection_mode(a->X, a->R, a->k, a->levels, a->col, a->val, a->o); }

/* ------------------------------------------------------------------------
   The design: Python terms to an sctx.  The term structs are allocated
   with PyMem (they outlive no call); the arrays they point to are kept
   alive by the caller's objects for the duration of the call.
   ------------------------------------------------------------------------ */

typedef struct {
    sctx S;
    char *store;      /* the terms' component arrays (xtx_core_term_store()) */
    PyObject *keep;   /* list of the arrays the terms point to */
} design;

static void design_free(design *D)
{
    PyMem_Free(D->S.t);
    D->S.t = NULL;
    PyMem_Free(D->store);
    D->store = NULL;
    Py_XDECREF(D->keep);
    D->keep = NULL;
}

/* A contiguous array of the given type and order (a new reference). */
static PyArrayObject *as_array(PyObject *o, int type, int fortran, int ndmin)
{
    int req = NPY_ARRAY_ALIGNED | (fortran ? NPY_ARRAY_F_CONTIGUOUS : NPY_ARRAY_C_CONTIGUOUS);
    PyArrayObject *a = (PyArrayObject *) PyArray_FromAny(o, PyArray_DescrFromType(type), 0, 0, req, NULL);
    if (!a) return NULL;
    if (PyArray_NDIM(a) > 2 || PyArray_NDIM(a) < ndmin - 1) {
	Py_DECREF(a);
	PyErr_SetString(PyExc_ValueError, "expected a vector or a matrix");
	return NULL;
    }
    return a;
}

static int keep(design *D, PyArrayObject *a)
{
    int r = PyList_Append(D->keep, (PyObject *) a);
    Py_DECREF(a);
    return r;
}

static int design_build(design *D, Py_ssize_t n, int p, PyObject *terms)
{
    D->S.t = NULL;
    D->store = NULL;
    D->keep = PyList_New(0);
    if (!D->keep) return -1;
    if (!PyList_Check(terms)) {
	PyErr_SetString(PyExc_TypeError, "terms must be a list");
	return -1;
    }
    Py_ssize_t nt = PyList_GET_SIZE(terms);
    D->S.n = n;
    D->S.p = p;
    D->S.nt = 0;
    D->S.t = (sterm *) PyMem_Calloc(nt > 0 ? nt : 1, sizeof(sterm));
    if (!D->S.t) { PyErr_NoMemory(); return -1; }
    /* one block for the components of all terms, each term's part sized
       to its components */
    size_t total = 0;
    for (Py_ssize_t k = 0; k < nt; k++) {
	PyObject *term = PyList_GET_ITEM(terms, k);
	PyObject *comps = PyTuple_Check(term) && PyTuple_GET_SIZE(term) == 3 ? PyTuple_GET_ITEM(term, 2) : NULL;
	Py_ssize_t nc = comps && PyList_Check(comps) ? PyList_GET_SIZE(comps) : 0;
	if (nc > 0 && nc < SMAXC) total += xtx_core_term_store((int) nc);
    }
    D->store = (char *) PyMem_Calloc(total > 0 ? total : 1, 1);
    if (!D->store) { PyErr_NoMemory(); return -1; }
    char *store = D->store;
    for (Py_ssize_t k = 0; k < nt; k++) {
	PyObject *term = PyList_GET_ITEM(terms, k);
	int off, count;
	PyObject *comps;
	if (!PyArg_ParseTuple(term, "iiO!", &off, &count, &PyList_Type, &comps)) return -1;
	sterm *T = &D->S.t[D->S.nt++];
	Py_ssize_t nc = PyList_GET_SIZE(comps);
	/* the kernels write a term's columns off .. off + count - 1 of buffers of p columns */
	if (off < 0 || count < 0 || (nc == 0 && count != 1) || (long long) off + count > p) {
	    PyErr_SetString(PyExc_ValueError, "a term's columns are outside the design");
	    return -1;
	}
	if (nc == 0) { xtx_core_term_intercept(T, off); continue; }
	if (nc >= SMAXC) {
	    PyErr_SetString(PyExc_ValueError, "a term has too many variables");
	    return -1;
	}
	xtx_core_term_begin(T, off, count, (int) nc, store);
	store += xtx_core_term_store((int) nc);
	for (Py_ssize_t c = 0; c < nc; c++) {
	    PyObject *comp = PyList_GET_ITEM(comps, c);
	    const char *kind;
	    int var;
	    if (!PyTuple_Check(comp) || PyTuple_GET_SIZE(comp) < 3) {
		PyErr_SetString(PyExc_TypeError, "invalid term component");
		return -1;
	    }
	    kind = PyUnicode_AsUTF8(PyTuple_GET_ITEM(comp, 0));
	    if (!kind) return -1;
	    var = (int) PyLong_AsLong(PyTuple_GET_ITEM(comp, 1));
	    if (var == -1 && PyErr_Occurred()) return -1;
	    if (kind[0] == 'f') {
		PyObject *codes_o, *cm_o;
		int logical;
		if (!PyArg_ParseTuple(comp, "siOpO", &kind, &var, &codes_o, &logical, &cm_o)) return -1;
		PyArrayObject *codes = as_array(codes_o, NPY_INT32, 0, 1);
		if (!codes) return -1;
		if (PyArray_SIZE(codes) != n) {
		    Py_DECREF(codes);
		    PyErr_SetString(PyExc_ValueError, "one code per row");
		    return -1;
		}
		const int *cp = (const int *) PyArray_DATA(codes);
		if (keep(D, codes) < 0) return -1;
		if (PyTuple_Check(cm_o)) {
		    /* (map, ncols): an index map (int32, -1 for no column) */
		    PyObject *map_o;
		    int fnc;
		    if (!PyArg_ParseTuple(cm_o, "Oi", &map_o, &fnc)) return -1;
		    PyArrayObject *map = as_array(map_o, NPY_INT32, 0, 1);
		    if (!map) return -1;
		    if (PyArray_NDIM(map) != 1 || fnc < 0) {
			Py_DECREF(map);
			PyErr_SetString(PyExc_ValueError, "invalid contrast map");
			return -1;
		    }
		    int nrc = (int) PyArray_DIM(map, 0);
		    const int *mp = (const int *) PyArray_DATA(map);
		    for (int a = 0; a < nrc; a++)
			if (mp[a] >= fnc) {
			    Py_DECREF(map);
			    PyErr_SetString(PyExc_ValueError, "invalid contrast map");
			    return -1;
			}
		    if (keep(D, map) < 0) return -1;
		    xtx_core_term_factor_map(T, var, 1, cp, logical, mp, nrc, fnc);
		    continue;
		}
		PyArrayObject *cm = as_array(cm_o, NPY_FLOAT64, 1, 2);
		if (!cm) return -1;
		if (PyArray_NDIM(cm) != 2) {
		    Py_DECREF(cm);
		    PyErr_SetString(PyExc_ValueError, "a contrast must be a matrix");
		    return -1;
		}
		int nrc = (int) PyArray_DIM(cm, 0), fnc = (int) PyArray_DIM(cm, 1);
		const double *cmp = (const double *) PyArray_DATA(cm);
		if (keep(D, cm) < 0) return -1;
		xtx_core_term_factor(T, var, 1, cp, logical, cmp, nrc, fnc);
	    } else {
		PyArrayObject *x = as_array(PyTuple_GET_ITEM(comp, 2), NPY_FLOAT64, 1, 2);
		if (!x) return -1;
		int nnc = PyArray_NDIM(x) == 2 ? (int) PyArray_DIM(x, 1) : 1;
		if (PyArray_DIM(x, 0) != n) {
		    Py_DECREF(x);
		    PyErr_SetString(PyExc_ValueError, "one value per row");
		    return -1;
		}
		const double *xp = (const double *) PyArray_DATA(x);
		if (keep(D, x) < 0) return -1;
		xtx_core_term_numeric(T, var, xp, nnc);
	    }
	}
	xtx_core_term_end(T);
	if (T->kc < 0 || T->ns < 0 || (long long) T->kc * T->ns != count) {
	    PyErr_SetString(PyExc_ValueError, "a term's components do not make its count of columns");
	    return -1;
	}
    }
    return 0;
}

static int threads_of(int requested)
{
    return requested > 0 ? requested : 1;
}

/* An optional float64 matrix with n rows (NULL for None): Fortran order. */
static int optional_matrix(PyObject *o, Py_ssize_t n, PyArrayObject **out, int *K)
{
    *out = NULL;
    *K = 0;
    if (o == Py_None) return 0;
    PyArrayObject *a = as_array(o, NPY_FLOAT64, 1, 1);
    if (!a) return -1;
    if (PyArray_DIM(a, 0) != n) {
	Py_DECREF(a);
	PyErr_SetString(PyExc_ValueError, "one row per row of the design");
	return -1;
    }
    *K = PyArray_NDIM(a) == 2 ? (int) PyArray_DIM(a, 1) : 1;
    *out = a;
    return 0;
}

/* ------------------------------------------------------------------------
   Kernels
   ------------------------------------------------------------------------ */

static PyObject *py_fill(PyObject *self, PyObject *args)
{
    Py_ssize_t n;
    int p, nthreads;
    PyObject *terms, *out = NULL;
    design D = {0};
    if (!PyArg_ParseTuple(args, "niOi", &n, &p, &terms, &nthreads)) return NULL;
    if (design_build(&D, n, p, terms) < 0) goto fail;
    npy_intp dims[2] = {n, p};
    out = PyArray_EMPTY(2, dims, NPY_FLOAT64, 1);
    if (!out) goto fail;
    double *X = (double *) PyArray_DATA((PyArrayObject *) out);
    fill_job job = {&D.S, threads_of(nthreads), X};
    if (run_core(do_fill, &job) < 0) goto fail;
    design_free(&D);
    return out;
fail:
    design_free(&D);
    Py_XDECREF(out);
    return NULL;
}

/* (indptr, indices, data) of the CSC form of the dense matrix: int32
   indices, or int64 when the rows or the non-zero entries exceed int32
   (scipy.sparse takes either) or when `wide` (for the tests). */
static PyObject *py_sparse(PyObject *self, PyObject *args)
{
    Py_ssize_t n;
    int p, wide = 0, nthreads = 1;
    PyObject *terms, *indptr = NULL, *indices = NULL, *data = NULL;
    design D = {0};
    sparse_job job = {0};
    if (!PyArg_ParseTuple(args, "niO|pi", &n, &p, &terms, &wide, &nthreads)) return NULL;
    if (design_build(&D, n, p, terms) < 0) goto fail;
    job.S = &D.S;
    job.T = threads_of(nthreads);
    job.wide = wide;
    job.cp = (int64_t *) malloc(((size_t) p + 1) * sizeof(int64_t));
    if (!job.cp) { PyErr_NoMemory(); goto fail; }
    if (run_core(do_sparse, &job) < 0) goto fail;
    if (job.status == 1) { PyErr_NoMemory(); goto fail; }
    free(job.cp); job.cp = NULL;
    design_free(&D);
    int type = job.wide ? NPY_INT64 : NPY_INT32;
    /* each call takes its buffer, also on failure */
    void *ip = job.indptr, *ii = job.ii, *xx = job.xx;
    job.indptr = job.ii = NULL; job.xx = NULL;
    indptr = owned_array(ip, (npy_intp) p + 1, type);
    indices = owned_array(ii, (npy_intp) job.nnz, type);
    data = owned_array(xx, (npy_intp) job.nnz, NPY_FLOAT64);
    if (!indptr || !indices || !data) goto fail_py;
    return Py_BuildValue("NNN", indptr, indices, data);
fail:
    free(job.cp); free(job.indptr); free(job.ii); free(job.xx);
    design_free(&D);
    return NULL;
fail_py:
    Py_XDECREF(indptr);
    Py_XDECREF(indices);
    Py_XDECREF(data);
    return NULL;
}

static PyObject *py_struct_ok(PyObject *self, PyObject *args)
{
    Py_ssize_t n;
    int p, nvar;
    double cap;
    PyObject *terms;
    design D = {0};
    xtx_scan *scans = NULL;
    int ok = 0;
    if (!PyArg_ParseTuple(args, "niOid", &n, &p, &terms, &nvar, &cap)) return NULL;
    if (design_build(&D, n, p, terms) < 0) goto fail;
    scans = (xtx_scan *) PyMem_Calloc(nvar > 0 ? nvar : 1, sizeof(xtx_scan));
    if (!scans) { PyErr_NoMemory(); goto fail; }
    ok_job job = {&D.S, cap, scans, 0};
    if (run_core(do_ok, &job) < 0) goto fail;
    ok = job.ok;
    PyMem_Free(scans);
    design_free(&D);
    return PyBool_FromLong(ok);
fail:
    PyMem_Free(scans);
    design_free(&D);
    return NULL;
}

static PyObject *py_colmaps(PyObject *self, PyObject *args)
{
    Py_ssize_t n;
    int p;
    PyObject *terms, *out = NULL;
    design D = {0};
    if (!PyArg_ParseTuple(args, "niO", &n, &p, &terms)) return NULL;
    if (design_build(&D, n, p, terms) < 0) goto fail;
    out = PyList_New(D.S.nt);
    if (!out) goto fail;
    for (int t = 0; t < D.S.nt; t++) {
	const sterm *T = &D.S.t[t];
	npy_intp dims[2] = {T->ns, T->kc};
	PyObject *m = PyArray_EMPTY(2, dims, NPY_INT32, 1);
	if (!m) goto fail;
	xtx_core_colmap(T, (int *) PyArray_DATA((PyArrayObject *) m));
	PyList_SET_ITEM(out, t, m);
    }
    design_free(&D);
    return out;
fail:
    design_free(&D);
    Py_XDECREF(out);
    return NULL;
}

static PyObject *py_gram(PyObject *self, PyObject *args)
{
    Py_ssize_t n;
    int p, nthreads, K;
    PyObject *terms, *w_o, *Y_o, *out = NULL;
    PyArrayObject *w = NULL, *Y = NULL;
    design D = {0};
    if (!PyArg_ParseTuple(args, "niOOOi", &n, &p, &terms, &w_o, &Y_o, &nthreads)) return NULL;
    if (design_build(&D, n, p, terms) < 0) goto fail;
    if (w_o != Py_None) {
	w = as_array(w_o, NPY_FLOAT64, 0, 1);
	if (!w) goto fail;
	if (PyArray_SIZE(w) != n) { PyErr_SetString(PyExc_ValueError, "one weight per row"); goto fail; }
    }
    if (optional_matrix(Y_o, n, &Y, &K) < 0) goto fail;
    npy_intp dims[2] = {p + K, p + K};
    out = PyArray_EMPTY(2, dims, NPY_FLOAT64, 1);
    if (!out) goto fail;
    {
	const double *wp = w ? (const double *) PyArray_DATA(w) : NULL;
	const double *Yp = Y ? (const double *) PyArray_DATA(Y) : NULL;
	double *G = (double *) PyArray_DATA((PyArrayObject *) out);
	gram_job job = {&D.S, wp, Yp, K, threads_of(nthreads), G};
	if (run_core(do_gram, &job) < 0) goto fail;
    }
    Py_XDECREF(w);
    Py_XDECREF(Y);
    design_free(&D);
    return out;
fail:
    Py_XDECREF(w);
    Py_XDECREF(Y);
    Py_XDECREF(out);
    design_free(&D);
    return NULL;
}

static PyObject *py_xty(PyObject *self, PyObject *args)
{
    Py_ssize_t n;
    int p, nthreads, K;
    PyObject *terms, *Y_o, *out = NULL;
    PyArrayObject *Y = NULL;
    design D = {0};
    double **acc = NULL;
    if (!PyArg_ParseTuple(args, "niOOi", &n, &p, &terms, &Y_o, &nthreads)) return NULL;
    if (design_build(&D, n, p, terms) < 0) goto fail;
    if (optional_matrix(Y_o, n, &Y, &K) < 0) goto fail;
    if (!Y) K = 1;
    out = PyList_New(D.S.nt);
    if (!out) goto fail;
    acc = (double **) PyMem_Calloc(D.S.nt > 0 ? D.S.nt : 1, sizeof(double *));
    if (!acc) { PyErr_NoMemory(); goto fail; }
    for (int t = 0; t < D.S.nt; t++) {
	npy_intp len = (npy_intp) D.S.t[t].L * D.S.t[t].ns * K;
	PyObject *m = PyArray_ZEROS(1, &len, NPY_FLOAT64, 0);
	if (!m) goto fail;
	acc[t] = (double *) PyArray_DATA((PyArrayObject *) m);
	PyList_SET_ITEM(out, t, m);
    }
    {
	const double *Yp = Y ? (const double *) PyArray_DATA(Y) : NULL;
	xty_job job = {&D.S, Yp, K, threads_of(nthreads), acc};
	if (run_core(do_xty, &job) < 0) goto fail;
    }
    PyMem_Free(acc);
    Py_XDECREF(Y);
    design_free(&D);
    return out;
fail:
    PyMem_Free(acc);
    Py_XDECREF(Y);
    Py_XDECREF(out);
    design_free(&D);
    return NULL;
}

/* A list of float64 arrays (C order: the core reads them flat, in the
   layout the caller built); None entries give NULL. */
static int table_list(PyObject *lst, Py_ssize_t len, PyObject *keepl, const double ***out)
{
    if (!PyList_Check(lst) || PyList_GET_SIZE(lst) != len) {
	PyErr_SetString(PyExc_ValueError, "internal error: wrong number of tables");
	return -1;
    }
    const double **t = (const double **) PyMem_Calloc(len > 0 ? len : 1, sizeof(double *));
    if (!t) { PyErr_NoMemory(); return -1; }
    for (Py_ssize_t i = 0; i < len; i++) {
	PyObject *o = PyList_GET_ITEM(lst, i);
	if (o == Py_None) continue;
	PyArrayObject *a = (PyArrayObject *) PyArray_FromAny(o, PyArray_DescrFromType(NPY_FLOAT64), 0, 0,
							     NPY_ARRAY_ALIGNED | NPY_ARRAY_F_CONTIGUOUS, NULL);
	if (!a) { PyMem_Free(t); return -1; }
	t[i] = (const double *) PyArray_DATA(a);
	PyList_Append(keepl, (PyObject *) a);
	Py_DECREF(a);
    }
    *out = t;
    return 0;
}

static PyObject *py_mult(PyObject *self, PyObject *args)
{
    Py_ssize_t n;
    int p, K, nthreads;
    PyObject *terms, *P_o, *out = NULL;
    design D = {0};
    const double **P = NULL;
    if (!PyArg_ParseTuple(args, "niOOii", &n, &p, &terms, &P_o, &K, &nthreads)) return NULL;
    if (design_build(&D, n, p, terms) < 0) goto fail;
    if (table_list(P_o, D.S.nt, D.keep, &P) < 0) goto fail;
    npy_intp dims[2] = {n, K};
    out = PyArray_EMPTY(2, dims, NPY_FLOAT64, 1);
    if (!out) goto fail;
    {
	double *o = (double *) PyArray_DATA((PyArrayObject *) out);
	mult_job job = {&D.S, P, K, threads_of(nthreads), o};
	if (run_core(do_mult, &job) < 0) goto fail;
    }
    PyMem_Free(P);
    design_free(&D);
    return out;
fail:
    PyMem_Free(P);
    Py_XDECREF(out);
    design_free(&D);
    return NULL;
}

static PyObject *py_quad(PyObject *self, PyObject *args)
{
    Py_ssize_t n;
    int p, nthreads;
    PyObject *terms, *Sdd_o, *A_o, *M_o, *pairs_o, *Mp_o, *out = NULL;
    design D = {0};
    const double **A = NULL, **M = NULL, **Mp = NULL;
    PyArrayObject *Sdd = NULL, *pairs = NULL;
    if (!PyArg_ParseTuple(args, "niOOOOOOi", &n, &p, &terms, &Sdd_o, &A_o, &M_o, &pairs_o, &Mp_o,
			  &nthreads)) return NULL;
    if (design_build(&D, n, p, terms) < 0) goto fail;
    int qd = xtx_core_dense_columns(&D.S, NULL);
    if (qd > 0) {
	Sdd = (PyArrayObject *) PyArray_FromAny(Sdd_o, PyArray_DescrFromType(NPY_FLOAT64), 2, 2,
						NPY_ARRAY_ALIGNED | NPY_ARRAY_F_CONTIGUOUS, NULL);
	if (!Sdd) goto fail;
	if (PyArray_DIM(Sdd, 0) != qd || PyArray_DIM(Sdd, 1) != qd) {
	    PyErr_Format(PyExc_ValueError, "internal error: the dense block of S must be %d x %d", qd, qd);
	    goto fail;
	}
    }
    pairs = (PyArrayObject *) PyArray_FromAny(pairs_o, PyArray_DescrFromType(NPY_INT32), 1, 2,
					      NPY_ARRAY_ALIGNED | NPY_ARRAY_C_CONTIGUOUS, NULL);
    if (!pairs) goto fail;
    Py_ssize_t np_ = PyArray_SIZE(pairs) / 2;
    if (table_list(A_o, D.S.nt, D.keep, &A) < 0) goto fail;
    if (table_list(M_o, D.S.nt, D.keep, &M) < 0) goto fail;
    if (table_list(Mp_o, np_, D.keep, &Mp) < 0) goto fail;
    out = PyArray_EMPTY(1, &n, NPY_FLOAT64, 0);
    if (!out) goto fail;
    {
	const double *Sp = Sdd ? (const double *) PyArray_DATA(Sdd) : NULL;
	const int *pr = (const int *) PyArray_DATA(pairs);
	double *o = (double *) PyArray_DATA((PyArrayObject *) out);
	quad_job job = {&D.S, Sp, A, M, Mp, (int) np_, pr, threads_of(nthreads), o};
	if (run_core(do_quad, &job) < 0) goto fail;
    }
    PyMem_Free(A); PyMem_Free(M); PyMem_Free(Mp);
    Py_XDECREF(Sdd); Py_XDECREF(pairs);
    design_free(&D);
    return out;
fail:
    PyMem_Free(A); PyMem_Free(M); PyMem_Free(Mp);
    Py_XDECREF(Sdd); Py_XDECREF(pairs);
    Py_XDECREF(out);
    design_free(&D);
    return NULL;
}

static PyObject *py_dense_columns(PyObject *self, PyObject *args)
{
    Py_ssize_t n;
    int p;
    PyObject *terms, *out = NULL;
    design D = {0};
    if (!PyArg_ParseTuple(args, "niO", &n, &p, &terms)) return NULL;
    if (design_build(&D, n, p, terms) < 0) goto fail;
    {
	npy_intp q = p;
	out = PyArray_ZEROS(1, &q, NPY_INT32, 0);
	if (!out) goto fail;
	int *cols = (int *) PyArray_DATA((PyArrayObject *) out);
	dense_job job = {&D.S, cols, 0};
	if (run_core(do_dense, &job) < 0) goto fail;
	PyObject *sl = PySequence_GetSlice(out, 0, job.q);
	Py_DECREF(out);
	out = sl;
    }
    design_free(&D);
    return out;
fail:
    Py_XDECREF(out);
    design_free(&D);
    return NULL;
}

static PyObject *py_gsum(PyObject *self, PyObject *args)
{
    Py_ssize_t n;
    int p, nthreads, K;
    PyObject *terms, *codes_o, *G_o, *w_o, *Y_o, *out = NULL;
    PyArrayObject *w = NULL, *Y = NULL;
    design D = {0};
    const int **codes = NULL;
    int *G = NULL;
    double **mats = NULL;
    if (!PyArg_ParseTuple(args, "niOO!O!OOi", &n, &p, &terms, &PyList_Type, &codes_o, &PyList_Type, &G_o,
			  &w_o, &Y_o, &nthreads)) return NULL;
    if (terms == Py_None) {
	D.keep = PyList_New(0);
	if (!D.keep) goto fail;
	D.S.n = n; D.S.p = 0; D.S.nt = 0; D.S.t = NULL;
    } else if (design_build(&D, n, p, terms) < 0) goto fail;
    Py_ssize_t nk = PyList_GET_SIZE(codes_o);
    if (PyList_GET_SIZE(G_o) != nk) { PyErr_SetString(PyExc_ValueError, "one G per grouping"); goto fail; }
    codes = (const int **) PyMem_Calloc(nk > 0 ? nk : 1, sizeof(int *));
    G = (int *) PyMem_Calloc(nk > 0 ? nk : 1, sizeof(int));
    mats = (double **) PyMem_Calloc(nk > 0 ? nk : 1, sizeof(double *));
    if (!codes || !G || !mats) { PyErr_NoMemory(); goto fail; }
    for (Py_ssize_t k = 0; k < nk; k++) {
	PyArrayObject *c = as_array(PyList_GET_ITEM(codes_o, k), NPY_INT32, 0, 1);
	if (!c) goto fail;
	if (PyArray_SIZE(c) != n) { Py_DECREF(c); PyErr_SetString(PyExc_ValueError, "one code per row"); goto fail; }
	codes[k] = (const int *) PyArray_DATA(c);
	if (keep(&D, c) < 0) goto fail;
	G[k] = (int) PyLong_AsLong(PyList_GET_ITEM(G_o, k));
	if (G[k] < 0 && PyErr_Occurred()) goto fail;
	for (Py_ssize_t i = 0; i < n; i++)
	    if (codes[k][i] < 1 || codes[k][i] > G[k]) {
		PyErr_SetString(PyExc_ValueError, "group codes must be in 1..G");
		goto fail;
	    }
    }
    if (w_o != Py_None) {
	w = as_array(w_o, NPY_FLOAT64, 0, 1);
	if (!w) goto fail;
	if (PyArray_SIZE(w) != n) { PyErr_SetString(PyExc_ValueError, "one weight per row"); goto fail; }
    }
    if (optional_matrix(Y_o, n, &Y, &K) < 0) goto fail;
    rows_job rj = {&D.S, 0};
    if (run_core(do_rows, &rj) < 0) goto fail;
    int Q = rj.Q + K;
    out = PyList_New(nk);
    if (!out) goto fail;
    for (Py_ssize_t k = 0; k < nk; k++) {
	npy_intp dims[2] = {Q, G[k]};
	PyObject *m = PyArray_ZEROS(2, dims, NPY_FLOAT64, 1);
	if (!m) goto fail;
	mats[k] = (double *) PyArray_DATA((PyArrayObject *) m);
	PyList_SET_ITEM(out, k, m);
    }
    {
	const double *wp = w ? (const double *) PyArray_DATA(w) : NULL;
	const double *Yp = Y ? (const double *) PyArray_DATA(Y) : NULL;
	gsum_job job = {&D.S, (int) nk, codes, G, wp, Yp, K, threads_of(nthreads), mats};
	if (run_core(do_gsum, &job) < 0) goto fail;
    }
    PyMem_Free(codes); PyMem_Free(G); PyMem_Free(mats);
    Py_XDECREF(w); Py_XDECREF(Y);
    design_free(&D);
    return out;
fail:
    PyMem_Free(codes); PyMem_Free(G); PyMem_Free(mats);
    Py_XDECREF(w); Py_XDECREF(Y);
    Py_XDECREF(out);
    design_free(&D);
    return NULL;
}

static PyObject *py_kron_mode(PyObject *self, PyObject *args)
{
    PyObject *X_o, *A_o, *B_o, *out = NULL;
    PyArrayObject *X = NULL, *A = NULL, *B = NULL;
    if (!PyArg_ParseTuple(args, "OOO", &X_o, &A_o, &B_o)) return NULL;
    X = (PyArrayObject *) PyArray_FromAny(X_o, PyArray_DescrFromType(NPY_FLOAT64), 0, 0,
					  NPY_ARRAY_ALIGNED | NPY_ARRAY_F_CONTIGUOUS, NULL);
    A = as_array(A_o, NPY_FLOAT64, 1, 2);
    if (!X || !A) goto fail;
    if (B_o != Py_None) { B = as_array(B_o, NPY_FLOAT64, 1, 2); if (!B) goto fail; }
    {
	int l = (int) PyArray_DIM(A, 0), ka = (int) PyArray_DIM(A, 1), kb = B ? (int) PyArray_DIM(B, 1) : 1;
	npy_intp len = PyArray_SIZE(X);
	if (l == 0 || len % l) { PyErr_SetString(PyExc_ValueError, "moments do not match the contrasts"); goto fail; }
	if (B && PyArray_DIM(B, 0) != l) { PyErr_SetString(PyExc_ValueError, "contrasts of different levels"); goto fail; }
	npy_intp R = len / l;
	npy_intp dims[2] = {R, (npy_intp) ka * kb};
	out = PyArray_EMPTY(2, dims, NPY_FLOAT64, 1);
	if (!out) goto fail;
	const double *Xp = (const double *) PyArray_DATA(X), *Ap = (const double *) PyArray_DATA(A),
	    *Bp = B ? (const double *) PyArray_DATA(B) : NULL;
	double *o = (double *) PyArray_DATA((PyArrayObject *) out);
	kron_job job = {Xp, R, l, Ap, ka, Bp, kb, o};
	if (run_core(do_kron, &job) < 0) goto fail;
    }
    Py_XDECREF(X); Py_XDECREF(A); Py_XDECREF(B);
    return out;
fail:
    Py_XDECREF(X); Py_XDECREF(A); Py_XDECREF(B);
    Py_XDECREF(out);
    return NULL;
}

static PyObject *py_selection(PyObject *self, PyObject *args)
{
    PyObject *A_o;
    if (!PyArg_ParseTuple(args, "O", &A_o)) return NULL;
    PyArrayObject *A = as_array(A_o, NPY_FLOAT64, 1, 2);
    if (!A) return NULL;
    npy_intp l = PyArray_DIM(A, 0);
    int k = (int) PyArray_DIM(A, 1);
    PyObject *col = PyArray_EMPTY(1, &l, NPY_INT32, 0), *val = PyArray_EMPTY(1, &l, NPY_FLOAT64, 0);
    if (!col || !val) { Py_DECREF(A); Py_XDECREF(col); Py_XDECREF(val); return NULL; }
    int ok = xtx_core_selection((const double *) PyArray_DATA(A), (int) l, k,
				(int *) PyArray_DATA((PyArrayObject *) col),
				(double *) PyArray_DATA((PyArrayObject *) val));
    Py_DECREF(A);
    if (!ok) { Py_DECREF(col); Py_DECREF(val); Py_RETURN_NONE; }
    return Py_BuildValue("(NN)", col, val);
}

static PyObject *py_selection_mode(PyObject *self, PyObject *args)
{
    PyObject *X_o, *col_o, *val_o, *out = NULL;
    int k;
    PyArrayObject *X = NULL, *col = NULL, *val = NULL;
    if (!PyArg_ParseTuple(args, "OiOO", &X_o, &k, &col_o, &val_o)) return NULL;
    X = (PyArrayObject *) PyArray_FromAny(X_o, PyArray_DescrFromType(NPY_FLOAT64), 0, 0,
					  NPY_ARRAY_ALIGNED | NPY_ARRAY_F_CONTIGUOUS, NULL);
    col = as_array(col_o, NPY_INT32, 0, 1);
    val = as_array(val_o, NPY_FLOAT64, 0, 1);
    if (!X || !col || !val) goto fail;
    {
	int levels = (int) PyArray_SIZE(col);
	npy_intp len = PyArray_SIZE(X);
	if (k <= 0 || len % k || PyArray_SIZE(val) != levels) {
	    PyErr_SetString(PyExc_ValueError, "invalid contrast selection dimensions");
	    goto fail;
	}
	npy_intp R = len / k;
	npy_intp dims[2] = {R, levels};
	out = PyArray_EMPTY(2, dims, NPY_FLOAT64, 1);
	if (!out) goto fail;
	const double *Xp = (const double *) PyArray_DATA(X), *vp = (const double *) PyArray_DATA(val);
	const int *cp = (const int *) PyArray_DATA(col);
	double *o = (double *) PyArray_DATA((PyArrayObject *) out);
	sel_job job = {Xp, R, k, levels, cp, vp, o};
	if (run_core(do_sel, &job) < 0) goto fail;
    }
    Py_XDECREF(X); Py_XDECREF(col); Py_XDECREF(val);
    return out;
fail:
    Py_XDECREF(X); Py_XDECREF(col); Py_XDECREF(val);
    Py_XDECREF(out);
    return NULL;
}

static PyObject *py_all_finite(PyObject *self, PyObject *args)
{
    PyObject *x_o;
    if (!PyArg_ParseTuple(args, "O", &x_o)) return NULL;
    PyArrayObject *x = (PyArrayObject *) PyArray_FromAny(x_o, PyArray_DescrFromType(NPY_FLOAT64), 0, 0,
							 NPY_ARRAY_ALIGNED | NPY_ARRAY_C_CONTIGUOUS, NULL);
    if (!x) return NULL;
    int ok;
    Py_BEGIN_ALLOW_THREADS
    ok = xtx_core_all_finite((const double *) PyArray_DATA(x), PyArray_SIZE(x));
    Py_END_ALLOW_THREADS
    Py_DECREF(x);
    return PyBool_FromLong(ok);
}

/* The row-entry kernels (xtx_rows_*), for designs the structured kernels
   decline: the entries of each row in formulaic's order of products, a
   missing code as NaN.  One entry point, rows(op, ...): op 0 X B, 1 X' W
   (by group when grp is given), 2 X' diag(w) X, 3 diag(X V X'), 4 whether
   each row's entries are finite, 5 X' diag(w) z, 6 the dense matrix, 7
   diag(X' diag(w) X) (w None for ones).  With
   a second design (terms2, scale2), X is the joint design of rows
   scale[i] x1_i + scale2[i] x2_i. */
typedef struct {
    const sctx *S, *S2;
    int op, K, G, T;
    const double *A, *scale, *scale2;
    const int *grp;
    void *out;
} rows_op_job;

static void do_rows_op(void *v)
{
    rows_op_job *a = v;
    xtx_rows *R = xtx_rows_new(a->S, XTX_ROWS_FORMULAIC, NAN, NULL, NULL);
    xtx_rows *R2 = a->S2 ? xtx_rows_new(a->S2, XTX_ROWS_FORMULAIC, NAN, NULL, NULL) : NULL;
    xtx_jrows J;
    xtx_jrows_init(&J, R, a->scale, a->S->n, R2, a->scale2, a->S->n);
    switch (a->op) {
    case 0: xtx_rows_mult(&J, NULL, a->S->n, a->A, a->K, a->T, (double *) a->out); break;
    case 1: xtx_rows_crossprod(&J, NULL, a->S->n, a->A, a->K, a->grp, a->G, a->T, (double *) a->out); break;
    case 2: xtx_rows_gram(&J, NULL, NULL, a->S->n, a->A, a->T, (double *) a->out); break;
    case 3: xtx_rows_quad(&J, NULL, a->S->n, a->A, a->T, (double *) a->out); break;
    case 5: xtx_rows_response(&J, a->A, a->A + a->S->n, (double *) a->out); break;
    case 6: xtx_rows_dense(&J, a->T, (double *) a->out); break;
    case 7: xtx_rows_gram_diag(&J, NULL, a->S->n, a->A, a->T, (double *) a->out); break;
    default: xtx_rows_finite(&J, a->T, (int *) a->out); break;
    }
}

static PyObject *py_rows(PyObject *self, PyObject *args)
{
    Py_ssize_t n;
    int op, p, nthreads, G;
    PyObject *terms, *A_o, *grp_o, *scale_o = Py_None, *terms2 = Py_None, *scale2_o = Py_None, *out = NULL;
    PyArrayObject *A = NULL, *grp = NULL, *scale = NULL, *scale2 = NULL;
    design D = {0}, D2 = {0};
    int two = 0;
    if (!PyArg_ParseTuple(args, "iniOOOii|OOO", &op, &n, &p, &terms, &A_o, &grp_o, &G, &nthreads, &scale_o,
			  &terms2, &scale2_o)) return NULL;
    if (op < 0 || op > 7) { PyErr_SetString(PyExc_ValueError, "unknown operation"); return NULL; }
    if (design_build(&D, n, p, terms) < 0) goto fail;
    if (terms2 != Py_None) {
	two = 1;
	if (design_build(&D2, n, p, terms2) < 0) goto fail;
    }
    if (scale_o != Py_None) {
	scale = as_array(scale_o, NPY_FLOAT64, 0, 1);
	if (!scale) goto fail;
	if (PyArray_SIZE(scale) != n) { PyErr_SetString(PyExc_ValueError, "one scale per row"); goto fail; }
    }
    if (scale2_o != Py_None) {
	scale2 = as_array(scale2_o, NPY_FLOAT64, 0, 1);
	if (!scale2) goto fail;
	if (!two || PyArray_SIZE(scale2) != n) { PyErr_SetString(PyExc_ValueError, "one scale2 per row, with terms2"); goto fail; }
    }
    int K = 1;
    npy_intp dims[2] = {0, 0};
    int nd = 2, type = NPY_FLOAT64;
    if (op == 0 || op == 1) {
	A = as_array(A_o, NPY_FLOAT64, 1, 1);
	if (!A) goto fail;
	K = PyArray_NDIM(A) == 2 ? (int) PyArray_DIM(A, 1) : 1;
	if (op == 0 && PyArray_DIM(A, 0) != p) { PyErr_SetString(PyExc_ValueError, "one row per column of the design"); goto fail; }
	if (op == 1 && PyArray_DIM(A, 0) != n) { PyErr_SetString(PyExc_ValueError, "one row per row of the design"); goto fail; }
	if (op == 0) { dims[0] = n; dims[1] = K; }
	else {
	    if (grp_o != Py_None) {
		grp = as_array(grp_o, NPY_INT32, 0, 1);
		if (!grp) goto fail;
		if (PyArray_SIZE(grp) != n) { PyErr_SetString(PyExc_ValueError, "one group per row"); goto fail; }
	    } else G = 1;
	    dims[0] = p; dims[1] = (npy_intp) K * G;
	}
    } else if (op == 2 || op == 7) {
	if (A_o != Py_None) {
	    A = as_array(A_o, NPY_FLOAT64, 0, 1);
	    if (!A) goto fail;
	    if (PyArray_SIZE(A) != n) { PyErr_SetString(PyExc_ValueError, "one weight per row"); goto fail; }
	}
	dims[0] = p; dims[1] = p;
	if (op == 7) nd = 1;
    } else if (op == 3) {
	A = as_array(A_o, NPY_FLOAT64, 1, 2);
	if (!A) goto fail;
	if (PyArray_NDIM(A) != 2 || PyArray_DIM(A, 0) != p || PyArray_DIM(A, 1) != p) {
	    PyErr_SetString(PyExc_ValueError, "V must be p x p");
	    goto fail;
	}
	nd = 1; dims[0] = n;
    } else if (op == 5) {
	A = as_array(A_o, NPY_FLOAT64, 1, 2);
	if (!A) goto fail;
	if (PyArray_NDIM(A) != 2 || PyArray_DIM(A, 0) != n || PyArray_DIM(A, 1) != 2) {
	    PyErr_SetString(PyExc_ValueError, "expected weight and response columns");
	    goto fail;
	}
	nd = 1; dims[0] = p;
    } else if (op == 6) {
	dims[0] = n; dims[1] = p;
    } else {
	nd = 1; dims[0] = n; type = NPY_INT32;
    }
    out = PyArray_EMPTY(nd, dims, type, 1);
    if (!out) goto fail;
    {
	rows_op_job job = {&D.S, two ? &D2.S : NULL, op, K, G, threads_of(nthreads),
			   A ? (const double *) PyArray_DATA(A) : NULL,
			   scale ? (const double *) PyArray_DATA(scale) : NULL,
			   scale2 ? (const double *) PyArray_DATA(scale2) : NULL,
			   grp ? (const int *) PyArray_DATA(grp) : NULL,
			   PyArray_DATA((PyArrayObject *) out)};
	if (run_core(do_rows_op, &job) < 0) goto fail;
    }
    Py_XDECREF(A);
    Py_XDECREF(grp);
    Py_XDECREF(scale);
    Py_XDECREF(scale2);
    design_free(&D);
    if (two) design_free(&D2);
    return out;
fail:
    Py_XDECREF(A);
    Py_XDECREF(grp);
    Py_XDECREF(scale);
    Py_XDECREF(scale2);
    Py_XDECREF(out);
    design_free(&D);
    if (two) design_free(&D2);
    return NULL;
}

static PyObject *py_gram_select_plan(PyObject *self, PyObject *args)
{
    double pp, n, entries;
    int na, nb;
    if (!PyArg_ParseTuple(args, "diidd", &pp, &na, &nb, &n, &entries)) return NULL;
    int use = xtx_gram_select(pp, na, nb, n, entries);
    if (use < 0) Py_RETURN_NONE;
    return PyBool_FromLong(use);
}

static PyObject *py_large_groups(PyObject *self, PyObject *args)
{
    Py_ssize_t n;
    int G;
    if (!PyArg_ParseTuple(args, "ni", &n, &G)) return NULL;
    return PyBool_FromLong(xtx_gram_large_groups(n, G));
}

static PyObject *py_gram_partition(PyObject *self, PyObject *args)
{
    int p, na, nb, G, use;
    PyObject *codes, *weights;
    if (!PyArg_ParseTuple(args, "iiiOiO", &p, &na, &nb, &codes, &G, &weights)) return NULL;
    PyArrayObject *grp = as_array(codes, NPY_INT32, 0, 1), *w = NULL;
    PyObject *out = NULL, *cuts = NULL, *order = NULL;
    if (!grp) return NULL;
    if (!xtx_gram_candidate(PyArray_SIZE(grp), p, na, nb, G)) goto skip;
    int n = (int) PyArray_SIZE(grp);
    if (weights != Py_None) {
	w = as_array(weights, NPY_FLOAT64, 0, 1);
	if (!w) goto done;
	if (PyArray_SIZE(w) != n) { PyErr_SetString(PyExc_ValueError, "one weight per row"); goto done; }
    }
    npy_intp len = G + 1;
    cuts = PyArray_SimpleNew(1, &len, NPY_INT32);
    if (!cuts) goto done;
    int *ptr = PyArray_DATA((PyArrayObject *) cuts);
    /* Groups.codes is writable. Both passes must see identical codes
       even if another Python thread changes the original array. */
    PyArrayObject *snapshot = (PyArrayObject *) PyArray_NewCopy(grp, NPY_CORDER);
    if (!snapshot) goto done;
    Py_DECREF(grp);
    grp = snapshot;
    const int *c = PyArray_DATA(grp);
    const double *v = w ? PyArray_DATA(w) : NULL;
    Py_BEGIN_ALLOW_THREADS
    use = xtx_gram_counts(n, c, G, v, ptr);
    Py_END_ALLOW_THREADS
    if (!use) goto skip;
    len = ptr[G];
    order = PyArray_SimpleNew(1, &len, NPY_INT32);
    if (!order) goto done;
    int *rows = PyArray_DATA((PyArrayObject *) order);
    Py_BEGIN_ALLOW_THREADS
    xtx_gram_order(n, c, G, ptr, rows, 0);
    Py_END_ALLOW_THREADS
    out = PyTuple_Pack(2, order, cuts);
    goto done;
skip:
    Py_INCREF(Py_None);
    out = Py_None;
done:
    Py_DECREF(grp);
    Py_XDECREF(w);
    Py_XDECREF(cuts);
    Py_XDECREF(order);
    return out;
}

/* gram_sel(n, a, b, w, grp, G, nthreads): A[, ca]' diag(w) B[, cb] by the
   row-entry kernels (xtx_rows_gram_sel()), per group with grp.  a, b:
   (p, terms, scale, terms2, scale2, cols), the joint rows of one or two
   designs and the selected columns (0-based int32, or None for all); b
   None: B = A, symmetric when a's cols are also b's (cols_b None with b
   None).  w, grp: None or one value per row (grp int32, 1 .. G; another
   value leaves the row out).  Returns na x nb, or G x na x nb with grp
   (C order, each group's block an F-ordered na x nb matrix). */
typedef struct {
    design D, D2;
    int two, p;
    PyArrayObject *s, *s2, *cols;
} jspec;

static void jspec_free(jspec *J)
{
    Py_XDECREF(J->s); Py_XDECREF(J->s2); Py_XDECREF(J->cols);
    design_free(&J->D);
    if (J->two) design_free(&J->D2);
}

/* Row scratch holds p entries and direct gathers require every column.
   Host terms partition the columns in increasing order. */
static int row_design_build(design *D, Py_ssize_t n, int p, PyObject *terms)
{
    if (design_build(D, n, p, terms) < 0) return -1;
    int next = 0;
    for (int i = 0; i < D->S.nt; i++) {
        const sterm *t = D->S.t + i;
        if (t->off != next) goto invalid;
        next += t->count;
    }
    if (next == p) return 0;
invalid:
    PyErr_SetString(PyExc_ValueError, "terms must cover each column once in order");
    return -1;
}

static int jspec_build(jspec *J, Py_ssize_t n, PyObject *spec)
{
    PyObject *terms, *s_o, *terms2, *s2_o, *cols_o;
    memset(J, 0, sizeof(*J));
    if (!PyArg_ParseTuple(spec, "iOOOOO", &J->p, &terms, &s_o, &terms2, &s2_o, &cols_o)) return -1;
    if (row_design_build(&J->D, n, J->p, terms) < 0) return -1;
    if (terms2 != Py_None) {
	J->two = 1;
	if (row_design_build(&J->D2, n, J->p, terms2) < 0) return -1;
    }
    if (s_o != Py_None) {
	J->s = as_array(s_o, NPY_FLOAT64, 0, 1);
	if (!J->s) return -1;
	if (PyArray_SIZE(J->s) != n) { PyErr_SetString(PyExc_ValueError, "one scale per row"); return -1; }
    }
    if (s2_o != Py_None) {
	J->s2 = as_array(s2_o, NPY_FLOAT64, 0, 1);
	if (!J->s2) return -1;
	if (!J->two || PyArray_SIZE(J->s2) != n) { PyErr_SetString(PyExc_ValueError, "one scale2 per row, with terms2"); return -1; }
    }
    if (cols_o != Py_None) {
	J->cols = as_array(cols_o, NPY_INT32, 0, 1);
	if (!J->cols) return -1;
	const int *c = (const int *) PyArray_DATA(J->cols);
	for (npy_intp k = 0; k < PyArray_SIZE(J->cols); k++)
	    if (c[k] < 0 || c[k] >= J->p) { PyErr_SetString(PyExc_IndexError, "column index out of range"); return -1; }
    }
    return 0;
}

typedef struct {
    jspec *A, *B;
    int na, nb, G, T;
    Py_ssize_t n;
    const double *w;
    const int *grp, *cb;  /* cb: other columns of A (B NULL), or NULL */
    double *out;
} gram_sel_job;

/* Build the row representation within the current core allocation arena. */
static void jspec_rows(jspec *A, Py_ssize_t n, xtx_jrows *J)
{
    xtx_rows *R = xtx_rows_new(&A->D.S, XTX_ROWS_FORMULAIC, NAN, NULL, NULL);
    xtx_rows *R2 = A->two ? xtx_rows_new(&A->D2.S, XTX_ROWS_FORMULAIC, NAN, NULL, NULL) : NULL;
    xtx_jrows_init(J, R, A->s ? (const double *) PyArray_DATA(A->s) : NULL, n,
                   R2, A->s2 ? (const double *) PyArray_DATA(A->s2) : NULL, n);
}

typedef struct {
    jspec *design;
    int p, k, m, square, threads;
    Py_ssize_t n;
    const int *cols;
    const double *b, *outer;
    double *out;
} subset_job;

static void do_subset(void *v)
{
    subset_job *a = v;
    if (a->design) {
        xtx_jrows J;
        jspec_rows(a->design, a->n, &J);
        xtx_rows_quad_sel(&J, a->cols, a->k, a->b, a->outer, a->threads, a->out);
    } else {
        double *tmp = a->square ? xtx_alloc(a->p ? a->p : 1, sizeof(double)) : NULL;
        xtx_collapse(a->p, a->cols, a->k, a->b, a->m, tmp, a->out);
    }
}

static PyObject *py_subset(PyObject *args, int quad)
{
    jspec J = {0};
    subset_job job = {0};
    PyObject *spec, *cols, *b, *out = NULL;
    PyArrayObject *B = NULL, *c = NULL, *outer = NULL;
    if (quad) {
        PyObject *o;
        if (!PyArg_ParseTuple(args, "nOOOi", &job.n, &spec, &b, &o, &job.threads)) return NULL;
        if (o != Py_None) {
            outer = as_array(o, NPY_FLOAT64, 0, 1);
            if (!outer) return NULL;
            if (PyArray_SIZE(outer) != job.n) {
                PyErr_SetString(PyExc_ValueError, "one outer scale per row");
                goto done;
            }
            job.outer = PyArray_DATA(outer);
        }
        if (jspec_build(&J, job.n, spec) < 0) goto done;
        job.design = &J;
        job.threads = threads_of(job.threads);
        cols = J.cols ? (PyObject *) J.cols : Py_None;
    } else {
        if (!PyArg_ParseTuple(args, "iOOp", &job.p, &cols, &b, &job.square)) return NULL;
    }
    /* The two passes over the index map must see the same data. */
    c = (PyArrayObject *) PyArray_FromAny(cols, PyArray_DescrFromType(NPY_INT32),
                                          1, 1, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_ENSURECOPY, NULL);
    if (!c) goto done;
    B = as_array(b, NPY_FLOAT64, 1, 3);
    if (!B) goto done;
    if (job.p < 0 || PyArray_SIZE(c) > INT_MAX || PyArray_DIM(B, 1) > INT_MAX ||
        PyArray_DIM(B, 0) != PyArray_SIZE(c) ||
        ((quad || job.square) && PyArray_DIM(B, 1) != PyArray_SIZE(c))) {
        PyErr_SetString(PyExc_ValueError, "inconsistent subset dimensions");
        goto done;
    }
    job.k = (int) PyArray_SIZE(c);
    job.m = (int) PyArray_DIM(B, 1);
    job.cols = PyArray_DATA(c);
    job.b = PyArray_DATA(B);
    npy_intp dims[] = {quad ? job.n : job.p, job.square ? job.p : job.m};
    out = PyArray_EMPTY(quad ? 1 : 2, dims, NPY_DOUBLE, 1);
    if (!out) goto done;
    job.out = PyArray_DATA((PyArrayObject *) out);
    if (run_core(do_subset, &job) < 0) Py_CLEAR(out);
done:
    Py_XDECREF(c); Py_XDECREF(B); Py_XDECREF(outer);
    jspec_free(&J);
    return out;
}

static PyObject *py_quad_sel(PyObject *self, PyObject *args) { return py_subset(args, 1); }
static PyObject *py_collapse(PyObject *self, PyObject *args) { return py_subset(args, 0); }

static void do_gram_sel(void *v)
{
    gram_sel_job *a = v;
    jspec *A = a->A, *B = a->B;
    xtx_jrows JA, JB;
    jspec_rows(A, a->n, &JA);
    if (B) jspec_rows(B, a->n, &JB);
    const int *cb = B ? (B->cols ? (const int *) PyArray_DATA(B->cols) : NULL) : a->cb;
    xtx_rows_gram_sel(&JA, A->cols ? (const int *) PyArray_DATA(A->cols) : NULL, a->na,
		      B ? &JB : NULL, cb, a->nb,
		      NULL, a->n, a->w, a->grp, a->G, a->T, a->out);
}

static PyObject *py_gram_sel(PyObject *self, PyObject *args)
{
    Py_ssize_t n;
    int G, nthreads;
    PyObject *a_o, *b_o, *w_o, *grp_o, *cb_o = Py_None, *out = NULL;
    jspec A, B;
    int hasB = 0;
    PyArrayObject *w = NULL, *grp = NULL, *cb = NULL;
    if (!PyArg_ParseTuple(args, "nOOOOii|O", &n, &a_o, &b_o, &w_o, &grp_o, &G, &nthreads, &cb_o)) return NULL;
    memset(&B, 0, sizeof(B));
    if (jspec_build(&A, n, a_o) < 0) { jspec_free(&A); return NULL; }
    if (b_o != Py_None) {
	hasB = 1;
	if (jspec_build(&B, n, b_o) < 0) goto fail;
    }
    /* b None with other columns of A (cb_o): the same rows, not symmetric */
    if (!hasB && cb_o != Py_None) {
	cb = as_array(cb_o, NPY_INT32, 0, 1);
	if (!cb) goto fail;
	const int *c = (const int *) PyArray_DATA(cb);
	for (npy_intp k = 0; k < PyArray_SIZE(cb); k++)
	    if (c[k] < 0 || c[k] >= A.p) { PyErr_SetString(PyExc_IndexError, "column index out of range"); goto fail; }
    }
    if (w_o != Py_None) {
	w = as_array(w_o, NPY_FLOAT64, 0, 1);
	if (!w) goto fail;
	if (PyArray_SIZE(w) != n) { PyErr_SetString(PyExc_ValueError, "one weight per row"); goto fail; }
    }
    if (grp_o != Py_None) {
	grp = as_array(grp_o, NPY_INT32, 0, 1);
	if (!grp) goto fail;
	if (PyArray_SIZE(grp) != n) { PyErr_SetString(PyExc_ValueError, "one group per row"); goto fail; }
	if (G < 0) { PyErr_SetString(PyExc_ValueError, "G must be non-negative"); goto fail; }
    } else G = 1;
    {
	int na = A.cols ? (int) PyArray_SIZE(A.cols) : A.p;
	int nb = hasB ? (B.cols ? (int) PyArray_SIZE(B.cols) : B.p) : (cb ? (int) PyArray_SIZE(cb) : na);
	npy_intp dims3[3] = {G, nb, na}, dims2[2] = {nb, na};
	/* C order G x nb x na: each group's block is an F-ordered na x nb
	   matrix; transposed back by the caller */
	out = grp ? PyArray_EMPTY(3, dims3, NPY_FLOAT64, 0) : PyArray_EMPTY(2, dims2, NPY_FLOAT64, 0);
	if (!out) goto fail;
	gram_sel_job job = {&A, hasB ? &B : NULL, na, nb, G, threads_of(nthreads), n,
			    w ? (const double *) PyArray_DATA(w) : NULL,
			    grp ? (const int *) PyArray_DATA(grp) : NULL,
			    cb ? (const int *) PyArray_DATA(cb) : NULL,
			    (double *) PyArray_DATA((PyArrayObject *) out)};
	if (run_core(do_gram_sel, &job) < 0) goto fail;
    }
    Py_XDECREF(w); Py_XDECREF(grp); Py_XDECREF(cb);
    jspec_free(&A);
    if (hasB) jspec_free(&B);
    return out;
fail:
    Py_XDECREF(w); Py_XDECREF(grp); Py_XDECREF(cb); Py_XDECREF(out);
    jspec_free(&A);
    if (hasB) jspec_free(&B);
    return NULL;
}

/* The process that loaded the module. A process forked from it (a worker of
   multiprocessing with the start method "fork") inherits the state of GCC's
   OpenMP runtime without its threads: a parallel region would wait for them
   forever. */
static long load_pid = 0;

static long current_pid(void)
{
#ifdef _WIN32
    return 1; /* no fork() */
#else
    return (long) getpid();
#endif
}

/* Every kernel's number of threads is at most this (_options.py). */
static PyObject *py_max_threads(PyObject *self, PyObject *args)
{
#ifdef _OPENMP
    if (current_pid() != load_pid) return PyLong_FromLong(1);
    return PyLong_FromLong(omp_get_max_threads());
#else
    return PyLong_FromLong(1);
#endif
}

/* min_chunk_rows([rows]): the core's minimum rows of a reduction's chunk
   (8192), for the tests: set to `rows` when given; returns the previous
   value. */
static PyObject *py_min_chunk_rows(PyObject *self, PyObject *args)
{
    Py_ssize_t rows = -1;
    if (!PyArg_ParseTuple(args, "|n", &rows)) return NULL;
    xtx_len old = xtx_red_min_rows;
    if (rows >= 0) xtx_set_min_chunk_rows((xtx_len) rows);
    return PyLong_FromSsize_t((Py_ssize_t) old);
}

/* ------------------------------------------------------------------------
   Finished products (the contraction is in core/contract.c)
   ------------------------------------------------------------------------ */

typedef struct { const sctx *S; const double *Y; int K, T; double *o; } cxty_job;
static void do_cxty(void *v) { cxty_job *a = v; xtx_core_xty(a->S, a->Y, a->K, a->T, a->o); }
typedef struct { const sctx *S; const double *B; int K, T; double *o; } cmult_job;
static void do_cmult(void *v) { cmult_job *a = v; xtx_core_mult(a->S, a->B, a->K, a->T, a->o); }
typedef struct { const sctx *S; const double *V; double cap; int T, ok; double *o; } cquad_job;
static void do_cquad(void *v) { cquad_job *a = v; a->ok = xtx_core_quad(a->S, a->V, a->cap, a->T, a->o); }
typedef struct { const sctx *S; const double *plan, *M; size_t plan_n; int ldm, G; double *o; } cgsum_job;
static void do_cgsum(void *v)
{
    cgsum_job *a = v;
    if (a->plan) xtx_core_gsum_apply(a->S, a->plan, (xtx_len) a->plan_n, a->M, a->ldm, a->G, a->o);
    else xtx_core_gsum_contract(a->S, a->M, a->ldm, a->G, a->o);
}
typedef struct { const sctx *S; double *plan; size_t n; } cgplan_job;
static void do_cgplan(void *v)
{
    cgplan_job *a = v;
    if (a->plan) xtx_core_gsum_plan(a->S, a->plan);
    else a->n = xtx_core_gsum_plan_size(a->S) / sizeof(double);
}

/* contract_xty(n, p, terms, Y, threads): X'Y (p x K); Y None: the column sums. */
static PyObject *py_contract_xty(PyObject *self, PyObject *args)
{
    Py_ssize_t n;
    int p, nthreads, K;
    PyObject *terms, *Y_o, *out = NULL;
    PyArrayObject *Y = NULL;
    design D = {0};
    if (!PyArg_ParseTuple(args, "niOOi", &n, &p, &terms, &Y_o, &nthreads)) return NULL;
    if (design_build(&D, n, p, terms) < 0) goto fail;
    if (optional_matrix(Y_o, n, &Y, &K) < 0) goto fail;
    if (!Y) K = 1;
    npy_intp dims[2] = {p, K};
    out = PyArray_EMPTY(2, dims, NPY_FLOAT64, 1);
    if (!out) goto fail;
    {
	cxty_job job = {&D.S, Y ? (const double *) PyArray_DATA(Y) : NULL, K, threads_of(nthreads),
			(double *) PyArray_DATA((PyArrayObject *) out)};
	if (run_core(do_cxty, &job) < 0) goto fail;
    }
    Py_XDECREF(Y);
    design_free(&D);
    return out;
fail:
    Py_XDECREF(Y);
    Py_XDECREF(out);
    design_free(&D);
    return NULL;
}

/* contract_mult(n, p, terms, B, threads): X B (n x K), B p x K. */
static PyObject *py_contract_mult(PyObject *self, PyObject *args)
{
    Py_ssize_t n;
    int p, nthreads;
    PyObject *terms, *B_o, *out = NULL;
    PyArrayObject *B = NULL;
    design D = {0};
    if (!PyArg_ParseTuple(args, "niOOi", &n, &p, &terms, &B_o, &nthreads)) return NULL;
    if (design_build(&D, n, p, terms) < 0) goto fail;
    B = as_array(B_o, NPY_FLOAT64, 1, 1);
    if (!B) goto fail;
    if (PyArray_DIM(B, 0) != p) { PyErr_SetString(PyExc_ValueError, "one row of B per column of the design"); goto fail; }
    int K = PyArray_NDIM(B) == 2 ? (int) PyArray_DIM(B, 1) : 1;
    npy_intp dims[2] = {n, K};
    out = PyArray_EMPTY(2, dims, NPY_FLOAT64, 1);
    if (!out) goto fail;
    {
	cmult_job job = {&D.S, (const double *) PyArray_DATA(B), K, threads_of(nthreads),
			 (double *) PyArray_DATA((PyArrayObject *) out)};
	if (run_core(do_cmult, &job) < 0) goto fail;
    }
    Py_XDECREF(B);
    design_free(&D);
    return out;
fail:
    Py_XDECREF(B);
    Py_XDECREF(out);
    design_free(&D);
    return NULL;
}

/* contract_quad(n, p, terms, V, cap, threads): diag(X V X'), or None when
   the tables would hold more than cap doubles. */
static PyObject *py_contract_quad(PyObject *self, PyObject *args)
{
    Py_ssize_t n;
    int p, nthreads;
    double cap;
    PyObject *terms, *V_o, *out = NULL;
    PyArrayObject *V = NULL;
    design D = {0};
    if (!PyArg_ParseTuple(args, "niOOdi", &n, &p, &terms, &V_o, &cap, &nthreads)) return NULL;
    if (design_build(&D, n, p, terms) < 0) goto fail;
    V = (PyArrayObject *) PyArray_FromAny(V_o, PyArray_DescrFromType(NPY_FLOAT64), 2, 2,
					  NPY_ARRAY_ALIGNED | NPY_ARRAY_F_CONTIGUOUS, NULL);
    if (!V) goto fail;
    if (PyArray_DIM(V, 0) != p || PyArray_DIM(V, 1) != p) {
	PyErr_SetString(PyExc_ValueError, "V must be p x p");
	goto fail;
    }
    out = PyArray_EMPTY(1, &n, NPY_FLOAT64, 0);
    if (!out) goto fail;
    {
	cquad_job job = {&D.S, (const double *) PyArray_DATA(V), cap, threads_of(nthreads), 0,
			 (double *) PyArray_DATA((PyArrayObject *) out)};
	if (run_core(do_cquad, &job) < 0) goto fail;
	if (!job.ok) {
	    Py_DECREF(out);
	    out = Py_None;
	    Py_INCREF(out);
	}
    }
    Py_XDECREF(V);
    design_free(&D);
    return out;
fail:
    Py_XDECREF(V);
    Py_XDECREF(out);
    design_free(&D);
    return NULL;
}

/* contract_quad_sparse(n, p, terms): is the row kernel better than the
   tables for diag(X V X')? The same predicate as R's xtx_quad_sparse_rows(). */
static PyObject *py_contract_quad_sparse(PyObject *self, PyObject *args)
{
    Py_ssize_t n;
    int p;
    PyObject *terms;
    design D = {0};
    if (!PyArg_ParseTuple(args, "niO", &n, &p, &terms)) return NULL;
    if (design_build(&D, n, p, terms) < 0) {
	design_free(&D);
	return NULL;
    }
    int r = xtx_core_quad_sparse_rows(&D.S);
    design_free(&D);
    return PyBool_FromLong(r);
}

/* contract_gsum_plan(n, p, terms): the part of contract_gsum() that
   depends on the design only, as a float64 array (cache it per design). */
static PyObject *py_contract_gsum_plan(PyObject *self, PyObject *args)
{
    Py_ssize_t n;
    int p;
    PyObject *terms, *out = NULL;
    design D = {0};
    if (!PyArg_ParseTuple(args, "niO", &n, &p, &terms)) return NULL;
    if (design_build(&D, n, p, terms) < 0) goto fail;
    {
	cgplan_job job = {&D.S, NULL, 0};
	if (run_core(do_cgplan, &job) < 0) goto fail;
	npy_intp dims[1] = {(npy_intp) job.n};
	out = PyArray_EMPTY(1, dims, NPY_FLOAT64, 0);
	if (!out) goto fail;
	job.plan = (double *) PyArray_DATA((PyArrayObject *) out);
	if (run_core(do_cgplan, &job) < 0) goto fail;
    }
    design_free(&D);
    return out;
fail:
    Py_XDECREF(out);
    design_free(&D);
    return NULL;
}

/* contract_gsum(n, p, terms, M[, plan]): the G x p sums of the design's
   columns within groups from the Q x G matrix M of gsum(); plan: that of
   contract_gsum_plan() for the same design. */
static PyObject *py_contract_gsum(PyObject *self, PyObject *args)
{
    Py_ssize_t n;
    int p;
    PyObject *terms, *M_o, *plan_o = Py_None, *out = NULL;
    PyArrayObject *M = NULL, *plan = NULL;
    design D = {0};
    if (!PyArg_ParseTuple(args, "niOO|O", &n, &p, &terms, &M_o, &plan_o)) return NULL;
    if (design_build(&D, n, p, terms) < 0) goto fail;
    M = (PyArrayObject *) PyArray_FromAny(M_o, PyArray_DescrFromType(NPY_FLOAT64), 2, 2,
					  NPY_ARRAY_ALIGNED | NPY_ARRAY_F_CONTIGUOUS, NULL);
    if (!M) goto fail;
    if (plan_o != Py_None) {
	plan = (PyArrayObject *) PyArray_FromAny(plan_o, PyArray_DescrFromType(NPY_FLOAT64), 1, 1,
						 NPY_ARRAY_ALIGNED | NPY_ARRAY_C_CONTIGUOUS, NULL);
	if (!plan) goto fail;
    }
    npy_intp dims[2] = {PyArray_DIM(M, 1), p};
    out = PyArray_EMPTY(2, dims, NPY_FLOAT64, 1);
    if (!out) goto fail;
    {
	cgsum_job job = {&D.S, plan ? (const double *) PyArray_DATA(plan) : NULL,
			 (const double *) PyArray_DATA(M),
			 plan ? (size_t) PyArray_DIM(plan, 0) : 0, (int) PyArray_DIM(M, 0),
			 (int) PyArray_DIM(M, 1), (double *) PyArray_DATA((PyArrayObject *) out)};
	if (run_core(do_cgsum, &job) < 0) goto fail;
    }
    Py_XDECREF(M);
    Py_XDECREF(plan);
    design_free(&D);
    return out;
fail:
    Py_XDECREF(M);
    Py_XDECREF(plan);
    Py_XDECREF(out);
    design_free(&D);
    return NULL;
}

/* ------------------------------------------------------------------------
   Groupings (a2yq): grouped sums, crosstabs, lookups, nesting, codes.
   Codes are int32 arrays with values 1..G (the host's conversions are
   here, the loops in core/groups.c).
   ------------------------------------------------------------------------ */

static PyObject *grp_new_array(int nd, npy_intp *dims, int type, int fortran)
{
    return PyArray_EMPTY(nd, dims, type, fortran);
}
#define grp_ARR_DATA(o) PyArray_DATA((PyArrayObject *) (o))

typedef struct { const int *codes; npy_intp n; int G, k, nt, row_major; const double *W; double *out; } grp_gsum_job;
static void grp_do_gsum(void *v) { grp_gsum_job *a = v; xtx_group_sum(a->codes, a->n, a->G, a->k, a->W, a->row_major, a->nt, a->out); }

/* group_sum(codes, G, W, nthreads): G x k sums of the columns of W (a
   vector gives a vector of length G). */
static PyObject *py_group_sum(PyObject *self, PyObject *args)
{
    PyObject *c_o, *W_o, *out = NULL;
    int G, nt = 1;
    if (!PyArg_ParseTuple(args, "OiO|i", &c_o, &G, &W_o, &nt)) return NULL;
    int row_major = PyArray_Check(W_o) && PyArray_IS_C_CONTIGUOUS((PyArrayObject *) W_o);
    PyArrayObject *c = as_array(c_o, NPY_INT32, 0, 1), *W = as_array(W_o, NPY_FLOAT64, !row_major, 2);
    if (!c || !W) goto fail;
    if (PyArray_NDIM(c) != 1 || PyArray_DIM(W, 0) != PyArray_DIM(c, 0)) {
	PyErr_SetString(PyExc_ValueError, "non-conformable arguments");
	goto fail;
    }
    {
	int vec = PyArray_NDIM(W) == 1, k = vec ? 1 : (int) PyArray_DIM(W, 1);
	npy_intp dims[2] = {G, k};
	out = grp_new_array(vec ? 1 : 2, dims, NPY_FLOAT64, 1);
	if (!out) goto fail;
	grp_gsum_job job = {(const int *) PyArray_DATA(c), PyArray_DIM(c, 0), G, k, nt, row_major,
			(const double *) PyArray_DATA(W), (double *) grp_ARR_DATA(out)};
	if (run_core(grp_do_gsum, &job) < 0) goto fail;
    }
    Py_DECREF(c); Py_DECREF(W);
    return out;
fail:
    Py_XDECREF(c); Py_XDECREF(W); Py_XDECREF(out);
    return NULL;
}

typedef struct {
    const int *a; npy_intp n; int Ga, K, nt;
    const int *const *b; const int *Gb; const double *w;
    int **p, **j; double **x;   /* malloc'd, per crosstab; freed by the caller */
    xtx_len *nnz;
} grp_ct_job;
static void grp_do_crosstabs(void *v)
{
    grp_ct_job *s = v;
    xtx_crosstab *P = xtx_crosstab_begin(s->a, s->n, s->Ga, s->K, s->b, s->Gb, s->nt);
    for (int k = 0; k < s->K; k++) {
	s->p[k] = (int *) malloc(sizeof(int) * ((size_t) s->Ga + 1));
	if (!s->p[k]) xtx_error("cannot allocate the crosstab");
	xtx_len nnz = xtx_crosstab_count(P, k, s->p[k]);
	s->nnz[k] = nnz;
	s->j[k] = (int *) malloc(sizeof(int) * ((size_t) nnz + 1));
	s->x[k] = (double *) malloc(sizeof(double) * ((size_t) nnz + 1));
	if (!s->j[k] || !s->x[k]) xtx_error("cannot allocate the crosstab");
	xtx_crosstab_fill(P, k, s->w, s->p[k], s->j[k], s->x[k]);
    }
}

/* crosstabs(a, Ga, bs, Gbs, w, nthreads): for each b in bs, the compressed
   rows (p, j, x) of the Ga x Gb matrix of weighted counts of (a, b). */
static PyObject *py_crosstabs(PyObject *self, PyObject *args)
{
    PyObject *a_o, *bs_o, *Gb_o, *w_o = Py_None, *res = NULL;
    int Ga, nt = 1;
    if (!PyArg_ParseTuple(args, "OiOO|Oi", &a_o, &Ga, &bs_o, &Gb_o, &w_o, &nt)) return NULL;
    PyArrayObject *a = as_array(a_o, NPY_INT32, 0, 1), *w = NULL;
    PyObject *bs = PySequence_Fast(bs_o, "bs must be a sequence"), *Gbs = PySequence_Fast(Gb_o, "Gb must be a sequence");
    int K = bs ? (int) PySequence_Fast_GET_SIZE(bs) : 0;
    PyArrayObject **b = (PyArrayObject **) calloc((size_t) K + 1, sizeof(PyArrayObject *));
    const int **bp = (const int **) calloc((size_t) K + 1, sizeof(int *));
    int *Gb = (int *) calloc((size_t) K + 1, sizeof(int));
    int **p = (int **) calloc((size_t) K + 1, sizeof(int *)), **jj = (int **) calloc((size_t) K + 1, sizeof(int *));
    double **x = (double **) calloc((size_t) K + 1, sizeof(double *));
    xtx_len *nnz = (xtx_len *) calloc((size_t) K + 1, sizeof(xtx_len));
    if (!a || !bs || !Gbs || !b || !bp || !Gb || !p || !jj || !x || !nnz) {
	if (!PyErr_Occurred()) PyErr_NoMemory();
	goto done;
    }
    if (PySequence_Fast_GET_SIZE(Gbs) != K || PyArray_NDIM(a) != 1) {
	PyErr_SetString(PyExc_ValueError, "one G per code vector, and a vector of codes");
	goto done;
    }
    npy_intp n = PyArray_DIM(a, 0);
    for (int k = 0; k < K; k++) {
	b[k] = as_array(PySequence_Fast_GET_ITEM(bs, k), NPY_INT32, 0, 1);
	if (!b[k]) goto done;
	if (PyArray_NDIM(b[k]) != 1 || PyArray_DIM(b[k], 0) != n) {
	    PyErr_SetString(PyExc_ValueError, "one code per row");
	    goto done;
	}
	bp[k] = (const int *) PyArray_DATA(b[k]);
	Gb[k] = (int) PyLong_AsLong(PySequence_Fast_GET_ITEM(Gbs, k));
	if (PyErr_Occurred()) goto done;
    }
    if (w_o != Py_None) {
	w = as_array(w_o, NPY_FLOAT64, 0, 1);
	if (!w) goto done;
	if (PyArray_NDIM(w) != 1 || PyArray_DIM(w, 0) != n) {
	    PyErr_SetString(PyExc_ValueError, "one weight per row");
	    goto done;
	}
    }
    {
	grp_ct_job job = {(const int *) PyArray_DATA(a), n, Ga, K, nt, bp, Gb,
		      w ? (const double *) PyArray_DATA(w) : NULL, p, jj, x, nnz};
	int rc = run_core(grp_do_crosstabs, &job);
	if (rc < 0) goto done;
    }
    res = PyList_New(K);
    for (int k = 0; res && k < K; k++) {
	npy_intp dp = Ga + 1, dn = (npy_intp) nnz[k];
	PyObject *po = grp_new_array(1, &dp, NPY_INT32, 0), *jo = grp_new_array(1, &dn, NPY_INT32, 0),
	    *xo = grp_new_array(1, &dn, NPY_FLOAT64, 0);
	if (!po || !jo || !xo) { Py_XDECREF(po); Py_XDECREF(jo); Py_XDECREF(xo); Py_CLEAR(res); break; }
	memcpy(grp_ARR_DATA(po), p[k], sizeof(int) * (size_t) dp);
	memcpy(grp_ARR_DATA(jo), jj[k], sizeof(int) * (size_t) dn);
	memcpy(grp_ARR_DATA(xo), x[k], sizeof(double) * (size_t) dn);
	PyList_SET_ITEM(res, k, Py_BuildValue("(NNN)", po, jo, xo));
    }
done:
    for (int k = 0; k < K; k++) {
	if (b && b[k]) Py_DECREF(b[k]);
	if (p) free(p[k]);
	if (jj) free(jj[k]);
	if (x) free(x[k]);
    }
    free(b); free(bp); free(Gb); free(p); free(jj); free(x); free(nnz);
    Py_XDECREF(a); Py_XDECREF(w); Py_XDECREF(bs); Py_XDECREF(Gbs);
    return res;
}

typedef struct { const double *v; xtx_len G; int K; const int *c; npy_intp n; double *o; } grp_lk_job;
static void grp_do_lookup(void *v)
{
    grp_lk_job *a = v;
    xtx_group_lookup(a->v, a->G, a->K, a->c, a->n, NAN, a->o);
}

/* group_lookup(values, codes): values[codes], NaN outside 1..G. */
static PyObject *py_group_lookup(PyObject *self, PyObject *args)
{
    PyObject *v_o, *c_o, *out = NULL;
    if (!PyArg_ParseTuple(args, "OO", &v_o, &c_o)) return NULL;
    PyArrayObject *v = as_array(v_o, NPY_FLOAT64, 1, 1), *c = as_array(c_o, NPY_INT32, 0, 1);
    if (!v || !c) goto fail;
    if (PyArray_NDIM(c) != 1) { PyErr_SetString(PyExc_ValueError, "codes must be a vector"); goto fail; }
    {
	int mat = PyArray_NDIM(v) == 2, K = mat ? (int) PyArray_DIM(v, 1) : 1;
	npy_intp n = PyArray_DIM(c, 0), dims[2] = {n, K};
	out = grp_new_array(mat ? 2 : 1, dims, NPY_FLOAT64, 1);
	if (!out) goto fail;
	grp_lk_job job = {(const double *) PyArray_DATA(v), PyArray_DIM(v, 0), K,
		      (const int *) PyArray_DATA(c), n, (double *) grp_ARR_DATA(out)};
	if (run_core(grp_do_lookup, &job) < 0) goto fail;
    }
    Py_DECREF(v); Py_DECREF(c);
    return out;
fail:
    Py_XDECREF(v); Py_XDECREF(c); Py_XDECREF(out);
    return NULL;
}

typedef struct { const int *a, *b; npy_intp n; int Gb, res; } grp_nest_job;
static void grp_do_nested(void *v) { grp_nest_job *s = v; s->res = xtx_group_nested(s->a, s->b, s->n, s->Gb); }

/* group_nested(a, b, Gb): is b nested in a? */
static PyObject *py_group_nested(PyObject *self, PyObject *args)
{
    PyObject *a_o, *b_o;
    int Gb;
    if (!PyArg_ParseTuple(args, "OOi", &a_o, &b_o, &Gb)) return NULL;
    PyArrayObject *a = as_array(a_o, NPY_INT32, 0, 1), *b = as_array(b_o, NPY_INT32, 0, 1);
    PyObject *r = NULL;
    if (!a || !b) goto done;
    if (PyArray_NDIM(a) != 1 || PyArray_NDIM(b) != 1 || PyArray_DIM(a, 0) != PyArray_DIM(b, 0)) {
	PyErr_SetString(PyExc_ValueError, "one code per row");
	goto done;
    }
    {
	grp_nest_job job = {(const int *) PyArray_DATA(a), (const int *) PyArray_DATA(b), PyArray_DIM(a, 0), Gb, 0};
	if (run_core(grp_do_nested, &job) < 0) goto done;
	r = PyBool_FromLong(job.res);
    }
done:
    Py_XDECREF(a); Py_XDECREF(b);
    return r;
}

/* row_groups(ints, dbls, n, max_ratio): the groups of identical rows by the
   int32 key columns (a list of vectors) and the double key columns (a list
   of vectors or matrices); (map, first), both 1-based, or None when more
   than max_ratio * n distinct rows are seen. */
typedef struct {
    int nint, ndbl; const int **ic; const double **dc; npy_intp n; double ratio;
    int *map; xtx_len U; int *first; /* malloc'd copy of the first rows */
} grp_rows_job;
static void grp_do_rows(void *v)
{
    grp_rows_job *s = v;
    int *fst = NULL;
    s->U = xtx_group_rows(s->nint, s->ic, s->ndbl, s->dc, s->n, s->ratio, s->map, &fst);
    if (s->U > 0) {
	s->first = (int *) malloc(sizeof(int) * (size_t) s->U);
	if (!s->first) xtx_error("cannot allocate the first rows of the groups");
	memcpy(s->first, fst, sizeof(int) * (size_t) s->U);
    }
}

static PyObject *py_row_groups(PyObject *self, PyObject *args)
{
    PyObject *ints_o, *dbls_o, *map = NULL, *fst = NULL, *r = NULL;
    Py_ssize_t n;
    double ratio;
    if (!PyArg_ParseTuple(args, "OOnd", &ints_o, &dbls_o, &n, &ratio)) return NULL;
    PyObject *ints = PySequence_Fast(ints_o, "int32 key columns must be a list");
    PyObject *dbls = PySequence_Fast(dbls_o, "double key columns must be a list");
    PyObject *keep_arrays = PyList_New(0);
    const int **ic = NULL;
    const double **dc = NULL;
    int *first_buf = NULL;
    if (!ints || !dbls || !keep_arrays) goto done;
    Py_ssize_t ni = PySequence_Fast_GET_SIZE(ints), nd = PySequence_Fast_GET_SIZE(dbls), cap = nd;
    for (Py_ssize_t k = 0; k < nd; k++) {
	PyArrayObject *a = as_array(PySequence_Fast_GET_ITEM(dbls, k), NPY_FLOAT64, 1, 1);
	if (!a) goto done;
	if (PyArray_DIM(a, 0) != n) { Py_DECREF(a); PyErr_SetString(PyExc_ValueError, "one value per row"); goto done; }
	if (PyArray_NDIM(a) == 2) cap += PyArray_DIM(a, 1) - 1;
	if (PyList_Append(keep_arrays, (PyObject *) a) < 0) { Py_DECREF(a); goto done; }
	Py_DECREF(a);
    }
    ic = (const int **) PyMem_Malloc(sizeof(int *) * (size_t) (ni + 1));
    dc = (const double **) PyMem_Malloc(sizeof(double *) * (size_t) (cap + 1));
    if (!ic || !dc) { PyErr_NoMemory(); goto done; }
    int nc = 0;
    for (Py_ssize_t k = 0; k < nd; k++) {
	PyArrayObject *a = (PyArrayObject *) PyList_GET_ITEM(keep_arrays, k);
	npy_intp cols = PyArray_NDIM(a) == 2 ? PyArray_DIM(a, 1) : 1;
	for (npy_intp j = 0; j < cols; j++) dc[nc++] = (const double *) PyArray_DATA(a) + j * n;
    }
    for (Py_ssize_t k = 0; k < ni; k++) {
	PyArrayObject *a = as_array(PySequence_Fast_GET_ITEM(ints, k), NPY_INT32, 0, 1);
	if (!a) goto done;
	if (PyArray_NDIM(a) != 1 || PyArray_DIM(a, 0) != n) {
	    Py_DECREF(a);
	    PyErr_SetString(PyExc_ValueError, "one code per row");
	    goto done;
	}
	ic[k] = (const int *) PyArray_DATA(a);
	if (PyList_Append(keep_arrays, (PyObject *) a) < 0) { Py_DECREF(a); goto done; }
	Py_DECREF(a);
    }
    {
	npy_intp dims[1] = {n};
	map = grp_new_array(1, dims, NPY_INT32, 0);
	if (!map) goto done;
	grp_rows_job job = {(int) ni, nc, ic, dc, n, ratio, (int *) grp_ARR_DATA(map), 0, NULL};
	int rc = run_core(grp_do_rows, &job);
	first_buf = job.first;
	if (rc < 0) goto done;
	if (job.U < 0) {
	    r = Py_None;
	    Py_INCREF(r);
	    goto done;
	}
	dims[0] = (npy_intp) job.U;
	fst = grp_new_array(1, dims, NPY_INT32, 0);
	if (!fst) goto done;
	if (job.U > 0) memcpy(grp_ARR_DATA(fst), first_buf, sizeof(int) * (size_t) job.U);
	r = PyTuple_Pack(2, map, fst);
    }
done:
    free(first_buf);
    PyMem_Free(ic); PyMem_Free(dc);
    Py_XDECREF(ints); Py_XDECREF(dbls); Py_XDECREF(keep_arrays);
    Py_XDECREF(map); Py_XDECREF(fst);
    return r;
}

typedef struct {
    int kind; const void *x; npy_intp n; double maxrange; int *codes;
    int mode, G; int *counts; void *vals;   /* malloc'd, freed by the caller */
} grp_code_job;
static void grp_do_code(void *v)
{
    grp_code_job *s = v;
    size_t vs = s->kind == XTX_KIND_DOUBLE ? sizeof(double) : sizeof(int);
    double lo = 0;
    int R = 0, G;
    s->mode = xtx_code_scan(s->kind, s->x, s->n, s->maxrange, &lo, &R);
    if (s->mode == 0) return;
    if (s->mode == 1) {
	int *map = (int *) xtx_alloc((size_t) R, sizeof(int));
	G = xtx_code_direct_count(s->kind, s->x, s->n, lo, R, map);
	s->counts = (int *) malloc(sizeof(int) * ((size_t) G + 1));
	s->vals = malloc(vs * ((size_t) G + 1));
	if (!s->counts || !s->vals) xtx_error("cannot allocate the codes");
	xtx_code_direct_levels(s->kind, lo, R, map, s->counts, s->vals);
	xtx_code_direct_fill(s->kind, s->x, s->n, lo, R, G, map, s->codes);
    } else {
	xtx_len *first;
	int *cnt;
	G = xtx_code_hash(s->kind, s->x, s->n, NULL, s->codes, &first, &cnt);
	if (G < 0) { s->mode = 0; return; }
	s->counts = (int *) malloc(sizeof(int) * ((size_t) G + 1));
	s->vals = malloc(vs * ((size_t) G + 1));
	if (!s->counts || !s->vals) xtx_error("cannot allocate the codes");
	memcpy(s->counts, cnt, sizeof(int) * (size_t) G);
	for (int g = 0; g < G; g++) {
	    if (s->kind == XTX_KIND_DOUBLE) ((double *) s->vals)[g] = ((const double *) s->x)[first[g]];
	    else ((int *) s->vals)[g] = ((const int *) s->x)[first[g]];
	}
    }
    s->G = G;
}

/* group_code(x, maxrange): the codes of an integer (up to 32 bits), boolean
   or float vector without missing values: (codes, G, values, counts,
   hashed), or None for a vector with missing values.  Direct indexing
   (levels in increasing order of the values) when the values are integers
   with a range up to maxrange, else hashing (levels in order of first
   appearance). */
static PyObject *py_group_code(PyObject *self, PyObject *args)
{
    PyObject *x_o, *codes = NULL, *res = NULL;
    double maxrange;
    if (!PyArg_ParseTuple(args, "Od", &x_o, &maxrange)) return NULL;
    PyArrayObject *x = (PyArrayObject *) PyArray_FromAny(x_o, NULL, 1, 1, NPY_ARRAY_ALIGNED | NPY_ARRAY_C_CONTIGUOUS, NULL);
    if (!x) return NULL;
    PyArrayObject *y = NULL;
    char kc = PyArray_DESCR(x)->kind;
    int isint = (kc == 'b' || kc == 'i' || kc == 'u') && PyArray_ITEMSIZE(x) <= 4 && !(kc == 'u' && PyArray_ITEMSIZE(x) == 4);
    y = as_array((PyObject *) x, isint ? NPY_INT32 : NPY_FLOAT64, 0, 1);
    Py_DECREF(x);
    if (!y) return NULL;
    npy_intp n = PyArray_DIM(y, 0);
    codes = grp_new_array(1, &n, NPY_INT32, 0);
    if (!codes) { Py_DECREF(y); return NULL; }
    grp_code_job job = {isint ? XTX_KIND_INT : XTX_KIND_DOUBLE, PyArray_DATA(y), n, maxrange,
		    (int *) grp_ARR_DATA(codes), 0, 0, NULL, NULL};
    int rc = run_core(grp_do_code, &job);
    if (rc == 0 && job.mode == 0) {
	res = Py_None;
	Py_INCREF(res);
    } else if (rc == 0) {
	npy_intp G = job.G;
	PyObject *vals = grp_new_array(1, &G, isint ? NPY_INT32 : NPY_FLOAT64, 0), *cnt = grp_new_array(1, &G, NPY_INT32, 0);
	if (vals && cnt) {
	    memcpy(grp_ARR_DATA(vals), job.vals, (isint ? sizeof(int) : sizeof(double)) * (size_t) G);
	    memcpy(grp_ARR_DATA(cnt), job.counts, sizeof(int) * (size_t) G);
	    res = Py_BuildValue("(OiNNO)", codes, job.G, vals, cnt, job.mode == 2 ? Py_True : Py_False);
	} else {
	    Py_XDECREF(vals); Py_XDECREF(cnt);
	}
    }
    free(job.counts);
    free(job.vals);
    Py_DECREF(y);
    Py_DECREF(codes);
    return res;
}

typedef struct { const int *a, *b; int Ga, Gb; npy_intp n; int *codes; int G; int *first, *counts; } grp_pair_job;
static void grp_do_pair(void *v)
{
    grp_pair_job *s = v;
    int *first, *cnt;
    int G = xtx_code_pair(s->a, s->Ga, s->b, s->Gb, s->n, s->codes, &first, &cnt);
    s->first = (int *) malloc(sizeof(int) * ((size_t) G + 1));
    s->counts = (int *) malloc(sizeof(int) * ((size_t) G + 1));
    if (!s->first || !s->counts) xtx_error("cannot allocate the codes");
    memcpy(s->first, first, sizeof(int) * (size_t) G);
    memcpy(s->counts, cnt, sizeof(int) * (size_t) G);
    s->G = G;
}

/* group_code_pair(a, Ga, b, Gb): (codes, G, first row (1-based), counts) of
   the levels of the pairs (a, b), in lexicographic order. */
static PyObject *py_group_code_pair(PyObject *self, PyObject *args)
{
    PyObject *a_o, *b_o, *codes = NULL, *res = NULL;
    int Ga, Gb;
    if (!PyArg_ParseTuple(args, "OiOi", &a_o, &Ga, &b_o, &Gb)) return NULL;
    PyArrayObject *a = as_array(a_o, NPY_INT32, 0, 1), *b = as_array(b_o, NPY_INT32, 0, 1);
    if (!a || !b) goto done;
    if (PyArray_NDIM(a) != 1 || PyArray_NDIM(b) != 1 || PyArray_DIM(a, 0) != PyArray_DIM(b, 0)) {
	PyErr_SetString(PyExc_ValueError, "one code per row");
	goto done;
    }
    {
	npy_intp n = PyArray_DIM(a, 0);
	codes = grp_new_array(1, &n, NPY_INT32, 0);
	if (!codes) goto done;
	grp_pair_job job = {(const int *) PyArray_DATA(a), (const int *) PyArray_DATA(b), Ga, Gb, n,
			(int *) grp_ARR_DATA(codes), 0, NULL, NULL};
	if (run_core(grp_do_pair, &job) == 0) {
	    npy_intp G = job.G;
	    PyObject *f = grp_new_array(1, &G, NPY_INT32, 0), *c = grp_new_array(1, &G, NPY_INT32, 0);
	    if (f && c) {
		memcpy(grp_ARR_DATA(f), job.first, sizeof(int) * (size_t) G);
		memcpy(grp_ARR_DATA(c), job.counts, sizeof(int) * (size_t) G);
		res = Py_BuildValue("(OiNN)", codes, job.G, f, c);
	    } else {
		Py_XDECREF(f); Py_XDECREF(c);
	    }
	}
	free(job.first);
	free(job.counts);
    }
done:
    Py_XDECREF(a); Py_XDECREF(b); Py_XDECREF(codes);
    return res;
}

static PyObject *py_col_norms(PyObject *self, PyObject *arg)
{
    PyArrayObject *x = as_array(arg, NPY_FLOAT64, 1, 3);
    if (!x) return NULL;
    npy_intp n = PyArray_DIM(x, 0), p = PyArray_DIM(x, 1);
    PyObject *out = grp_new_array(1, &p, NPY_FLOAT64, 0);
    if (out) {
        Py_BEGIN_ALLOW_THREADS
        xtx_core_col_norms(n, p, PyArray_DATA(x), grp_ARR_DATA(out));
        Py_END_ALLOW_THREADS
    }
    Py_DECREF(x);
    return out;
}

static PyObject *py_center_rows(PyObject *self, PyObject *arg)
{
    Py_ssize_t p = PyLong_AsSsize_t(arg);
    if (PyErr_Occurred()) return NULL;
    return PyLong_FromLong(xtx_center_rows(p));
}

static PyObject *py_center_check(PyObject *self, PyObject *args)
{
    PyObject *a, *b, *c, *out = NULL;
    if (!PyArg_ParseTuple(args, "OOO", &a, &b, &c)) return NULL;
    PyArrayObject *prod = as_array(a, NPY_DOUBLE, 1, 3);
    PyArrayObject *target = as_array(b, NPY_DOUBLE, 1, 3);
    PyArrayObject *T = as_array(c, NPY_DOUBLE, 1, 3);
    if (!prod || !target || !T) goto done;
    npy_intp m = PyArray_DIM(target, 0), p = PyArray_DIM(target, 1);
    if (PyArray_DIM(prod, 0) != m || PyArray_DIM(prod, 1) != p ||
        PyArray_DIM(T, 0) != p || PyArray_DIM(T, 1) != p) {
        PyErr_SetString(PyExc_ValueError, "inconsistent QR prototype dimensions");
        goto done;
    }
    out = grp_new_array(2, PyArray_DIMS(T), NPY_DOUBLE, 1);
    if (out) {
        int ok;
        Py_BEGIN_ALLOW_THREADS
        ok = xtx_center_check(m, p, PyArray_DATA(prod), PyArray_DATA(target),
                              PyArray_DATA(T), grp_ARR_DATA(out));
        Py_END_ALLOW_THREADS
        if (!ok) Py_SETREF(out, Py_NewRef(Py_None));
    }
done:
    Py_XDECREF(prod); Py_XDECREF(target); Py_XDECREF(T);
    return out;
}

static PyObject *py_center_closed(PyObject *self, PyObject *args)
{
    PyObject *a, *b, *c, *d, *out = NULL;
    if (!PyArg_ParseTuple(args, "OOOO", &a, &b, &c, &d)) return NULL;
    PyArrayObject *K = as_array(a, NPY_DOUBLE, 1, 3);
    PyArrayObject *member = as_array(b, NPY_INT, 1, 3);
    PyArrayObject *shift = as_array(c, NPY_DOUBLE, 0, 2);
    PyArrayObject *T = as_array(d, NPY_DOUBLE, 1, 3);
    if (!K || !member || !shift || !T) goto done;
    npy_intp p = PyArray_DIM(K, 0), nv = PyArray_SIZE(shift);
    if (PyArray_DIM(K, 1) != p || PyArray_DIM(member, 0) != nv || PyArray_DIM(member, 1) != p ||
        PyArray_DIM(T, 0) != p || PyArray_DIM(T, 1) != p) {
        PyErr_SetString(PyExc_ValueError, "inconsistent QR transform dimensions");
        goto done;
    }
    out = grp_new_array(2, PyArray_DIMS(K), NPY_DOUBLE, 1);
    if (out) {
        int ok;
        Py_BEGIN_ALLOW_THREADS
        ok = xtx_center_closed(p, nv, PyArray_DATA(K), PyArray_DATA(member),
                               PyArray_DATA(shift), PyArray_DATA(T), grp_ARR_DATA(out));
        Py_END_ALLOW_THREADS
        if (!ok) Py_SETREF(out, Py_NewRef(Py_None));
    }
done:
    Py_XDECREF(K); Py_XDECREF(member); Py_XDECREF(shift); Py_XDECREF(T);
    return out;
}

/* QR rank policy and refinement (core/chol.c). */
static PyObject *py_qr_plan(PyObject *self, PyObject *args)
{
    PyObject *d, *out = NULL;
    double n, tol, minabs;
    if (!PyArg_ParseTuple(args, "Oddd", &d, &n, &tol, &minabs)) return NULL;
    PyArrayObject *dg = as_array(d, NPY_FLOAT64, 0, 1);
    if (!dg) return NULL;
    npy_intp p = PyArray_SIZE(dg);
    PyObject *hi = grp_new_array(1, &p, NPY_FLOAT64, 0);
    PyObject *dr = grp_new_array(1, &p, NPY_FLOAT64, 0);
    PyObject *lower = grp_new_array(1, &p, NPY_FLOAT64, 0);
    if (hi && dr && lower) {
        int mode = xtx_qr_plan(p, n, PyArray_DATA(dg), tol, minabs, 0,
                                grp_ARR_DATA(hi), grp_ARR_DATA(dr), grp_ARR_DATA(lower));
        out = mode ? PyTuple_Pack(3, hi, dr, mode == 2 ? lower : Py_None) : Py_NewRef(Py_None);
    }
    Py_XDECREF(hi); Py_XDECREF(dr); Py_XDECREF(lower); Py_DECREF(dg);
    return out;
}

static PyObject *py_qr_recheck(PyObject *self, PyObject *args)
{
    PyObject *d, *r, *v, *out = NULL, *dr = NULL, *taken = NULL;
    double tol;
    if (!PyArg_ParseTuple(args, "OOOd", &d, &r, &v, &tol)) return NULL;
    PyArrayObject *dg = as_array(d, NPY_FLOAT64, 0, 1);
    PyArrayObject *res = as_array(r, NPY_FLOAT64, 0, 1);
    PyArrayObject *norm = as_array(v, NPY_FLOAT64, 0, 1);
    if (!dg || !res || !norm) goto done;
    npy_intp k = PyArray_SIZE(dg);
    if (PyArray_SIZE(res) != k || PyArray_SIZE(norm) != k) {
        PyErr_SetString(PyExc_ValueError, "inconsistent QR norm lengths");
        goto done;
    }
    dr = grp_new_array(1, &k, NPY_FLOAT64, 0);
    taken = grp_new_array(1, &k, NPY_INT, 0);
    if (dr && taken) {
        int ok = xtx_qr_recheck(k, PyArray_DATA(dg), PyArray_DATA(res), PyArray_DATA(norm),
                                tol, grp_ARR_DATA(dr), grp_ARR_DATA(taken));
        out = ok ? PyTuple_Pack(2, dr, taken) : Py_NewRef(Py_None);
    }
done:
    Py_XDECREF(dg); Py_XDECREF(res); Py_XDECREF(norm);
    Py_XDECREF(dr); Py_XDECREF(taken);
    return out;
}

static PyObject *py_qr_update(PyObject *self, PyObject *args)
{
    PyObject *b_o, *db_o, *out = NULL;
    double last;
    if (!PyArg_ParseTuple(args, "OOd", &b_o, &db_o, &last)) return NULL;
    PyArrayObject *b = as_array(b_o, NPY_FLOAT64, 1, 2);
    PyArrayObject *db = as_array(db_o, NPY_FLOAT64, 1, 2);
    if (!b || !db) goto done;
    if (PyArray_NDIM(b) != 2 || PyArray_NDIM(db) != 2 ||
        PyArray_DIM(b, 0) != PyArray_DIM(db, 0) || PyArray_DIM(b, 1) != PyArray_DIM(db, 1)) {
        PyErr_SetString(PyExc_ValueError, "inconsistent QR correction dimensions");
        goto done;
    }
    PyObject *next_b = grp_new_array(2, PyArray_DIMS(b), NPY_FLOAT64, 1);
    if (next_b) {
        double size;
        Py_BEGIN_ALLOW_THREADS
        size = xtx_qr_update(PyArray_DIM(b, 0), PyArray_DIM(b, 1), PyArray_DATA(b), PyArray_DATA(db),
                             last, grp_ARR_DATA(next_b));
        Py_END_ALLOW_THREADS
        out = Py_BuildValue("(Nd)", next_b, size);
    }
done:
    Py_XDECREF(b); Py_XDECREF(db);
    return out;
}

/* chol_pivot(G, scale, tol, ties, lo, hi, lup, dres): the pivoted Cholesky
   factor of G with limited pivoting (core/chol.c).  lo and hi are p values or
   None (no suspect band); dres has p values (NaN: unknown).  Returns
   (R, rank, pivot, suspects), the last two 1-based. */
typedef struct {
    int p, ties, lup, rank, nsus;
    double tol;
    const double *G, *scale, *lo, *hi, *dres;
    double *R;
    int *pivot, *sus;
} chol_job;

static void do_chol(void *v)
{
    chol_job *a = v;
    a->rank = xtx_core_chol_pivot(a->p, a->G, a->scale, a->tol, a->ties, a->lo, a->hi, a->lup, a->dres,
				  a->R, a->pivot, a->sus, &a->nsus);
}

static PyObject *py_chol_pivot(PyObject *self, PyObject *args)
{
    PyObject *G_o, *sc_o, *lo_o, *hi_o, *dr_o, *res = NULL;
    double tol;
    int ties, lup;
    if (!PyArg_ParseTuple(args, "OOdiOOiO", &G_o, &sc_o, &tol, &ties, &lo_o, &hi_o, &lup, &dr_o)) return NULL;
    PyArrayObject *G = as_array(G_o, NPY_FLOAT64, 1, 2), *sc = as_array(sc_o, NPY_FLOAT64, 0, 1);
    PyArrayObject *dr = as_array(dr_o, NPY_FLOAT64, 0, 1), *lo = NULL, *hi = NULL;
    PyObject *Ro = NULL, *pv = NULL, *sv = NULL;
    if (!G || !sc || !dr) goto done;
    if (lo_o != Py_None && hi_o != Py_None) {
	lo = as_array(lo_o, NPY_FLOAT64, 0, 1);
	hi = as_array(hi_o, NPY_FLOAT64, 0, 1);
	if (!lo || !hi) goto done;
    }
    npy_intp p = PyArray_NDIM(G) == 2 ? PyArray_DIM(G, 0) : -1;
    if (p < 0 || PyArray_DIM(G, 1) != p || PyArray_SIZE(sc) != p || PyArray_SIZE(dr) != p ||
	(lo && (PyArray_SIZE(lo) != p || PyArray_SIZE(hi) != p))) {
	PyErr_SetString(PyExc_ValueError, "G must be p x p, with p values for scale, lo, hi and dres");
	goto done;
    }
    npy_intp d2[2] = {p, p};
    Ro = grp_new_array(2, d2, NPY_FLOAT64, 1);
    pv = grp_new_array(1, &p, NPY_INT32, 0);
    sv = grp_new_array(1, &p, NPY_INT32, 0);
    if (!Ro || !pv || !sv) goto done;
    chol_job job = {(int) p, ties, lup, 0, 0, tol, (const double *) PyArray_DATA(G),
		    (const double *) PyArray_DATA(sc), lo ? (const double *) PyArray_DATA(lo) : NULL,
		    hi ? (const double *) PyArray_DATA(hi) : NULL, (const double *) PyArray_DATA(dr),
		    (double *) grp_ARR_DATA(Ro), (int *) grp_ARR_DATA(pv), (int *) grp_ARR_DATA(sv)};
    if (run_core(do_chol, &job) < 0) goto done;
    npy_intp ns = job.nsus;
    PyObject *sus = grp_new_array(1, &ns, NPY_INT32, 0);
    if (!sus) goto done;
    memcpy(grp_ARR_DATA(sus), job.sus, sizeof(int) * (size_t) ns);
    res = Py_BuildValue("(OiOO)", Ro, job.rank, pv, sus);
    Py_DECREF(sus);
done:
    Py_XDECREF(G); Py_XDECREF(sc); Py_XDECREF(dr); Py_XDECREF(lo); Py_XDECREF(hi);
    Py_XDECREF(Ro); Py_XDECREF(pv); Py_XDECREF(sv);
    return res;
}

static PyObject *py_safe_scale(PyObject *self, PyObject *arg)
{
    PyArrayObject *x = (PyArrayObject *) PyArray_FROM_OTF(arg, NPY_FLOAT64, NPY_ARRAY_IN_ARRAY);
    if (!x) return NULL;
    int ok;
    Py_BEGIN_ALLOW_THREADS
    ok = xtx_core_safe_scale((const double *) PyArray_DATA(x), PyArray_SIZE(x));
    Py_END_ALLOW_THREADS
    Py_DECREF(x);
    return PyBool_FromLong(ok);
}

/* Range scans accept contiguous data in either storage order. */
static PyArrayObject *fold_array(PyObject *arg)
{
    PyArrayObject *x = (PyArrayObject *) PyArray_FROM_OTF(arg, NPY_FLOAT64, NPY_ARRAY_ALIGNED);
    if (!x) return NULL;
    if (!PyArray_ISONESEGMENT(x)) {
        PyArrayObject *copy = PyArray_GETCONTIGUOUS(x);
        Py_DECREF(x);
        if (!copy) return NULL;
        x = copy;
    }
    return x;
}

static PyObject *py_can_fold(PyObject *self, PyObject *args)
{
    PyObject *obj[5] = {Py_None, Py_None, Py_None, Py_None, Py_None};
    PyArrayObject *arrays[5] = {NULL};
    xtx_operand v[5] = {{NULL, 0}};
    PyObject *out = NULL;
    if (!PyArg_ParseTuple(args, "O|OOOO", obj, obj+1, obj+2, obj+3, obj+4)) return NULL;
    for (int i = 0; i < 5; i++) {
        if (obj[i] == Py_None) continue;
        arrays[i] = fold_array(obj[i]);
        if (!arrays[i]) goto done;
        v[i].v = PyArray_DATA(arrays[i]);
        v[i].n = PyArray_SIZE(arrays[i]);
    }
    int ok;
    Py_BEGIN_ALLOW_THREADS
    ok = xtx_core_can_fold(v[0], v[1], v[2], v[3], v[4]);
    Py_END_ALLOW_THREADS
    out = PyBool_FromLong(ok);
done:
    for (int i = 0; i < 5; i++) Py_XDECREF(arrays[i]);
    return out;
}

static PyObject *py_scale_product(PyObject *self, PyObject *args)
{
    PyObject *obj[3] = {NULL, NULL, Py_None};
    PyArrayObject *arrays[3] = {NULL};
    xtx_operand v[3] = {{NULL, 0}};
    PyObject *out = NULL;
    npy_intp n = 1;
    if (!PyArg_ParseTuple(args, "OO|O", obj, obj+1, obj+2)) return NULL;
    for (int i = 0; i < 3; i++) {
        if (i == 2 && obj[i] == Py_None) break;
        arrays[i] = as_array(obj[i], NPY_FLOAT64, 0, 1);
        if (!arrays[i]) goto done;
        v[i].n = PyArray_SIZE(arrays[i]);
        v[i].v = PyArray_DATA(arrays[i]);
        if (v[i].n == 1) continue;
        if (n != 1 && n != v[i].n) {
            PyErr_SetString(PyExc_ValueError, "Inconsistent scale lengths.");
            goto done;
        }
        n = v[i].n;
    }
    out = PyArray_EMPTY(1, &n, NPY_DOUBLE, 0);
    if (!out) goto done;
    Py_BEGIN_ALLOW_THREADS
    xtx_core_scale_product(v[0], v[1], v[2], n, PyArray_DATA((PyArrayObject *) out));
    Py_END_ALLOW_THREADS
done:
    for (int i = 0; i < 3; i++) Py_XDECREF(arrays[i]);
    return out;
}

static PyObject *py_safe_product(PyObject *self, PyObject *args)
{
    PyObject *arg;
    double lo = 1., hi = 1.;
    if (!PyArg_ParseTuple(args, "O|(dd)", &arg, &lo, &hi)) return NULL;
    PyArrayObject *x = fold_array(arg);
    if (!x) return NULL;
    int ok;
    Py_BEGIN_ALLOW_THREADS
    ok = xtx_core_safe_quad((const double *) PyArray_DATA(x), PyArray_SIZE(x), lo, hi);
    Py_END_ALLOW_THREADS
    Py_DECREF(x);
    return PyBool_FromLong(ok);
}

static PyObject *py_response_split(PyObject *self, PyObject *arg)
{
    PyArrayObject *y = (PyArrayObject *) PyArray_FromAny(arg, PyArray_DescrFromType(NPY_DOUBLE),
                                                        2, 2, NPY_ARRAY_IN_FARRAY, NULL);
    if (!y) return NULL;
    const double *v = (const double *) PyArray_DATA(y);
    int check;
    Py_BEGIN_ALLOW_THREADS
    check = xtx_core_response_check(v, PyArray_SIZE(y));
    Py_END_ALLOW_THREADS
    if (check <= 0) {
        Py_DECREF(y);
        if (check < 0) return PyErr_Format(PyExc_ValueError, "`y` must be finite.");
        Py_RETURN_NONE;
    }
    npy_intp n = PyArray_DIM(y, 0), k = PyArray_DIM(y, 1);
    PyObject *mask = PyArray_EMPTY(1, &k, NPY_INT, 0);
    if (!mask) { Py_DECREF(y); return NULL; }
    int *m = (int *) PyArray_DATA((PyArrayObject *) mask);
    npy_intp dims[] = {n, 0};
    Py_BEGIN_ALLOW_THREADS
    dims[1] = xtx_core_response_plan(v, n, k, m);
    Py_END_ALLOW_THREADS
    PyObject *out = PyArray_EMPTY(2, dims, NPY_DOUBLE, 1);
    if (!out) { Py_DECREF(mask); Py_DECREF(y); return NULL; }
    Py_BEGIN_ALLOW_THREADS
    xtx_core_response_split(v, n, k, m, (double *) PyArray_DATA((PyArrayObject *) out));
    Py_END_ALLOW_THREADS
    Py_DECREF(y);
    return Py_BuildValue("NN", out, mask);
}

static PyObject *py_response_restore(PyObject *self, PyObject *args)
{
    PyObject *a_o, *mask_o, *exp_o, *out = NULL;
    PyArrayObject *mask = NULL, *exp = NULL;
    if (!PyArg_ParseTuple(args, "OOO", &a_o, &mask_o, &exp_o)) return NULL;
    PyArrayObject *a = (PyArrayObject *) PyArray_FromAny(a_o, PyArray_DescrFromType(NPY_DOUBLE),
                                                        2, 2, NPY_ARRAY_IN_FARRAY, NULL);
    if (!a) return NULL;
    mask = (PyArrayObject *) PyArray_FromAny(mask_o, PyArray_DescrFromType(NPY_INT), 1, 1, NPY_ARRAY_IN_ARRAY, NULL);
    if (!mask) goto done;
    npy_intp dims[] = {PyArray_DIM(a, 0), PyArray_SIZE(mask)};
    if (exp_o != Py_None) {
        exp = (PyArrayObject *) PyArray_FROM_OTF(exp_o, NPY_INT, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST | NPY_ARRAY_ENSURECOPY);
        if (!exp) goto done;
        if (PyArray_SIZE(exp) != dims[0]) {
            PyErr_SetString(PyExc_ValueError, "Invalid QR column exponents.");
            goto done;
        }
    }
    out = PyArray_EMPTY(2, dims, NPY_DOUBLE, 1);
    if (!out) goto done;
    int ok;
    Py_BEGIN_ALLOW_THREADS
    ok = xtx_core_response_restore((const double *) PyArray_DATA(a), dims[0], PyArray_DIM(a, 1),
                                   (const int *) PyArray_DATA(mask), dims[1],
                                   exp ? (const int *) PyArray_DATA(exp) : NULL,
                                   (double *) PyArray_DATA((PyArrayObject *) out));
    Py_END_ALLOW_THREADS
    if (!ok) {
        Py_CLEAR(out);
        PyErr_SetString(PyExc_ValueError, "Invalid QR response bands.");
    }
done:
    Py_DECREF(a); Py_XDECREF(mask); Py_XDECREF(exp);
    return out;
}

/* Default to the same range for dense weighted entries as rows.c. */
static PyObject *py_in_range(PyObject *self, PyObject *args)
{
    PyObject *x_o;
    double lo = XTX_ENTRY_LO, hi = XTX_ENTRY_HI, mn, mx;
    if (PyTuple_Size(args) == 1) x_o = PyTuple_GET_ITEM(args, 0);
    else if (!PyArg_ParseTuple(args, "Odd", &x_o, &lo, &hi)) return NULL;
    PyArrayObject *x = (PyArrayObject *) PyArray_FromAny(x_o, PyArray_DescrFromType(NPY_FLOAT64), 0, 0,
							 NPY_ARRAY_ALIGNED | NPY_ARRAY_C_CONTIGUOUS, NULL);
    if (!x) return NULL;
    int ok;
    Py_BEGIN_ALLOW_THREADS
    ok = xtx_core_range_scan((const double *) PyArray_DATA(x), PyArray_SIZE(x), &mn, &mx);
    Py_END_ALLOW_THREADS
    Py_DECREF(x);
    return PyBool_FromLong(ok && !(mx > hi) && !(mn < lo));
}

/* ------------------------------------------------------------------------
   Remote designs (Kata c190): the SQL generator (core/sql.c) and the
   assembly of products from the sums a database returns (core/assemble.c).
   Everything the core reads is copied out of Python objects first into
   plain C arrays (kept in a pool freed on every path), so that the calls
   into the core run without the GIL and no Python object is touched
   inside them.  The generator's objects are malloc'ed: they are freed
   after the call, also when the core raised (xtx_error()).
   ------------------------------------------------------------------------ */

typedef struct { void **p; size_t n, cap; } pool;

static void *pool_alloc(pool *P, size_t bytes)
{
    void *q;
    if (P->n == P->cap) {
	size_t cap = P->cap ? 2 * P->cap : 64;
	void **np = (void **) realloc(P->p, cap * sizeof(void *));
	if (!np) { PyErr_NoMemory(); return NULL; }
	P->p = np;
	P->cap = cap;
    }
    q = calloc(bytes ? bytes : 1, 1);
    if (!q) { PyErr_NoMemory(); return NULL; }
    P->p[P->n++] = q;
    return q;
}

static void pool_free(pool *P)
{
    while (P->n) free(P->p[--P->n]);
    free(P->p);
    P->p = NULL;
    P->cap = 0;
}

/* A list or tuple as a fast sequence, kept alive in `keepl` (borrowed from it). */
static PyObject *seq_of(PyObject *o, PyObject *keepl, const char *what)
{
    PyObject *s = PySequence_Fast(o, what);
    if (!s) return NULL;
    if (PyList_Append(keepl, s) < 0) { Py_DECREF(s); return NULL; }
    Py_DECREF(s);
    return s;
}

static const char *str_of(PyObject *o)
{
    Py_ssize_t n;
    const char *s;
    if (!PyUnicode_Check(o)) { PyErr_SetString(PyExc_TypeError, "expected a string"); return NULL; }
    if (!(s = PyUnicode_AsUTF8AndSize(o, &n))) return NULL;
    /* (C strings end at a NUL: a name "a\0b" would be quoted as a, another column) */
    if ((Py_ssize_t) strlen(s) != n) {
	PyErr_SetString(PyExc_ValueError, "a column name or SQL text has an embedded null character");
	return NULL;
    }
    return s;
}

/* A sequence of strings as an array of C strings (borrowed). */
static const char **strings_of(pool *P, PyObject *keepl, PyObject *o, Py_ssize_t *n)
{
    PyObject *s = seq_of(o, keepl, "expected a sequence of strings");
    if (!s) return NULL;
    *n = PySequence_Fast_GET_SIZE(s);
    const char **out = (const char **) pool_alloc(P, (size_t) *n * sizeof(char *));
    if (!out) return NULL;
    for (Py_ssize_t i = 0; i < *n; i++)
	if (!(out[i] = str_of(PySequence_Fast_GET_ITEM(s, i)))) return NULL;
    return out;
}

static int *ints_of(pool *P, PyObject *keepl, PyObject *o, Py_ssize_t *n)
{
    PyObject *s = seq_of(o, keepl, "expected a sequence of integers");
    if (!s) return NULL;
    *n = PySequence_Fast_GET_SIZE(s);
    int *out = (int *) pool_alloc(P, (size_t) *n * sizeof(int));
    if (!out) return NULL;
    for (Py_ssize_t i = 0; i < *n; i++) {
	long v = PyLong_AsLong(PySequence_Fast_GET_ITEM(s, i));
	if (v == -1 && PyErr_Occurred()) return NULL;
	out[i] = (int) v;
    }
    return out;
}

static double *doubles_of(pool *P, PyObject *keepl, PyObject *o, Py_ssize_t *n)
{
    PyObject *s = seq_of(o, keepl, "expected a sequence of numbers");
    if (!s) return NULL;
    *n = PySequence_Fast_GET_SIZE(s);
    double *out = (double *) pool_alloc(P, (size_t) *n * sizeof(double));
    if (!out) return NULL;
    for (Py_ssize_t i = 0; i < *n; i++) {
	out[i] = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(s, i));
	if (out[i] == -1.0 && PyErr_Occurred()) return NULL;
    }
    return out;
}

/* The keywords: None (the list compiled into the core) or a list of words. */
typedef struct { int given, n; const char **w; xtx_sql_kw *kw; } kwset;

static int kwset_parse(kwset *K, pool *P, PyObject *keepl, PyObject *o)
{
    Py_ssize_t n;
    K->given = o != Py_None;
    K->kw = NULL;
    K->n = 0;
    K->w = NULL;
    if (!K->given) return 0;
    K->w = strings_of(P, keepl, o, &n);
    if (!K->w) return -1;
    K->n = (int) n;
    return 0;
}

/* (in the job) */
static int kwset_make(kwset *K)
{
    if (!K->given) return 1;
    K->kw = xtx_sql_kw_new(K->n, K->w);
    return K->kw != NULL;
}

typedef struct { kwset *K; int n; const char *const *x; char **out; int ok; } quote_job;
static void do_quote(void *v)
{
    quote_job *a = v;
    if (!kwset_make(a->K)) return;
    for (int i = 0; i < a->n; i++) {
	char *q = xtx_sql_quote(a->K->kw, a->x[i]);
	if (!q) return;
	a->out[i] = strdup(q);
	if (!a->out[i]) return;
    }
    a->ok = 1;
}

static PyObject *strings_to_list(char **s, int n)
{
    PyObject *out = PyList_New(n);
    if (!out) return NULL;
    for (int i = 0; i < n; i++) {
	PyObject *u = PyUnicode_FromString(s[i]);
	if (!u) { Py_DECREF(out); return NULL; }
	PyList_SET_ITEM(out, i, u);
    }
    return out;
}

static void free_strings(char **s, int n)
{
    if (!s) return;
    for (int i = 0; i < n; i++) free(s[i]);
    free(s);
}

typedef struct { int d, nc; const char *sql, *kinds; const char *const *cols; char *out; } translate_job;
static void do_translate(void *v)
{
    translate_job *a = v;
    char *q = xtx_sql_translate(a->d, a->sql, a->nc, a->cols, a->kinds);
    if (q) a->out = strdup(q);
}

/* sql_translate(dialect, sql, columns, kinds): a statement in the SQL of a database (its name); `columns`: the names
   of the Boolean and text columns of the source, and `kinds` a string with a "b" or "t" for each. */
static PyObject *py_sql_translate(PyObject *self, PyObject *args)
{
    PyObject *cols_o, *keepl = PyList_New(0), *out = NULL;
    const char *name;
    pool P = {0};
    Py_ssize_t n;
    translate_job job = {0};
    if (!keepl) return NULL;
    if (!PyArg_ParseTuple(args, "ssOs", &name, &job.sql, &cols_o, &job.kinds)) goto done;
    job.d = xtx_sql_dialect(name);
    if (job.d < 0) { PyErr_Format(PyExc_ValueError, "unknown SQL dialect '%s'", name); goto done; }
    job.cols = strings_of(&P, keepl, cols_o, &n);
    if (!job.cols) goto done;
    job.nc = (int) n;
    if (strlen(job.kinds) != (size_t) n) { PyErr_SetString(PyExc_ValueError, "one kind per column"); goto done; }
    if (run_core(do_translate, &job) < 0) goto done;
    if (!job.out) { PyErr_NoMemory(); goto done; }
    out = PyUnicode_FromString(job.out);
done:
    free(job.out);
    pool_free(&P);
    Py_DECREF(keepl);
    return out;
}

typedef struct { int dialect, groups, p; double n; const char *rows; char *out; } within_sql_job;
static void do_within_sql(void *v)
{
    within_sql_job *a = v;
    char *sql = xtx_sql_within(a->dialect, a->groups, a->p, a->rows, a->n);
    if (sql) a->out = strdup(sql);
}

static PyObject *py_sql_within(PyObject *self, PyObject *args)
{
    within_sql_job a = {0};
    const char *name;
    PyObject *out;
    if (!PyArg_ParseTuple(args, "siis|d", &name, &a.groups, &a.p, &a.rows, &a.n)) return NULL;
    a.dialect = xtx_sql_dialect(name);
    if (run_core(do_within_sql, &a) < 0) return NULL;
    if (!a.out) return PyErr_NoMemory();
    out = PyUnicode_FromString(a.out);
    free(a.out);
    return out;
}

static PyObject *py_sql_repeatable(PyObject *self, PyObject *args)
{
    const char *sql;
    int ok;
    if (!PyArg_ParseTuple(args, "s", &sql)) return NULL;
    ok = xtx_sql_repeatable(sql);
    return ok < 0 ? PyErr_NoMemory() : PyBool_FromLong(ok);
}

/* sql_fusible(sql): whether a statement can be put with others (fuse.c). */
static PyObject *py_sql_fusible(PyObject *self, PyObject *args)
{
    const char *sql;
    int ok;
    if (!PyArg_ParseTuple(args, "s", &sql)) return NULL;
    ok = xtx_sql_fusible(sql);
    return ok < 0 ? PyErr_NoMemory() : PyBool_FromLong(ok);
}

/* sql_fuse(statements, levels): the plan of several statements; `levels`: for each, the list of the numbers of levels
   of the variables of its design.  (statements to run (None: not used), requests), a request None (it is run alone) or
   (statement, folds, [(name, column, kind, null column or -1), ...], [(GROUPING() of a grouping set, which columns
   it has), ...]), numbers from 0. */
static PyObject *py_sql_fuse(PyObject *self, PyObject *args)
{
    PyObject *sql_o, *lev_o, *keepl = PyList_New(0), *out = NULL, *S = NULL, *R = NULL;
    pool P = {0};
    Py_ssize_t n;
    const char *const *sql;
    int *nlev = NULL, **lev = NULL, i, j;
    xtx_sql_fusion *f = NULL;
    if (!keepl) return NULL;
    if (!PyArg_ParseTuple(args, "OO!", &sql_o, &PyList_Type, &lev_o)) goto done;
    sql = strings_of(&P, keepl, sql_o, &n);
    if (!sql) goto done;
    if (PyList_GET_SIZE(lev_o) != n) { PyErr_SetString(PyExc_ValueError, "one list of levels per statement"); goto done; }
    nlev = (int *) calloc((size_t) n + 1, sizeof(int));
    lev = (int **) calloc((size_t) n + 1, sizeof(int *));
    if (!nlev || !lev) { PyErr_NoMemory(); goto done; }
    for (i = 0; i < n; i++) {
	PyObject *l = PyList_GET_ITEM(lev_o, i);
	if (!PyList_Check(l)) { PyErr_SetString(PyExc_TypeError, "levels: a list of lists"); goto done; }
	nlev[i] = (int) PyList_GET_SIZE(l);
	lev[i] = (int *) calloc((size_t) nlev[i] + 1, sizeof(int));
	if (!lev[i]) { PyErr_NoMemory(); goto done; }
	for (j = 0; j < nlev[i]; j++) {
	    lev[i][j] = (int) PyLong_AsLong(PyList_GET_ITEM(l, j));
	    if (PyErr_Occurred()) goto done;
	}
    }
    f = xtx_sql_fuse((int) n, sql, nlev, (const int *const *) lev);
    if (!f) { PyErr_NoMemory(); goto done; }
    S = PyList_New(0);
    R = PyList_New(0);
    if (!S || !R) goto done;
    for (i = 0; i < xtx_sql_fusion_statements(f); i++) {
	PyObject *v = Py_BuildValue("z", xtx_sql_fusion_sql(f, i));
	if (!v || PyList_Append(S, v) < 0) { Py_XDECREF(v); goto done; }
	Py_DECREF(v);
    }
    for (i = 0; i < n; i++) {
	int m = xtx_sql_fusion_columns(f, i), col, kind, null, k;
	PyObject *c, *v, *sets;
	if (xtx_sql_fusion_statement(f, i) < 0) {
	    if (PyList_Append(R, Py_None) < 0) goto done;
	    continue;
	}
	c = PyList_New(0);
	if (!c) goto done;
	for (j = 0; j < m; j++) {
	    const char *name = xtx_sql_fusion_column(f, i, j, &col, &kind, &null);
	    v = Py_BuildValue("(siii)", name, col, kind, null);
	    if (!v || PyList_Append(c, v) < 0) { Py_XDECREF(v); Py_DECREF(c); goto done; }
	    Py_DECREF(v);
	}
	sets = PyList_New(0);
	if (!sets) { Py_DECREF(c); goto done; }
	for (k = 0; k < xtx_sql_fusion_sets(f, i); k++) {
	    PyObject *in = PyList_New(m);
	    if (!in) { Py_DECREF(c); Py_DECREF(sets); goto done; }
	    for (j = 0; j < m; j++) PyList_SET_ITEM(in, j, PyBool_FromLong(xtx_sql_fusion_in_set(f, i, k, j)));
	    v = Py_BuildValue("(iN)", xtx_sql_fusion_mask(f, i, k), in);
	    if (!v || PyList_Append(sets, v) < 0) { Py_XDECREF(v); Py_DECREF(c); Py_DECREF(sets); goto done; }
	    Py_DECREF(v);
	}
	v = Py_BuildValue("(iiNN)", xtx_sql_fusion_statement(f, i), xtx_sql_fusion_folds(f, i), c, sets);
	if (!v || PyList_Append(R, v) < 0) { Py_XDECREF(v); goto done; }
	Py_DECREF(v);
    }
    out = PyTuple_Pack(2, S, R);
done:
    Py_XDECREF(S);
    Py_XDECREF(R);
    xtx_sql_fusion_free(f);
    if (lev) for (i = 0; i < n; i++) free(lev[i]);
    free(lev);
    free(nlev);
    pool_free(&P);
    Py_DECREF(keepl);
    return out;
}

/* sql_quote(keywords, names): the names as DuckDB's driver quotes identifiers. */
static PyObject *py_sql_quote(PyObject *self, PyObject *args)
{
    PyObject *kw_o, *names_o, *keepl = PyList_New(0), *out = NULL;
    pool P = {0};
    kwset K = {0};
    quote_job job = {0};
    Py_ssize_t n;
    char **res = NULL;
    if (!keepl) return NULL;
    if (!PyArg_ParseTuple(args, "OO", &kw_o, &names_o)) goto done;
    if (kwset_parse(&K, &P, keepl, kw_o) < 0) goto done;
    job.x = strings_of(&P, keepl, names_o, &n);
    if (!job.x) goto done;
    res = (char **) calloc(n > 0 ? (size_t) n : 1, sizeof(char *));
    if (!res) { PyErr_NoMemory(); goto done; }
    job.K = &K;
    job.n = (int) n;
    job.out = res;
    if (run_core(do_quote, &job) < 0) goto done;
    if (!job.ok) { PyErr_NoMemory(); goto done; }
    out = strings_to_list(res, (int) n);
done:
    if (K.kw) xtx_sql_kw_free(K.kw);
    free_strings(res, (int) n);
    pool_free(&P);
    Py_DECREF(keepl);
    return out;
}

typedef struct { int n; const int *j, *k, *u; char **out; int ok; } vname_job;
static void do_vnames(void *v)
{
    vname_job *a = v;
    for (int i = 0; i < a->n; i++) {
	char *s = xtx_sql_vname(a->j[i], a->k[i], a->u[i]);
	if (!s) return;
	a->out[i] = strdup(s);
	if (!a->out[i]) return;
    }
    a->ok = 1;
}

/* sql_vnames(j, k, u): the names in the base statement of the numeric
   columns u (from 1) of variables j with k columns each. */
static PyObject *py_sql_vnames(PyObject *self, PyObject *args)
{
    PyObject *j_o, *k_o, *u_o, *keepl = PyList_New(0), *out = NULL;
    pool P = {0};
    Py_ssize_t n, n2, n3;
    char **res = NULL;
    vname_job job = {0};
    if (!keepl) return NULL;
    if (!PyArg_ParseTuple(args, "OOO", &j_o, &k_o, &u_o)) goto done;
    job.j = ints_of(&P, keepl, j_o, &n);
    job.k = job.j ? ints_of(&P, keepl, k_o, &n2) : NULL;
    job.u = job.k ? ints_of(&P, keepl, u_o, &n3) : NULL;
    if (!job.u) goto done;
    if (n != n2 || n != n3) { PyErr_SetString(PyExc_ValueError, "j, k and u must have one length"); goto done; }
    res = (char **) calloc(n > 0 ? (size_t) n : 1, sizeof(char *));
    if (!res) { PyErr_NoMemory(); goto done; }
    job.n = (int) n;
    job.out = res;
    if (run_core(do_vnames, &job) < 0) goto done;
    if (!job.ok) { PyErr_NoMemory(); goto done; }
    out = strings_to_list(res, (int) n);
done:
    free_strings(res, (int) n);
    pool_free(&P);
    Py_DECREF(keepl);
    return out;
}

/* The description of a design for the generator, as plain arrays:
   (select, filter, n, kinds, cols, coltypes, nlevels, sql, S, M, strides,
   ncols): per variable its kind, source column (None for a numeric
   variable), type of the column, number of levels and SQL expressions;
   per part its factors S (variable ids), numeric columns M, strides and
   number of design columns. */
typedef struct {
    const char *select, *filter;
    double n;
    int nvar, npart;
    int *kind, *coltype, *nlev, *nsql, *pnS, *pnM, *pcols;
    const char **col;
    const char ***sql;
    int **pS;
    const char ***pM;
    double **pstr;
    int *pnstr;
} sqldesc;

static int sqldesc_parse(sqldesc *d, pool *P, PyObject *keepl, PyObject *o)
{
    PyObject *a = seq_of(o, keepl, "invalid design description");
    if (!a) return -1;
    if (PySequence_Fast_GET_SIZE(a) != 12) { PyErr_SetString(PyExc_ValueError, "invalid design description"); return -1; }
#define ITEM(i) PySequence_Fast_GET_ITEM(a, i)
    if (!(d->select = str_of(ITEM(0))) || !(d->filter = str_of(ITEM(1)))) return -1;
    d->n = PyFloat_AsDouble(ITEM(2));
    if (d->n == -1.0 && PyErr_Occurred()) return -1;
    Py_ssize_t nv, t;
    int *kind = ints_of(P, keepl, ITEM(3), &nv);
    if (!kind) return -1;
    PyObject *cols = seq_of(ITEM(4), keepl, "invalid columns");
    int *coltype = cols ? ints_of(P, keepl, ITEM(5), &t) : NULL;
    int *nlev = coltype ? ints_of(P, keepl, ITEM(6), &t) : NULL;
    PyObject *vsql = nlev ? seq_of(ITEM(7), keepl, "invalid expressions") : NULL;
    if (!vsql) return -1;
    if (PySequence_Fast_GET_SIZE(cols) != nv || PySequence_Fast_GET_SIZE(vsql) != nv) {
	PyErr_SetString(PyExc_ValueError, "invalid design description");
	return -1;
    }
    d->nvar = (int) nv;
    d->kind = kind;
    d->coltype = coltype;
    d->nlev = nlev;
    d->col = (const char **) pool_alloc(P, (size_t) nv * sizeof(char *));
    d->nsql = (int *) pool_alloc(P, (size_t) nv * sizeof(int));
    d->sql = (const char ***) pool_alloc(P, (size_t) nv * sizeof(char **));
    if (!d->col || !d->nsql || !d->sql) return -1;
    for (Py_ssize_t i = 0; i < nv; i++) {
	PyObject *c = PySequence_Fast_GET_ITEM(cols, i), *e = PySequence_Fast_GET_ITEM(vsql, i);
	Py_ssize_t ne = 0;
	d->col[i] = c == Py_None ? NULL : str_of(c);
	if (c != Py_None && !d->col[i]) return -1;
	d->sql[i] = e == Py_None ? NULL : strings_of(P, keepl, e, &ne);
	if (e != Py_None && !d->sql[i]) return -1;
	d->nsql[i] = (int) ne;
    }
    PyObject *pS = seq_of(ITEM(8), keepl, "invalid parts"), *pM = pS ? seq_of(ITEM(9), keepl, "invalid parts") : NULL,
	     *pst = pM ? seq_of(ITEM(10), keepl, "invalid parts") : NULL;
    if (!pst) return -1;
    int *pcols = ints_of(P, keepl, ITEM(11), &t);
    if (!pcols) return -1;
    Py_ssize_t np = PySequence_Fast_GET_SIZE(pS);
    if (PySequence_Fast_GET_SIZE(pM) != np || PySequence_Fast_GET_SIZE(pst) != np || t != np) {
	PyErr_SetString(PyExc_ValueError, "invalid design description");
	return -1;
    }
    d->npart = (int) np;
    d->pcols = pcols;
    d->pnS = (int *) pool_alloc(P, (size_t) np * sizeof(int));
    d->pnM = (int *) pool_alloc(P, (size_t) np * sizeof(int));
    d->pnstr = (int *) pool_alloc(P, (size_t) np * sizeof(int));
    d->pS = (int **) pool_alloc(P, (size_t) np * sizeof(int *));
    d->pM = (const char ***) pool_alloc(P, (size_t) np * sizeof(char **));
    d->pstr = (double **) pool_alloc(P, (size_t) np * sizeof(double *));
    if (!d->pnS || !d->pnM || !d->pnstr || !d->pS || !d->pM || !d->pstr) return -1;
    for (Py_ssize_t i = 0; i < np; i++) {
	Py_ssize_t m;
	d->pS[i] = ints_of(P, keepl, PySequence_Fast_GET_ITEM(pS, i), &m);
	if (!d->pS[i]) return -1;
	d->pnS[i] = (int) m;
	d->pM[i] = strings_of(P, keepl, PySequence_Fast_GET_ITEM(pM, i), &m);
	if (!d->pM[i]) return -1;
	d->pnM[i] = (int) m;
	d->pstr[i] = doubles_of(P, keepl, PySequence_Fast_GET_ITEM(pst, i), &m);
	if (!d->pstr[i]) return -1;
	d->pnstr[i] = (int) m;
    }
#undef ITEM
    return 0;
}

/* The generator from a description (in the job: it malloc()s, and xtx_error() may be raised later); NULL on failure. */
static xtx_sql *sqldesc_make(const sqldesc *d, const xtx_sql_kw *kw)
{
    xtx_sql *g = xtx_sql_new(kw, d->select, d->filter, d->n);
    if (!g) return NULL;
    for (int i = 0; i < d->nvar; i++)
	if (!xtx_sql_add_var(g, d->kind[i], d->col[i], d->coltype[i], d->nlev[i], d->nsql[i], d->sql[i])) {
	    xtx_sql_free(g);
	    return NULL;
	}
    for (int i = 0; i < d->npart; i++)
	if (!xtx_sql_add_part(g, d->pnS[i], d->pS[i], d->pnM[i], d->pM[i], d->pnstr[i] ? d->pstr[i] : NULL, d->pcols[i])) {
	    xtx_sql_free(g);
	    return NULL;
	}
    return g;
}

typedef struct {
    const sqldesc *d;
    kwset *K;
    int moments;
    xtx_sql_moments_req q;
    const char *group, *w;
    double cap;
    /* out: freed by the caller, whatever happened */
    xtx_sql *g;
    xtx_sqlscan *sc;
    int nst, ok;
} sql_job;

static void do_sql_request(void *v)
{
    sql_job *a = v;
    if (!kwset_make(a->K)) return;
    a->g = sqldesc_make(a->d, a->K->kw);
    if (!a->g) return;
    a->sc = a->moments ? xtx_sql_moments_scan(a->g, &a->q) : xtx_sql_colsums_scan(a->g, a->group, a->w, a->cap);
    if (!a->sc) return;
    a->nst = xtx_sqlscan_plan(a->sc);
    a->ok = a->nst >= 0;
}

static PyObject *int_list(const int *x, int n)
{
    PyObject *out = PyList_New(n);
    if (!out) return NULL;
    for (int i = 0; i < n; i++) {
	PyObject *v = PyLong_FromLong(x[i]);
	if (!v) { Py_DECREF(out); return NULL; }
	PyList_SET_ITEM(out, i, v);
    }
    return out;
}

/* The plan of a planned scan as Python objects:
   (base, [sql per statement], [masks per statement], [(stmt, col, owner) per
   item], [(role, a, b) per item], [the factor variables of each item's set]). */
static PyObject *scan_plan(xtx_sqlscan *sc, int nst)
{
    int ni = xtx_sqlscan_nitems(sc);
    PyObject *sql = PyList_New(nst), *masks = PyList_New(nst), *items = PyList_New(ni), *roles = PyList_New(ni),
	     *sets = PyList_New(ni), *out = NULL;
    if (!sql || !masks || !items || !roles || !sets) goto done;
    for (int k = 0; k < nst; k++) {
	PyObject *s = PyUnicode_FromString(xtx_sqlscan_sql(sc, k));
	PyObject *m = s ? int_list(xtx_sqlscan_mask(sc, k), xtx_sqlscan_nmask(sc, k)) : NULL;
	if (!m) { Py_XDECREF(s); goto done; }
	PyList_SET_ITEM(sql, k, s);
	PyList_SET_ITEM(masks, k, m);
    }
    for (int i = 0; i < ni; i++) {
	int stmt, col, owner, role, ra, rb;
	const int *U;
	xtx_sqlscan_item(sc, i + 1, &stmt, &col, &owner);
	xtx_sqlscan_role(sc, i + 1, &role, &ra, &rb);
	int m = xtx_sqlscan_set(sc, i + 1, &U);
	PyObject *it = Py_BuildValue("(iii)", stmt, col, owner), *ro = it ? Py_BuildValue("(iii)", role, ra, rb) : NULL,
		 *st = ro ? int_list(U, m) : NULL;
	if (!st) { Py_XDECREF(it); Py_XDECREF(ro); goto done; }
	PyList_SET_ITEM(items, i, it);
	PyList_SET_ITEM(roles, i, ro);
	PyList_SET_ITEM(sets, i, st);
    }
    out = Py_BuildValue("(sOOOOO)", xtx_sqlscan_base(sc), sql, masks, items, roles, sets);
done:
    Py_XDECREF(sql);
    Py_XDECREF(masks);
    Py_XDECREF(items);
    Py_XDECREF(roles);
    Py_XDECREF(sets);
    return out;
}

/* sql_request(keywords, description, op, request): the plan of the scan of
   a request of the generator.  op "moments": request (ys, w, wy, gram,
   sum_y, cap); "colsums": (group, w, cap).  w, wy and group may be None;
   cap None: not compressed.  See scan_plan() for the result. */
static PyObject *py_sql_request(PyObject *self, PyObject *args)
{
    PyObject *kw_o, *desc_o, *req_o, *keepl = PyList_New(0), *out = NULL;
    const char *op;
    pool P = {0};
    kwset K = {0};
    sqldesc d = {0};
    sql_job job = {0};
    if (!keepl) return NULL;
    if (!PyArg_ParseTuple(args, "OOsO", &kw_o, &desc_o, &op, &req_o)) goto done;
    if (kwset_parse(&K, &P, keepl, kw_o) < 0 || sqldesc_parse(&d, &P, keepl, desc_o) < 0) goto done;
    job.d = &d;
    job.K = &K;
    job.moments = strcmp(op, "moments") == 0;
    if (!job.moments && strcmp(op, "colsums") != 0) { PyErr_SetString(PyExc_ValueError, "unknown request"); goto done; }
    {
	PyObject *r = seq_of(req_o, keepl, "invalid request");
	if (!r) goto done;
	if (job.moments) {
	    Py_ssize_t K_;
	    PyObject *w = NULL, *wy = NULL, *cap = NULL;
	    int gram, sum_y;
	    PyObject *ys;
	    if (PySequence_Fast_GET_SIZE(r) != 6) { PyErr_SetString(PyExc_ValueError, "invalid request"); goto done; }
	    ys = PySequence_Fast_GET_ITEM(r, 0);
	    w = PySequence_Fast_GET_ITEM(r, 1);
	    wy = PySequence_Fast_GET_ITEM(r, 2);
	    gram = PyObject_IsTrue(PySequence_Fast_GET_ITEM(r, 3));
	    sum_y = PyObject_IsTrue(PySequence_Fast_GET_ITEM(r, 4));
	    cap = PySequence_Fast_GET_ITEM(r, 5);
	    if (gram < 0 || sum_y < 0) goto done;
	    job.q.ys = strings_of(&P, keepl, ys, &K_);
	    if (!job.q.ys) goto done;
	    job.q.nys = (int) K_;
	    job.q.w = w == Py_None ? NULL : str_of(w);
	    job.q.wy = wy == Py_None ? NULL : str_of(wy);
	    if ((w != Py_None && !job.q.w) || (wy != Py_None && !job.q.wy)) goto done;
	    job.q.gram = gram;
	    job.q.sum_y = sum_y;
	    job.q.cap = -1.0;
	    if (cap != Py_None) {
		job.q.cap = PyFloat_AsDouble(cap);
		if (job.q.cap == -1.0 && PyErr_Occurred()) goto done;
	    }
	} else {
	    PyObject *g, *w, *cap;
	    if (PySequence_Fast_GET_SIZE(r) != 3) { PyErr_SetString(PyExc_ValueError, "invalid request"); goto done; }
	    g = PySequence_Fast_GET_ITEM(r, 0);
	    w = PySequence_Fast_GET_ITEM(r, 1);
	    cap = PySequence_Fast_GET_ITEM(r, 2);
	    job.group = g == Py_None ? NULL : str_of(g);
	    job.w = w == Py_None ? NULL : str_of(w);
	    if ((g != Py_None && !job.group) || (w != Py_None && !job.w)) goto done;
	    job.cap = -1.0;
	    if (cap != Py_None) {
		job.cap = PyFloat_AsDouble(cap);
		if (job.cap == -1.0 && PyErr_Occurred()) goto done;
	    }
	}
    }
    {
	int rc = run_core(do_sql_request, &job);
	if (rc == 0 && !job.ok) PyErr_NoMemory();
	if (rc == 0 && job.ok) out = scan_plan(job.sc, job.nst);
    }
done:
    if (job.sc) xtx_sqlscan_free(job.sc);
    if (job.g) xtx_sql_free(job.g);
    if (K.kw) xtx_sql_kw_free(K.kw);
    pool_free(&P);
    Py_DECREF(keepl);
    return out;
}

/* ---- the assembly ---------------------------------------------------- */

typedef struct {
    pool P;
    PyObject *keep;
    xtx_rdesign D;
    xtx_ritem *it;
    int ni;
} remote;

static void remote_free(remote *R)
{
    pool_free(&R->P);
    Py_XDECREF(R->keep);
    R->keep = NULL;
}

/* A contiguous array of the given type, kept alive in R->keep; its data. */
static void *keep_array(remote *R, PyObject *o, int type, Py_ssize_t *len, int fortran)
{
    PyArrayObject *a = as_array(o, type, fortran, 1);
    if (!a) return NULL;
    if (len) *len = PyArray_SIZE(a);
    void *p = PyArray_DATA(a);
    if (PyList_Append(R->keep, (PyObject *) a) < 0) { Py_DECREF(a); return NULL; }
    Py_DECREF(a);
    return p;
}

/* The terms: a list per term of (off, count, kind, var, size, fnc, cm, C):
   the components in the order of the term (kind 0 a factor with `size`
   levels and the contrast matrix cm[c] of `fnc` columns, or no cm for a
   general term; kind 1 a numeric variable with `size` columns), `var`
   their 0-based variables, and C the contrast matrix of a general term. */
static int remote_terms(remote *R, PyObject *desc, int p, int nvar, double cap)
{
    PyObject *dl = seq_of(desc, R->keep, "invalid terms");
    if (!dl) return -1;
    Py_ssize_t nt = PySequence_Fast_GET_SIZE(dl);
    xtx_rdesign *D = &R->D;
    D->p = p;
    D->nt = (int) nt;
    D->nvar = nvar;
    D->cap = cap;
    D->ndense = D->ndirect = 0;
    D->t = (sterm *) pool_alloc(&R->P, (size_t) nt * sizeof(sterm));
    const double **C = (const double **) pool_alloc(&R->P, (size_t) nt * sizeof(double *));
    if (!D->t || !C) return -1;
    D->C = (const double *const *) C;
    size_t total = 0;
    for (Py_ssize_t t = 0; t < nt; t++) {
	PyObject *el = seq_of(PySequence_Fast_GET_ITEM(dl, t), R->keep, "invalid term");
	if (!el) return -1;
	if (PySequence_Fast_GET_SIZE(el) != 8) { PyErr_SetString(PyExc_ValueError, "invalid term"); return -1; }
	Py_ssize_t nc = PySequence_Size(PySequence_Fast_GET_ITEM(el, 2));
	if (nc < 0) return -1;
	if (nc >= SMAXC) { PyErr_SetString(PyExc_ValueError, "a term has too many variables"); return -1; }
	if (nc > 0) total += xtx_core_term_store((int) nc);
    }
    char *store = (char *) pool_alloc(&R->P, total);
    if (!store) return -1;
    for (Py_ssize_t t = 0; t < nt; t++) {
	/* (kept until the call returns, like every sequence here: a term that
	   is not a list or tuple is converted to a new list) */
	PyObject *el = seq_of(PySequence_Fast_GET_ITEM(dl, t), R->keep, "invalid term");
	if (!el) return -1;
	long off = PyLong_AsLong(PySequence_Fast_GET_ITEM(el, 0)), count = PyLong_AsLong(PySequence_Fast_GET_ITEM(el, 1));
	if ((off == -1 || count == -1) && PyErr_Occurred()) return -1;
	Py_ssize_t nc, n2;
	int *kind = ints_of(&R->P, R->keep, PySequence_Fast_GET_ITEM(el, 2), &nc);
	int *var = kind ? ints_of(&R->P, R->keep, PySequence_Fast_GET_ITEM(el, 3), &n2) : NULL;
	if (!var) return -1;
	int *size = ints_of(&R->P, R->keep, PySequence_Fast_GET_ITEM(el, 4), &n2);
	int *fnc = size ? ints_of(&R->P, R->keep, PySequence_Fast_GET_ITEM(el, 5), &n2) : NULL;
	if (!fnc) return -1;
	PyObject *cm = PySequence_Fast_GET_ITEM(el, 6), *Cm = PySequence_Fast_GET_ITEM(el, 7), *cml = NULL;
	if (cm != Py_None) {
	    cml = seq_of(cm, R->keep, "invalid contrasts");
	    if (!cml) return -1;
	}
	sterm *T = &D->t[t];
	if (nc == 0) {
	    xtx_core_term_intercept(T, (int) off);
	    T->count = (int) count;
	} else {
	    xtx_core_term_begin(T, (int) off, (int) count, (int) nc, store);
	    store += xtx_core_term_store((int) nc);
	    for (Py_ssize_t c = 0; c < nc; c++) {
		if (var[c] < 0 || var[c] >= nvar) {
		    PyErr_SetString(PyExc_ValueError, "a term has a variable the design does not have");
		    return -1;
		}
		if (kind[c] == 0) {
		    const double *m = NULL;
		    if (cml && PyTuple_Check(PySequence_Fast_GET_ITEM(cml, c))) {
			/* (map, ncols): an index map */
			PyObject *mo = PySequence_Fast_GET_ITEM(cml, c);
			Py_ssize_t ml = 0;
			const int *mp = PyTuple_GET_SIZE(mo) == 2
			    ? (const int *) keep_array(R, PyTuple_GET_ITEM(mo, 0), NPY_INT32, &ml, 0) : NULL;
			if (!mp) {
			    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid contrast map");
			    return -1;
			}
			int bad = ml != size[c];
			for (Py_ssize_t a = 0; a < ml && !bad; a++) bad = mp[a] >= fnc[c];
			if (bad) { PyErr_SetString(PyExc_ValueError, "invalid contrast map"); return -1; }
			xtx_core_term_factor_map(T, var[c], 1, NULL, 0, mp, size[c], fnc[c]);
			continue;
		    }
		    if (cml) {
			PyObject *mo = PySequence_Fast_GET_ITEM(cml, c);
			if (mo != Py_None) {
			    m = (const double *) keep_array(R, mo, NPY_FLOAT64, NULL, 1);
			    if (!m) return -1;
			}
		    }
		    xtx_core_term_factor(T, var[c], 1, NULL, 0, m, size[c], fnc[c]);
		} else {
		    xtx_core_term_numeric(T, var[c], NULL, size[c]);
		}
	    }
	    xtx_core_term_end(T);
	}
	C[t] = NULL;
	if (Cm != Py_None) {
	    C[t] = (const double *) keep_array(R, Cm, NPY_FLOAT64, NULL, 1);
	    if (!C[t]) return -1;
	}
    }
    return 0;
}

/* The items: (t1, u1, t2, u2, k, vars, codes, grp, m): the terms (0-based)
   and numeric products, the response, the variables whose codes the cells
   carry and their (1-based) codes, the group of each cell (0-based) or
   None, and the sums. */
static int remote_items(remote *R, PyObject *items, int nvar)
{
    PyObject *il = seq_of(items, R->keep, "invalid items");
    if (!il) return -1;
    Py_ssize_t ni = PySequence_Fast_GET_SIZE(il);
    R->ni = (int) ni;
    R->it = (xtx_ritem *) pool_alloc(&R->P, (size_t) ni * sizeof(xtx_ritem));
    if (!R->it) return -1;
    for (Py_ssize_t j = 0; j < ni; j++) {
	PyObject *el = seq_of(PySequence_Fast_GET_ITEM(il, j), R->keep, "invalid item");
	if (!el) return -1;
	if (PySequence_Fast_GET_SIZE(el) != 9) { PyErr_SetString(PyExc_ValueError, "invalid item"); return -1; }
	xtx_ritem *x = &R->it[j];
	long v[5];
	for (int q = 0; q < 5; q++) {
	    v[q] = PyLong_AsLong(PySequence_Fast_GET_ITEM(el, q));
	    if (v[q] == -1 && PyErr_Occurred()) return -1;
	}
	x->t1 = (int) v[0]; x->u1 = (int) v[1]; x->t2 = (int) v[2]; x->u2 = (int) v[3]; x->k = (int) v[4];
	Py_ssize_t nv, len;
	int *vars = ints_of(&R->P, R->keep, PySequence_Fast_GET_ITEM(el, 5), &nv);
	if (!vars) return -1;
	PyObject *codes = seq_of(PySequence_Fast_GET_ITEM(el, 6), R->keep, "invalid codes");
	if (!codes) return -1;
	if (PySequence_Fast_GET_SIZE(codes) != nv) { PyErr_SetString(PyExc_ValueError, "invalid item"); return -1; }
	const double *m = (const double *) keep_array(R, PySequence_Fast_GET_ITEM(el, 8), NPY_FLOAT64, &len, 0);
	if (!m) return -1;
	x->n = len;
	x->m = m;
	const int **code = (const int **) pool_alloc(&R->P, (size_t) (nvar > 0 ? nvar : 1) * sizeof(int *));
	if (!code) return -1;
	for (Py_ssize_t c = 0; c < nv; c++) {
	    Py_ssize_t cl;
	    if (vars[c] < 0 || vars[c] >= nvar) {
		PyErr_SetString(PyExc_ValueError, "a cell has a variable the design does not have");
		return -1;
	    }
	    code[vars[c]] = (const int *) keep_array(R, PySequence_Fast_GET_ITEM(codes, c), NPY_INT32, &cl, 0);
	    if (!code[vars[c]]) return -1;
	    if (cl != len) { PyErr_SetString(PyExc_ValueError, "the codes of the cells do not match their sums"); return -1; }
	}
	x->code = code;
	PyObject *g = PySequence_Fast_GET_ITEM(el, 7);
	x->grp = NULL;
	if (g != Py_None) {
	    Py_ssize_t gl;
	    x->grp = (const int *) keep_array(R, g, NPY_INT32, &gl, 0);
	    if (!x->grp) return -1;
	    if (gl != len) { PyErr_SetString(PyExc_ValueError, "the groups of the cells do not match their sums"); return -1; }
	}
    }
    return 0;
}

static int remote_open(remote *R)
{
    memset(R, 0, sizeof *R);
    R->keep = PyList_New(0);
    return R->keep ? 0 : -1;
}

typedef struct { remote *R; int K, G; double *out; } rjob;
static void do_rgram(void *v) { rjob *a = v; xtx_core_remote_gram(&a->R->D, a->R->ni, a->R->it, a->out); }
static void do_rxty(void *v) { rjob *a = v; xtx_core_remote_xty(&a->R->D, a->K, a->R->ni, a->R->it, a->out); }
static void do_rgsum(void *v) { rjob *a = v; xtx_core_remote_gsum(&a->R->D, a->G, a->R->ni, a->R->it, a->out); }

/* remote_gram(terms, items, p, nvar, cap) -> (X'WX (p x p), tables built, pairs added cell by cell);
   remote_xty(terms, items, p, nvar, K, cap) -> (p x K, ...);
   remote_gsum(terms, items, p, nvar, G, cap) -> (G x p, ...). */
static PyObject *remote_product(PyObject *args, int which)
{
    PyObject *terms, *items, *out = NULL, *res = NULL;
    int p, nvar, K = 0;
    double cap;
    remote R;
    if (remote_open(&R) < 0) return NULL;
    if (which == 0 ? !PyArg_ParseTuple(args, "OOiid", &terms, &items, &p, &nvar, &cap)
		   : !PyArg_ParseTuple(args, "OOiiid", &terms, &items, &p, &nvar, &K, &cap)) goto done;
    if (remote_terms(&R, terms, p, nvar, cap) < 0 || remote_items(&R, items, nvar) < 0) goto done;
    {
	npy_intp dims[2] = {which == 2 ? K : p, which == 0 ? p : which == 1 ? K : p};
	out = PyArray_EMPTY(2, dims, NPY_FLOAT64, 1);
	if (!out) goto done;
	rjob job = {&R, K, K, (double *) PyArray_DATA((PyArrayObject *) out)};
	if (run_core(which == 0 ? do_rgram : which == 1 ? do_rxty : do_rgsum, &job) < 0) goto done;
    }
    res = Py_BuildValue("(Onn)", out, (Py_ssize_t) R.D.ndense, (Py_ssize_t) R.D.ndirect);
done:
    Py_XDECREF(out);
    remote_free(&R);
    return res;
}

static PyObject *py_remote_gram(PyObject *self, PyObject *args) { return remote_product(args, 0); }
static PyObject *py_remote_xty(PyObject *self, PyObject *args) { return remote_product(args, 1); }
static PyObject *py_remote_gsum(PyObject *self, PyObject *args) { return remote_product(args, 2); }

typedef struct {
    int p, K, G, nna, naw;
    const int *nacol, *ymiss, *gna;
    double *xtx, *xty, *yty, *out;
} najob;
static void do_rna(void *v)
{
    najob *a = v;
    xtx_core_remote_na(a->p, a->K, a->nacol, a->nna, a->ymiss, a->naw, NAN, a->xtx, a->xty, a->yty);
}
static void do_rna_gsum(void *v)
{
    najob *a = v;
    xtx_core_remote_na_gsum(a->G, a->p, a->nacol, a->nna, a->gna, a->naw, NAN, a->out);
}

/* A float64 copy of a matrix in Fortran order (a new reference), None for None. */
static PyArrayObject *copy_matrix(PyObject *o)
{
    return (PyArrayObject *) PyArray_FromAny(o, PyArray_DescrFromType(NPY_FLOAT64), 0, 0,
					     NPY_ARRAY_F_CONTIGUOUS | NPY_ARRAY_ENSURECOPY | NPY_ARRAY_ALIGNED, NULL);
}

/* remote_na(xtx, xty, yty, cols, ymiss, naw, p, K) -> (xtx, xty, yty): copies with the rules for
   missing values applied (cols: 0-based columns with a missing value; ymiss: a flag per response). */
static PyObject *py_remote_na(PyObject *self, PyObject *args)
{
    PyObject *a[3], *cols_o, *ym_o, *keepl = PyList_New(0), *out = NULL;
    PyArrayObject *c[3] = {NULL, NULL, NULL};
    int naw, p, K;
    pool P = {0};
    najob job = {0};
    Py_ssize_t nna, nym;
    if (!keepl) return NULL;
    if (!PyArg_ParseTuple(args, "OOOOOpii", &a[0], &a[1], &a[2], &cols_o, &ym_o, &naw, &p, &K)) goto done;
    job.nacol = ints_of(&P, keepl, cols_o, &nna);
    job.ymiss = job.nacol ? ints_of(&P, keepl, ym_o, &nym) : NULL;
    if (!job.ymiss) goto done;
    if (nym < K) { PyErr_SetString(PyExc_ValueError, "one flag per response"); goto done; }
    for (int i = 0; i < 3; i++) {
	if (a[i] == Py_None) continue;
	c[i] = copy_matrix(a[i]);
	if (!c[i]) goto done;
	if (PyArray_NDIM(c[i]) != 2 || PyArray_DIM(c[i], 0) != (i == 2 ? K : p) ||
	    PyArray_DIM(c[i], 1) != (i == 0 ? p : K)) {
	    PyErr_SetString(PyExc_ValueError, "unexpected shape");
	    goto done;
	}
    }
    for (Py_ssize_t i = 0; i < nna; i++)
	if (((int *) job.nacol)[i] < 0 || ((int *) job.nacol)[i] >= p) {
	    PyErr_SetString(PyExc_ValueError, "column out of range");
	    goto done;
	}
    job.p = p; job.K = K; job.nna = (int) nna; job.naw = naw;
    job.xtx = c[0] ? (double *) PyArray_DATA(c[0]) : NULL;
    job.xty = c[1] ? (double *) PyArray_DATA(c[1]) : NULL;
    job.yty = c[2] ? (double *) PyArray_DATA(c[2]) : NULL;
    if (run_core(do_rna, &job) < 0) goto done;
    out = PyTuple_New(3);
    if (!out) goto done;
    for (int i = 0; i < 3; i++) {
	PyObject *o = c[i] ? (PyObject *) c[i] : Py_None;
	Py_INCREF(o);
	PyTuple_SET_ITEM(out, i, o);
    }
done:
    for (int i = 0; i < 3; i++) Py_XDECREF(c[i]);
    pool_free(&P);
    Py_DECREF(keepl);
    return out;
}

/* remote_na_gsum(sums, cols, gna, naw) -> a copy of the (G x p) sums with the rules for missing
   values applied: cols the 0-based columns with a missing value, gna a flag per group (None: all). */
static PyObject *py_remote_na_gsum(PyObject *self, PyObject *args)
{
    PyObject *s_o, *cols_o, *gna_o, *keepl = PyList_New(0), *out = NULL;
    PyArrayObject *s = NULL;
    int naw;
    pool P = {0};
    najob job = {0};
    Py_ssize_t nna, ng;
    if (!keepl) return NULL;
    if (!PyArg_ParseTuple(args, "OOOp", &s_o, &cols_o, &gna_o, &naw)) goto done;
    s = copy_matrix(s_o);
    if (!s) goto done;
    if (PyArray_NDIM(s) != 2) { PyErr_SetString(PyExc_ValueError, "expected a matrix"); goto done; }
    job.G = (int) PyArray_DIM(s, 0);
    job.p = (int) PyArray_DIM(s, 1);
    job.nacol = ints_of(&P, keepl, cols_o, &nna);
    if (!job.nacol) goto done;
    for (Py_ssize_t i = 0; i < nna; i++)
	if (job.nacol[i] < 0 || job.nacol[i] >= job.p) { PyErr_SetString(PyExc_ValueError, "column out of range"); goto done; }
    if (gna_o != Py_None) {
	job.gna = ints_of(&P, keepl, gna_o, &ng);
	if (!job.gna) goto done;
	if (ng != job.G) { PyErr_SetString(PyExc_ValueError, "one flag per group"); goto done; }
    }
    job.nna = (int) nna;
    job.naw = naw;
    job.out = (double *) PyArray_DATA(s);
    if (run_core(do_rna_gsum, &job) < 0) goto done;
    out = (PyObject *) s;
    s = NULL;
done:
    Py_XDECREF(s);
    pool_free(&P);
    Py_DECREF(keepl);
    return out;
}

/* ---- 0hc1: compressed queries (cells, estimate) ---- */

typedef struct { kwset *K; const char *select, *base_table, *filter; double n; int ndbl, nkeys, ngroup;
		 const char *const *dbl, *const *keys, *const *group; char *sample, *patterns; int ok; } est_job;
static void do_est(void *v)
{
    est_job *a = v;
    char *s;
    if (!kwset_make(a->K)) return;
    if (a->ndbl) {
	s = xtx_sql_est_sample(a->K->kw, a->select, a->base_table, a->n, a->ndbl, a->dbl, a->filter);
	if (!s || !(a->sample = strdup(s))) return;
    }
    s = xtx_sql_est_patterns(a->K->kw, a->select, a->filter, a->nkeys, a->keys, a->ngroup, a->group);
    if (!s || !(a->patterns = strdup(s))) return;
    a->ok = 1;
}

/* sql_estimate(keywords, select, base_table, n, dbl, filter, keys, group) -> (sample or None, patterns): the
   statements of the estimate of compressed products (the sample of the DOUBLE key columns `dbl`, if any, and
   the number of patterns).  base_table may be None. */
static PyObject *py_sql_estimate(PyObject *self, PyObject *args)
{
    PyObject *kw_o, *dbl_o, *keys_o, *group_o, *bt_o, *keepl = PyList_New(0), *out = NULL;
    const char *select, *filter;
    pool P = {0};
    kwset K = {0};
    est_job job = {0};
    Py_ssize_t nd, nk, ng;
    if (!keepl) return NULL;
    if (!PyArg_ParseTuple(args, "OsOdOsOO", &kw_o, &select, &bt_o, &job.n, &dbl_o, &filter, &keys_o, &group_o)) goto done;
    if (kwset_parse(&K, &P, keepl, kw_o) < 0) goto done;
    job.select = select;
    job.filter = filter;
    job.base_table = bt_o == Py_None ? NULL : str_of(bt_o);
    if (bt_o != Py_None && !job.base_table) goto done;
    job.dbl = strings_of(&P, keepl, dbl_o, &nd);
    job.keys = job.dbl ? strings_of(&P, keepl, keys_o, &nk) : NULL;
    job.group = job.keys ? strings_of(&P, keepl, group_o, &ng) : NULL;
    if (!job.group) goto done;
    job.ndbl = (int) nd;
    job.nkeys = (int) nk;
    job.ngroup = (int) ng;
    job.K = &K;
    {
	int rc = run_core(do_est, &job);
	if (rc < 0) goto done;
	if (!job.ok) { PyErr_NoMemory(); goto done; }
	out = Py_BuildValue("(zs)", job.sample, job.patterns);
    }
done:
    free(job.sample);
    free(job.patterns);
    if (K.kw) xtx_sql_kw_free(K.kw);
    pool_free(&P);
    Py_DECREF(keepl);
    return out;
}

/* ---- 6099: predictions of a remote design (X B as SQL) ---- */

typedef struct {
    const sqldesc *d;
    kwset *K;
    int nvar, npart, select, Kc, p;
    const int *is_enum, *nlev, *ndict;
    const char *const **lev, *const **dict;
    int *Lt, *ncol;
    const int **L;
    const double **C;
    const int **map;          /* per part: an index map for C (C NULL), or NULL */
    const int **cols;
    const double *B;
    /* out: freed by the caller, whatever happened */
    char **expr, *joins;
    xtx_sql *g;
    xtx_sqlpred *q;
    int rc;
} pred_job;

static void do_sql_predict(void *v)
{
    pred_job *a = v;
    xtx_sqlpred *q;
    a->rc = -1;
    if (!kwset_make(a->K)) return;
    /* (kept in the job: freed by the caller also when the core raised) */
    a->g = sqldesc_make(a->d, a->K->kw);
    if (a->g) a->q = xtx_sqlpred_new(a->g, a->select);
    q = a->q;
    if (q) {
	int ok = 1;
	for (int j = 0; j < a->nvar && ok; j++)
	    if (!xtx_sqlpred_levels(q, j + 1, a->nlev[j], a->lev[j], a->is_enum[j], a->ndict[j], a->dict[j])) ok = 0;
	for (int t = 0; t < a->npart && ok; t++)
	    if (a->L[t] && !(a->map[t] ? xtx_sqlpred_part_map(q, t + 1, a->Lt[t], a->L[t], a->map[t], a->cols[t])
			     : xtx_sqlpred_part(q, t + 1, a->Lt[t], a->L[t], a->C[t], a->cols[t]))) ok = 0;
	if (ok) a->rc = xtx_sqlpred_build(q, a->Kc, a->p, a->B);
	if (a->rc == 0) {
	    for (int k = 0; k < a->Kc; k++) {
		a->expr[k] = strdup(xtx_sqlpred_expr(q, k));
		if (!a->expr[k]) { a->rc = -1; break; }
	    }
	    a->joins = strdup(xtx_sqlpred_joins(q));
	    if (!a->joins) a->rc = -1;
	}
    }
}

/* sql_predict(keywords, description, levels, is_enum, dict, L, C, cols, B, select) -> (expressions, joins):
   X B as SQL for the rows of the source (xtx_sqlpred_*()).  levels, is_enum and dict have one entry per variable
   (levels and dict: a list of strings or None); L, C and cols one per part (None for a part without columns): the
   levels of each factor, the contrasts (levels x columns) and the 1-based rows of B of the columns; B is p x K. */
static PyObject *py_sql_predict(PyObject *self, PyObject *args)
{
    PyObject *kw_o, *desc_o, *lev_o, *enum_o, *dict_o, *L_o, *C_o, *cols_o, *B_o, *sel_o, *keepl = PyList_New(0),
	     *out = NULL;
    pool P = {0};
    kwset K = {0};
    sqldesc d = {0};
    pred_job job = {0};
    PyArrayObject *B = NULL;
    if (!keepl) return NULL;
    if (!PyArg_ParseTuple(args, "OOOOOOOOOO", &kw_o, &desc_o, &lev_o, &enum_o, &dict_o, &L_o, &C_o, &cols_o, &B_o,
			  &sel_o)) goto done;
    if (kwset_parse(&K, &P, keepl, kw_o) < 0 || sqldesc_parse(&d, &P, keepl, desc_o) < 0) goto done;
    {
	Py_ssize_t nv = d.nvar, np = d.npart, n;
	PyObject *lev = seq_of(lev_o, keepl, "invalid levels"), *en = lev ? seq_of(enum_o, keepl, "invalid types") : NULL,
		 *dc = en ? seq_of(dict_o, keepl, "invalid dictionaries") : NULL,
		 *Ls = dc ? seq_of(L_o, keepl, "invalid parts") : NULL, *Cs = Ls ? seq_of(C_o, keepl, "invalid parts") : NULL,
		 *cl = Cs ? seq_of(cols_o, keepl, "invalid parts") : NULL;
	int sel = PyObject_IsTrue(sel_o);
	if (!cl || sel < 0) goto done;
	if (PySequence_Fast_GET_SIZE(lev) != nv || PySequence_Fast_GET_SIZE(en) != nv ||
	    PySequence_Fast_GET_SIZE(dc) != nv || PySequence_Fast_GET_SIZE(Ls) != np ||
	    PySequence_Fast_GET_SIZE(Cs) != np || PySequence_Fast_GET_SIZE(cl) != np) {
	    PyErr_SetString(PyExc_ValueError, "invalid description of the design for the predictions");
	    goto done;
	}
	job.nvar = (int) nv;
	job.npart = (int) np;
	job.select = sel;
	job.is_enum = (const int *) pool_alloc(&P, (size_t) nv * sizeof(int));
	job.nlev = (const int *) pool_alloc(&P, (size_t) nv * sizeof(int));
	job.ndict = (const int *) pool_alloc(&P, (size_t) nv * sizeof(int));
	job.lev = (const char *const **) pool_alloc(&P, (size_t) nv * sizeof(char **));
	job.dict = (const char *const **) pool_alloc(&P, (size_t) nv * sizeof(char **));
	job.Lt = (int *) pool_alloc(&P, (size_t) np * sizeof(int));
	job.ncol = (int *) pool_alloc(&P, (size_t) np * sizeof(int));
	job.L = (const int **) pool_alloc(&P, (size_t) np * sizeof(int *));
	job.C = (const double **) pool_alloc(&P, (size_t) np * sizeof(double *));
	job.map = (const int **) pool_alloc(&P, (size_t) np * sizeof(int *));
	job.cols = (const int **) pool_alloc(&P, (size_t) np * sizeof(int *));
	if (!job.is_enum || !job.nlev || !job.ndict || !job.lev || !job.dict || !job.Lt || !job.ncol || !job.L || !job.C ||
	    !job.map || !job.cols) goto done;
	for (Py_ssize_t j = 0; j < nv; j++) {
	    PyObject *l = PySequence_Fast_GET_ITEM(lev, j), *dj = PySequence_Fast_GET_ITEM(dc, j);
	    int e = PyObject_IsTrue(PySequence_Fast_GET_ITEM(en, j));
	    if (e < 0) goto done;
	    ((int *) job.is_enum)[j] = e;
	    ((const char *const **) job.lev)[j] = l == Py_None ? NULL : strings_of(&P, keepl, l, &n);
	    if (l != Py_None && !job.lev[j]) goto done;
	    ((int *) job.nlev)[j] = l == Py_None ? 0 : (int) n;
	    ((const char *const **) job.dict)[j] = dj == Py_None ? NULL : strings_of(&P, keepl, dj, &n);
	    if (dj != Py_None && !job.dict[j]) goto done;
	    ((int *) job.ndict)[j] = dj == Py_None ? 0 : (int) n;
	}
	for (Py_ssize_t t = 0; t < np; t++) {
	    PyObject *l = PySequence_Fast_GET_ITEM(Ls, t), *c = PySequence_Fast_GET_ITEM(Cs, t),
		     *k = PySequence_Fast_GET_ITEM(cl, t);
	    if (l == Py_None) continue;
	    job.L[t] = ints_of(&P, keepl, l, &n);
	    if (!job.L[t]) goto done;
	    if (PyTuple_Check(c)) {
		/* (map, ncols): an index map of the part's rows */
		PyObject *mo;
		int nc;
		if (!PyArg_ParseTuple(c, "Oi", &mo, &nc)) goto done;
		PyArrayObject *Ma = as_array(mo, NPY_INT32, 0, 1);
		if (!Ma) goto done;
		if (PyList_Append(keepl, (PyObject *) Ma) < 0) { Py_DECREF(Ma); goto done; }
		Py_DECREF(Ma);
		if (PyArray_NDIM(Ma) != 1) { PyErr_SetString(PyExc_ValueError, "invalid contrast map"); goto done; }
		job.Lt[t] = (int) PyArray_DIM(Ma, 0);
		job.map[t] = (const int *) PyArray_DATA(Ma);
		job.cols[t] = ints_of(&P, keepl, k, &n);
		if (!job.cols[t]) goto done;
		if (n != nc) { PyErr_SetString(PyExc_ValueError, "one row of B per column of a part"); goto done; }
		continue;
	    }
	    PyArrayObject *Ca = as_array(c, NPY_FLOAT64, 1, 2);
	    if (!Ca) goto done;
	    if (PyList_Append(keepl, (PyObject *) Ca) < 0) { Py_DECREF(Ca); goto done; }
	    Py_DECREF(Ca);
	    if (PyArray_NDIM(Ca) != 2) { PyErr_SetString(PyExc_ValueError, "the contrasts of a part must be a matrix"); goto done; }
	    job.Lt[t] = (int) PyArray_DIM(Ca, 0);
	    job.C[t] = (const double *) PyArray_DATA(Ca);
	    job.cols[t] = ints_of(&P, keepl, k, &n);
	    if (!job.cols[t]) goto done;
	    if (n != PyArray_DIM(Ca, 1)) { PyErr_SetString(PyExc_ValueError, "one row of B per column of a part"); goto done; }
	}
	B = as_array(B_o, NPY_FLOAT64, 1, 2);
	if (!B) goto done;
	if (PyArray_NDIM(B) != 2) { PyErr_SetString(PyExc_ValueError, "B must be a matrix"); goto done; }
	job.p = (int) PyArray_DIM(B, 0);
	job.Kc = (int) PyArray_DIM(B, 1);
	job.B = (const double *) PyArray_DATA(B);
	job.expr = (char **) calloc(job.Kc > 0 ? (size_t) job.Kc : 1, sizeof(char *));
	if (!job.expr) { PyErr_NoMemory(); goto done; }
    }
    job.d = &d;
    job.K = &K;
    {
	int rc = run_core(do_sql_predict, &job);
	if (rc == 0 && job.rc == -2) PyErr_SetString(PyExc_ValueError, "incomplete description of the design for the predictions");
	else if (rc == 0 && job.rc != 0) PyErr_NoMemory();
	else if (rc == 0) {
	    PyObject *ex = strings_to_list(job.expr, job.Kc);
	    if (ex) out = Py_BuildValue("(Os)", ex, job.joins);
	    Py_XDECREF(ex);
	}
    }
done:
    if (job.q) xtx_sqlpred_free(job.q);
    if (job.g) xtx_sql_free(job.g);
    free_strings(job.expr, job.Kc);
    free(job.joins);
    Py_XDECREF(B);
    if (K.kw) xtx_sql_kw_free(K.kw);
    pool_free(&P);
    Py_DECREF(keepl);
    return out;
}

typedef struct { int G, p, np; const xtx_cellpart *part; double *X; } cdjob;
static void do_cell_design(void *v) { cdjob *a = v; xtx_core_cell_design(a->G, a->p, a->np, a->part, NAN, a->X); }

static PyObject *py_graph_stages(PyObject *self, PyObject *args)
{
    int n;
    PyArrayObject *graph, *out;
    npy_intp size;
    if (!PyArg_ParseTuple(args, "iO!", &n, &PyArray_Type, &graph)) return NULL;
    if (PyArray_TYPE(graph) != NPY_INT || !PyArray_ISCARRAY_RO(graph) ||
        !PyArray_ISNOTSWAPPED(graph) || PyArray_SIZE(graph) > INT_MAX || n < 0 || n > PyArray_SIZE(graph) / 2)
        return PyErr_Format(PyExc_ValueError, "Invalid graph");
    size = n;
    out = (PyArrayObject *) PyArray_SimpleNew(1, &size, NPY_INT);
    if (!out) return NULL;
    if (!xtx_graph_schedule(n, (int) PyArray_SIZE(graph), PyArray_DATA(graph), PyArray_DATA(out))) {
        Py_DECREF(out);
        return PyErr_Format(PyExc_ValueError, "Invalid graph");
    }
    return (PyObject *) out;
}

static PyObject *py_block_rows(PyObject *self, PyObject *args)
{
    Py_ssize_t width;
    int repair = 0;
    if (!PyArg_ParseTuple(args, "n|p", &width, &repair)) return NULL;
    return PyLong_FromLong(xtx_block_rows(width, repair ? XTX_REPAIR_BLOCK : XTX_DENSE_BLOCK));
}

static PyObject *py_group_size(PyObject *self, PyObject *args)
{
    int groups, p, q;
    if (!PyArg_ParseTuple(args, "iii", &groups, &p, &q)) return NULL;
    return PyFloat_FromDouble(xtx_group_size(groups, p, q));
}

static PyObject *py_compress_plan(PyObject *self, PyObject *args)
{
    const char *op;
    double n, ratio, max_cells;
    xtx_compression plan;
    if (!PyArg_ParseTuple(args, "sddd", &op, &n, &ratio, &max_cells)) return NULL;
    int ok = xtx_core_compress_plan(op, n, ratio, max_cells, &plan);
    if (ok < 0) {
        PyErr_SetString(PyExc_ValueError, "unknown compression operation");
        return NULL;
    }
    if (!ok) Py_RETURN_NONE;
    return Py_BuildValue("(idd)", plan.numeric, plan.ratio, plan.cap);
}

static PyObject *py_compress_ok(PyObject *self, PyObject *args)
{
    double est, n, ratio, max_cells;
    if (!PyArg_ParseTuple(args, "dddd", &est, &n, &ratio, &max_cells)) return NULL;
    return PyBool_FromLong(xtx_core_compress_ok(est, n, ratio, max_cells));
}

static PyObject *py_scan_limit(PyObject *self, PyObject *args)
{
    double n, cap;
    if (!PyArg_ParseTuple(args, "dd", &n, &cap)) return NULL;
    return PyFloat_FromDouble(xtx_core_scan_limit(n, cap));
}

/* cell_design(G, p, parts) -> X (G x p, Fortran order): the design of G cells.  A part is
   (cols (0-based design columns), codes (int32 arrays, 1-based levels, 0: missing), strides, ms (float64 arrays,
   the numeric columns multiplied in), C (levels x len(cols), float64)). */
static PyObject *py_cell_design(PyObject *self, PyObject *args)
{
    PyObject *parts_o, *keepl = PyList_New(0), *out = NULL;
    int G, p;
    pool P = {0};
    xtx_cellpart *q = NULL;
    Py_ssize_t np;
    if (!keepl) return NULL;
    if (!PyArg_ParseTuple(args, "iiO", &G, &p, &parts_o)) goto done;
    {
	PyObject *pl = seq_of(parts_o, keepl, "invalid parts");
	if (!pl) goto done;
	np = PySequence_Fast_GET_SIZE(pl);
	q = (xtx_cellpart *) pool_alloc(&P, (size_t) np * sizeof(xtx_cellpart));
	if (!q) goto done;
	for (Py_ssize_t t = 0; t < np; t++) {
	    PyObject *el = seq_of(PySequence_Fast_GET_ITEM(pl, t), keepl, "invalid part");
	    if (!el) goto done;
	    if (PySequence_Fast_GET_SIZE(el) != 5) { PyErr_SetString(PyExc_ValueError, "invalid part"); goto done; }
	    Py_ssize_t nc, ns, nst, nm;
	    int *cols = ints_of(&P, keepl, PySequence_Fast_GET_ITEM(el, 0), &nc);
	    PyObject *codes = cols ? seq_of(PySequence_Fast_GET_ITEM(el, 1), keepl, "invalid codes") : NULL;
	    if (!codes) goto done;
	    double *strides = doubles_of(&P, keepl, PySequence_Fast_GET_ITEM(el, 2), &nst);
	    PyObject *ms = strides ? seq_of(PySequence_Fast_GET_ITEM(el, 3), keepl, "invalid columns") : NULL;
	    if (!ms) goto done;
	    ns = PySequence_Fast_GET_SIZE(codes);
	    nm = PySequence_Fast_GET_SIZE(ms);
	    if (nst != ns) { PyErr_SetString(PyExc_ValueError, "one stride per factor"); goto done; }
	    for (Py_ssize_t j = 0; j < nc; j++)
		if (cols[j] < 0 || cols[j] >= p) { PyErr_SetString(PyExc_ValueError, "column out of range"); goto done; }
	    const int **code = (const int **) pool_alloc(&P, (size_t) (ns > 0 ? ns : 1) * sizeof(int *));
	    const double **mv = (const double **) pool_alloc(&P, (size_t) (nm > 0 ? nm : 1) * sizeof(double *));
	    if (!code || !mv) goto done;
	    for (Py_ssize_t s = 0; s < ns; s++) {
		PyArrayObject *a = as_array(PySequence_Fast_GET_ITEM(codes, s), NPY_INT32, 0, 1);
		if (!a) goto done;
		int bad = PyArray_SIZE(a) != G;
		code[s] = (const int *) PyArray_DATA(a);
		if (PyList_Append(keepl, (PyObject *) a) < 0) { Py_DECREF(a); goto done; }
		Py_DECREF(a);
		if (bad) { PyErr_SetString(PyExc_ValueError, "the codes must have one value per cell"); goto done; }
	    }
	    for (Py_ssize_t m = 0; m < nm; m++) {
		PyArrayObject *a = as_array(PySequence_Fast_GET_ITEM(ms, m), NPY_FLOAT64, 0, 1);
		if (!a) goto done;
		int bad = PyArray_SIZE(a) != G;
		mv[m] = (const double *) PyArray_DATA(a);
		if (PyList_Append(keepl, (PyObject *) a) < 0) { Py_DECREF(a); goto done; }
		Py_DECREF(a);
		if (bad) { PyErr_SetString(PyExc_ValueError, "the numeric columns must have one value per cell"); goto done; }
	    }
	    PyObject *C_o = PySequence_Fast_GET_ITEM(el, 4);
	    if (PyTuple_Check(C_o)) {
		/* (map, ncols): an index map of the rows of C */
		PyObject *mo;
		int mnc;
		if (!PyArg_ParseTuple(C_o, "Oi", &mo, &mnc)) goto done;
		PyArrayObject *Ma = as_array(mo, NPY_INT32, 0, 1);
		if (!Ma) goto done;
		if (PyList_Append(keepl, (PyObject *) Ma) < 0) { Py_DECREF(Ma); goto done; }
		Py_DECREF(Ma);
		const int *mp = (const int *) PyArray_DATA(Ma);
		int bad = PyArray_NDIM(Ma) != 1 || mnc != nc;
		for (npy_intp a = 0; !bad && a < PyArray_SIZE(Ma); a++) bad = mp[a] >= mnc;
		if (bad) { PyErr_SetString(PyExc_ValueError, "invalid contrast map"); goto done; }
		q[t].C = NULL;
		q[t].map = mp;
		q[t].L = (int) PyArray_SIZE(Ma);
		q[t].ncol = (int) nc; q[t].col = cols; q[t].nS = (int) ns; q[t].code = code; q[t].strides = strides;
		q[t].nM = (int) nm; q[t].M = mv;
		continue;
	    }
	    PyArrayObject *C = as_array(C_o, NPY_FLOAT64, 1, 2);
	    if (!C) goto done;
	    q[t].C = (const double *) PyArray_DATA(C);
	    q[t].map = NULL;
	    q[t].L = PyArray_NDIM(C) == 2 ? (int) PyArray_DIM(C, 0) : (int) PyArray_SIZE(C);
	    int badc = (PyArray_NDIM(C) == 2 ? PyArray_DIM(C, 1) : 1) != nc;
	    if (PyList_Append(keepl, (PyObject *) C) < 0) { Py_DECREF(C); goto done; }
	    Py_DECREF(C);
	    if (badc) { PyErr_SetString(PyExc_ValueError, "C must have one column per design column of the part"); goto done; }
	    q[t].ncol = (int) nc; q[t].col = cols; q[t].nS = (int) ns; q[t].code = code; q[t].strides = strides;
	    q[t].nM = (int) nm; q[t].M = mv;
	}
    }
    {
	npy_intp dims[2] = {G, p};
	out = PyArray_EMPTY(2, dims, NPY_FLOAT64, 1);
	if (!out) goto done;
	cdjob job = {G, p, (int) np, q, (double *) PyArray_DATA((PyArrayObject *) out)};
	if (run_core(do_cell_design, &job) < 0) { Py_CLEAR(out); goto done; }
    }
done:
    pool_free(&P);
    Py_DECREF(keepl);
    return out;
}

typedef struct { int G, p, ng; const double *X, *w; const int *grp; double *out; } ccjob;
static void do_cell_colsums(void *v) { ccjob *a = v; xtx_core_cell_colsums(a->G, a->p, a->X, a->w, a->ng, a->grp, a->out); }

/* cell_colsums(X, w, ng, grp) -> the column sums of w X (X: G x p; w: the weights of the cells or None): a vector
   of p for ng = 0, else ng x p sums within the groups grp (0-based, per cell). */
static PyObject *py_cell_colsums(PyObject *self, PyObject *args)
{
    PyObject *X_o, *w_o, *grp_o, *out = NULL;
    PyArrayObject *X = NULL, *w = NULL, *g = NULL;
    int ng;
    if (!PyArg_ParseTuple(args, "OOiO", &X_o, &w_o, &ng, &grp_o)) return NULL;
    X = as_array(X_o, NPY_FLOAT64, 1, 2);
    if (!X) return NULL;
    if (PyArray_NDIM(X) != 2) { PyErr_SetString(PyExc_ValueError, "X must be a matrix"); goto done; }
    int G = (int) PyArray_DIM(X, 0), p = (int) PyArray_DIM(X, 1);
    if (w_o != Py_None) {
	w = as_array(w_o, NPY_FLOAT64, 0, 1);
	if (!w) goto done;
	if (PyArray_SIZE(w) != G) { PyErr_SetString(PyExc_ValueError, "one weight per cell"); goto done; }
    }
    if (ng > 0) {
	if (grp_o == Py_None) { PyErr_SetString(PyExc_ValueError, "the groups are missing"); goto done; }
	g = as_array(grp_o, NPY_INT32, 0, 1);
	if (!g) goto done;
	if (PyArray_SIZE(g) != G) { PyErr_SetString(PyExc_ValueError, "one group per cell"); goto done; }
	const int *gp = (const int *) PyArray_DATA(g);
	for (int i = 0; i < G; i++)
	    if (gp[i] < 0 || gp[i] >= ng) { PyErr_SetString(PyExc_ValueError, "group out of range"); goto done; }
    }
    {
	npy_intp dims[2] = {ng > 0 ? ng : p, p};
	out = ng > 0 ? PyArray_EMPTY(2, dims, NPY_FLOAT64, 1) : PyArray_EMPTY(1, dims, NPY_FLOAT64, 0);
	if (!out) goto done;
	ccjob job = {G, p, ng, (const double *) PyArray_DATA(X), w ? (const double *) PyArray_DATA(w) : NULL,
		     g ? (const int *) PyArray_DATA(g) : NULL, (double *) PyArray_DATA((PyArrayObject *) out)};
	if (run_core(do_cell_colsums, &job) < 0) Py_CLEAR(out);
    }
done:
    Py_XDECREF(X);
    Py_XDECREF(w);
    Py_XDECREF(g);
    return out;
}

/* ------------------------------------------------------------------------
   Fused products, row losses and compact Gram operators
   (core/tiles.c and core/cells.c)
   ------------------------------------------------------------------------ */

/* The arrays that a call reads, released together. */
typedef struct { PyArrayObject **a; int n; } held;

static int hold(held *h, PyArrayObject *a)
{
    PyArrayObject **grown = (PyArrayObject **) PyMem_Realloc(h->a, (h->n + 1) * sizeof(*grown));
    if (!grown) { Py_DECREF(a); PyErr_NoMemory(); return -1; }
    h->a = grown;
    h->a[h->n++] = a;
    return 0;
}

static void release(held *h)
{
    for (int i = 0; i < h->n; i++) Py_DECREF(h->a[i]);
    PyMem_Free(h->a);
    h->a = NULL;
    h->n = 0;
}

/* The values of o (None: NULL): a vector of nr values, or, with k, an nr x
   *k column-major matrix (a vector: *k = 1). */
static int doubles(held *h, PyObject *o, npy_intp nr, int *k, const char *what, const double **out)
{
    *out = NULL;
    if (o == Py_None) return 0;
    PyArrayObject *a = as_array(o, NPY_FLOAT64, 1, 1);
    if (!a || hold(h, a) < 0) return -1;
    npy_intp nc = PyArray_NDIM(a) == 2 ? PyArray_DIM(a, 1) : 1;
    if (PyArray_NDIM(a) < 1 || PyArray_DIM(a, 0) != nr || nc > INT_MAX || (!k && nc != 1)) {
	PyErr_Format(PyExc_ValueError, "`%s` has the wrong dimensions", what);
	return -1;
    }
    if (k) *k = (int) nc;
    *out = (const double *) PyArray_DATA(a);
    return 0;
}

/* The int32 values of o (None: NULL), len of them (< 0: any number). */
static int integers(held *h, PyObject *o, npy_intp len, const char *what, const int **out, npy_intp *size)
{
    *out = NULL;
    if (o == Py_None) return 0;
    PyArrayObject *a = as_array(o, NPY_INT32, 1, 1);
    if (!a || hold(h, a) < 0) return -1;
    if (len >= 0 && PyArray_SIZE(a) != len) {
	PyErr_Format(PyExc_ValueError, "`%s` has the wrong length", what);
	return -1;
    }
    if (size) *size = PyArray_SIZE(a);
    *out = (const int *) PyArray_DATA(a);
    return 0;
}

/* A new array in the dictionary `out` (nc < 0: a vector). */
static double *output(PyObject *out, const char *name, npy_intp nr, npy_intp nc)
{
    npy_intp dims[2] = {nr, nc};
    PyObject *a = PyArray_EMPTY(nc < 0 ? 1 : 2, dims, NPY_FLOAT64, 1);
    if (!a) return NULL;
    int r = PyDict_SetItemString(out, name, a);
    Py_DECREF(a);
    return r < 0 ? NULL : (double *) PyArray_DATA((PyArrayObject *) a);
}

/* (kind, y, weights, delta), as row_kernel() keeps them. */
static int loss_build(held *h, PyObject *o, xtx_len n, xtx_loss *loss)
{
    PyObject *y, *w;
    if (!PyArg_ParseTuple(o, "iOOd", &loss->kind, &y, &w, &loss->delta)) return -1;
    if (loss->kind < XTX_GAUSSIAN || loss->kind > XTX_HUBER || y == Py_None) {
	PyErr_SetString(PyExc_ValueError, "invalid row kernel");
	return -1;
    }
    loss->n = n;
    return doubles(h, y, n, NULL, "y", &loss->y) < 0 || doubles(h, w, n, NULL, "weights", &loss->w) < 0 ? -1 : 0;
}

typedef struct {
    const sctx *S;
    const double *b, *offset;
    int order, threads, ok;
    const xtx_loss *loss;
    double *eta, *g, *H, value;
    xtx_reductions rows;
} tiles_job;

static void do_tiles(void *v)
{
    tiles_job *a = v;
    xtx_tiles *t = xtx_tiles_new(a->S, NULL, a->S->n, a->S->p, a->order, 1);
    if (!t) return;
    a->value = xtx_tiles_collect(t, a->b, a->offset, a->threads, xtx_tile_loss, a->loss, a->eta, a->g, a->H,
				 a->rows.slope || a->rows.curvature ? &a->rows : NULL);
    a->ok = 1;
}

/* tiles(n, p, terms, b, offset, order, rows, loss, threads): a row loss at X b + offset in one pass over blocks
   of rows, in a dictionary with its value and, up to `order`, its gradient and Hessian with respect to b, or None
   for a layout the tiles do not have.  `rows` adds vectors by row: 1 for the predictor (eta), 2 (order 1 or 2)
   and 4 for the first and second derivatives with respect to it (d1, d2).  The design is within the bounds of
   struct_ok(). */
static PyObject *py_tiles(PyObject *self, PyObject *args)
{
    Py_ssize_t n;
    int p, rows, nthreads;
    PyObject *terms, *b, *offset, *loss_o, *value = NULL, *out = NULL;
    design D = {0};
    held h = {0};
    tiles_job job = {0};
    xtx_loss loss;
    (void) self;
    if (!PyArg_ParseTuple(args, "niOOOiiO!i", &n, &p, &terms, &b, &offset, &job.order, &rows, &PyTuple_Type, &loss_o,
			  &nthreads)) return NULL;
    if (row_design_build(&D, n, p, terms) < 0 || doubles(&h, b, p, NULL, "b", &job.b) < 0 ||
	doubles(&h, offset, n, NULL, "offset", &job.offset) < 0 || loss_build(&h, loss_o, n, &loss) < 0) goto done;
    if (!job.b || job.order < 0 || job.order > 2) { PyErr_SetString(PyExc_ValueError, "invalid tile arguments"); goto done; }
    if (!(out = PyDict_New()) || (rows & 1 && !(job.eta = output(out, "eta", n, -1))) ||
	(rows & 2 && !(job.rows.slope = output(out, "d1", n, -1))) ||
	(rows & 4 && !(job.rows.curvature = output(out, "d2", n, -1))) ||
	(job.order && !(job.g = output(out, "gradient", p, -1))) ||
	(job.order == 2 && !(job.H = output(out, "hessian", p, p)))) goto done;
    job.S = &D.S;
    job.loss = &loss;
    job.threads = threads_of(nthreads);
    if (run_core(do_tiles, &job) < 0) goto done;
    if (job.ok) {
	if ((value = PyFloat_FromDouble(job.value))) PyDict_SetItemString(out, "value", value);
	Py_XDECREF(value);
    }
done:
    release(&h);
    design_free(&D);
    if (PyErr_Occurred()) Py_CLEAR(out);
    else if (!job.ok) {
	Py_XDECREF(out);
	out = Py_NewRef(Py_None);
    }
    return out;
}

/* row_loss(loss, eta): the summed loss and its derivatives with respect to eta. */
typedef struct { const xtx_loss *loss; const double *eta; double *g, *h, value; } loss_job;
static void do_loss(void *v)
{
    loss_job *a = v;
    a->value = xtx_rows_loss(a->loss, 0, a->loss->n, a->eta, a->g, a->h);
}

static PyObject *py_row_loss(PyObject *self, PyObject *args)
{
    PyObject *loss_o, *eta_o, *out = NULL;
    xtx_loss loss;
    held h = {0};
    (void) self;
    if (!PyArg_ParseTuple(args, "O!O", &PyTuple_Type, &loss_o, &eta_o)) return NULL;
    PyArrayObject *eta = as_array(eta_o, NPY_FLOAT64, 0, 1);
    if (!eta || hold(&h, eta) < 0) goto done;
    npy_intp n = PyArray_SIZE(eta);
    if (loss_build(&h, loss_o, n, &loss) < 0 || !(out = PyDict_New())) goto done;
    loss_job job = {&loss, (const double *) PyArray_DATA(eta), NULL, NULL, 0};
    if (!(job.g = output(out, "gradient", n, -1)) || !(job.h = output(out, "hessian", n, -1)) ||
	run_core(do_loss, &job) < 0) { Py_CLEAR(out); goto done; }
    PyObject *value = PyFloat_FromDouble(job.value);
    if (!value || PyDict_SetItemString(out, "value", value) < 0) Py_CLEAR(out);
    Py_XDECREF(value);
done:
    release(&h);
    return out;
}

/* contract_predict(n, p, terms, b, V, cap, threads): (X b, diag(X V X')) from the tables of the terms, or None
   when they would hold more than cap doubles. */
typedef struct { const sctx *S; const double *b, *V; double cap; int T, ok; double *xb, *q; } cpredict_job;
static void do_cpredict(void *v)
{
    cpredict_job *a = v;
    a->ok = xtx_core_predict(a->S, a->V, a->cap, a->T, a->q, a->b, a->xb);
}

/* rows_predict(n, spec, b, V, threads): the same from the entries of each row (spec: that of gram_sel(), with
   the selected columns, or None for all). */
typedef struct { jspec *J; Py_ssize_t n; const double *b, *V; int k, T; double *xb, *q; } rpredict_job;
static void do_rpredict(void *v)
{
    rpredict_job *a = v;
    xtx_jrows J;
    jspec_rows(a->J, a->n, &J);
    if (a->J->cols)
	xtx_rows_predict_sel(&J, (const int *) PyArray_DATA(a->J->cols), a->k, a->V, NULL, a->T, a->q, a->b, a->xb);
    else xtx_rows_predict(&J, NULL, a->n, a->V, a->T, a->q, a->b, a->xb);
}

static PyObject *predict(PyObject *args, int rows)
{
    Py_ssize_t n;
    int p = 0, nthreads, k = 0, ok = 0;
    double cap = 0;
    PyObject *terms = NULL, *spec = NULL, *b_o, *V_o, *xb = NULL, *q = NULL, *out = NULL;
    const double *b, *V;
    design D = {0};
    jspec J = {0};
    held h = {0};
    if (rows ? !PyArg_ParseTuple(args, "nOOOi", &n, &spec, &b_o, &V_o, &nthreads)
	: !PyArg_ParseTuple(args, "niOOOdi", &n, &p, &terms, &b_o, &V_o, &cap, &nthreads)) return NULL;
    if (rows) {
	if (jspec_build(&J, n, spec) < 0) goto done;
	p = J.cols ? (int) PyArray_SIZE(J.cols) : J.p;
    } else if (design_build(&D, n, p, terms) < 0) goto done;
    if (doubles(&h, b_o, p, NULL, "b", &b) < 0 || doubles(&h, V_o, p, &k, "V", &V) < 0) goto done;
    if (!b || !V || k != p) { PyErr_SetString(PyExc_ValueError, "`V` must be p x p"); goto done; }
    if (!(xb = PyArray_EMPTY(1, &n, NPY_FLOAT64, 0)) || !(q = PyArray_EMPTY(1, &n, NPY_FLOAT64, 0))) goto done;
    double *xbp = (double *) PyArray_DATA((PyArrayObject *) xb), *qp = (double *) PyArray_DATA((PyArrayObject *) q);
    if (rows) {
	rpredict_job job = {&J, n, b, V, p, threads_of(nthreads), xbp, qp};
	if (run_core(do_rpredict, &job) < 0) goto done;
	ok = 1;
    } else {
	cpredict_job job = {&D.S, b, V, cap, threads_of(nthreads), 0, xbp, qp};
	if (run_core(do_cpredict, &job) < 0) goto done;
	ok = job.ok;
    }
    out = ok ? PyTuple_Pack(2, xb, q) : Py_NewRef(Py_None);
done:
    Py_XDECREF(xb);
    Py_XDECREF(q);
    release(&h);
    if (rows) jspec_free(&J);
    else design_free(&D);
    return out;
}

static PyObject *py_contract_predict(PyObject *self, PyObject *args) { (void) self; return predict(args, 0); }
static PyObject *py_rows_predict(PyObject *self, PyObject *args) { (void) self; return predict(args, 1); }

/* gram_many(n, spec, w, B, threads): X' diag(w) X B (p x K), a row at a time (every column of spec). */
typedef struct { jspec *J; Py_ssize_t n; const double *w, *B; int k, T; double *out; } many_job;
static void do_many(void *v)
{
    many_job *a = v;
    xtx_jrows J;
    jspec_rows(a->J, a->n, &J);
    xtx_rows_gram_many(&J, a->w, a->B, a->k, a->T, a->out);
}

static PyObject *py_gram_many(PyObject *self, PyObject *args)
{
    Py_ssize_t n;
    int nthreads, k = 0;
    PyObject *spec, *w_o, *B_o, *out = NULL;
    const double *w, *B;
    jspec J = {0};
    held h = {0};
    (void) self;
    if (!PyArg_ParseTuple(args, "nOOOi", &n, &spec, &w_o, &B_o, &nthreads)) return NULL;
    if (jspec_build(&J, n, spec) < 0 || doubles(&h, w_o, n, NULL, "weights", &w) < 0 ||
	doubles(&h, B_o, J.p, &k, "v", &B) < 0) goto done;
    if (!B || k < 1 || J.cols) { PyErr_SetString(PyExc_ValueError, "invalid directions"); goto done; }
    npy_intp dims[2] = {J.p, k};
    if (!(out = PyArray_EMPTY(2, dims, NPY_FLOAT64, 1))) goto done;
    many_job job = {&J, n, w, B, k, threads_of(nthreads), (double *) PyArray_DATA((PyArrayObject *) out)};
    if (run_core(do_many, &job) < 0) Py_CLEAR(out);
done:
    release(&h);
    jspec_free(&J);
    return out;
}

/* cell_map(codes, levels, cap): the one-based cell of each row and the row (0-based) where each cell first
   appears, or None with more than cap cells. */
typedef struct { int k, n, cap; const int *const *codes; const int *levels; int *map; int *rows; xtx_len m; } cellmap_job;
static void do_cellmap(void *v)
{
    cellmap_job *a = v;
    int *first;
    a->m = xtx_core_cell_map(a->k, a->codes, a->levels, a->n, a->cap, a->map, &first);
    for (xtx_len i = 0; i < a->m; i++) a->rows[i] = first[i] - 1;
}

/* The int32 vectors of a list, n values each (the length of the first one). */
static const int **code_columns(held *h, PyObject *list, npy_intp *n)
{
    Py_ssize_t k = PyList_GET_SIZE(list);
    const int **out = (const int **) PyMem_Calloc(k > 0 ? k : 1, sizeof(int *));
    if (!out) { PyErr_NoMemory(); return NULL; }
    for (Py_ssize_t j = 0; j < k; j++)
	if (integers(h, PyList_GET_ITEM(list, j), j ? *n : -1, "codes", out + j, j ? NULL : n) < 0) {
	    PyMem_Free(out);
	    return NULL;
	}
    return out;
}

static PyObject *py_cell_map(PyObject *self, PyObject *args)
{
    PyObject *codes_o, *levels_o, *map = NULL, *rows = NULL, *out = NULL;
    int cap;
    held h = {0};
    npy_intp n = 0;
    const int *levels;
    (void) self;
    if (!PyArg_ParseTuple(args, "O!Oi", &PyList_Type, &codes_o, &levels_o, &cap)) return NULL;
    Py_ssize_t k = PyList_GET_SIZE(codes_o);
    const int **codes = code_columns(&h, codes_o, &n);
    if (!codes || integers(&h, levels_o, k, "levels", &levels, NULL) < 0) goto done;
    if (k < 1 || !levels || n > INT_MAX || cap < 1 || cap >= n) {
	PyErr_SetString(PyExc_ValueError, "invalid cell keys");
	goto done;
    }
    npy_intp m = cap;
    if (!(map = PyArray_EMPTY(1, &n, NPY_INT32, 0)) || !(rows = PyArray_EMPTY(1, &m, NPY_INT32, 0))) goto done;
    cellmap_job job = {(int) k, (int) n, cap, codes, levels, (int *) PyArray_DATA((PyArrayObject *) map),
		       (int *) PyArray_DATA((PyArrayObject *) rows), 0};
    if (run_core(do_cellmap, &job) < 0) goto done;
    if (job.m < 1) out = Py_NewRef(Py_None);
    else {
	PyObject *part = PySequence_GetSlice(rows, 0, (Py_ssize_t) job.m);
	PyObject *copy = part ? PyArray_NewCopy((PyArrayObject *) part, NPY_CORDER) : NULL;
	if (copy) out = PyTuple_Pack(2, map, copy);
	Py_XDECREF(part);
	Py_XDECREF(copy);
    }
done:
    PyMem_Free(codes);
    Py_XDECREF(map);
    Py_XDECREF(rows);
    release(&h);
    return out;
}

/* The basis columns after the first (which is 1). */
static const double **basis_columns(held *h, PyObject *list, npy_intp n)
{
    Py_ssize_t k = PyList_GET_SIZE(list);
    const double **x = (const double **) PyMem_Calloc(k + 1, sizeof(double *));
    if (!x) { PyErr_NoMemory(); return NULL; }
    for (Py_ssize_t j = 0; j < k; j++)
	if (doubles(h, PyList_GET_ITEM(list, j), n, NULL, "basis", x + j + 1) < 0 || !x[j + 1]) {
	    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "missing basis column");
	    PyMem_Free(x);
	    return NULL;
	}
    return x;
}

/* index: k x m int32, column-major; tag: k. */
static int cells_build(held *h, PyObject *index, PyObject *tag, int q, int p, xtx_cells *c)
{
    PyArrayObject *a = as_array(index, NPY_INT32, 1, 1);
    if (!a || hold(h, a) < 0) return -1;
    if (PyArray_NDIM(a) != 2 || PyArray_SIZE(a) < 1 || PyArray_SIZE(a) > INT_MAX) {
	PyErr_SetString(PyExc_ValueError, "invalid cell index");
	return -1;
    }
    c->q = q;
    c->p = p;
    c->k = (int) PyArray_DIM(a, 0);
    c->m = (int) PyArray_DIM(a, 1);
    c->index = (const int *) PyArray_DATA(a);
    if (integers(h, tag, c->k, "tag", &c->tag, NULL) < 0) return -1;
    if (!c->tag) { PyErr_SetString(PyExc_ValueError, "missing tags"); return -1; }
    return 0;
}

/* cell_moments(p, index, tag, map, basis, w, rhs): (q^2 x m moments, diag(X'WX), X' rhs or None). */
typedef struct {
    xtx_cells c; int n, nrhs; const int *map; const double *const *basis; const double *w, *rhs;
    double *mom, *diag, *prod;
} moments_cells_job;
static void do_cell_moments(void *v)
{
    moments_cells_job *a = v;
    xtx_core_cell_moments(&a->c, a->n, a->map, a->basis, a->w, a->nrhs, a->rhs, a->mom, a->diag, a->prod);
}

static PyObject *py_cell_moments(PyObject *self, PyObject *args)
{
    PyObject *index, *tag, *map, *basis, *w, *rhs, *mom = NULL, *diag = NULL, *prod = NULL, *out = NULL;
    int p;
    npy_intp n = 0;
    held h = {0};
    moments_cells_job job = {{0}};
    const double **x = NULL;
    (void) self;
    if (!PyArg_ParseTuple(args, "iOOOO!OO", &p, &index, &tag, &map, &PyList_Type, &basis, &w, &rhs)) return NULL;
    int q = 1 + (int) PyList_GET_SIZE(basis);
    if (integers(&h, map, -1, "map", &job.map, &n) < 0 || cells_build(&h, index, tag, q, p, &job.c) < 0 ||
	!(x = basis_columns(&h, basis, n)) || doubles(&h, w, n, NULL, "weights", &job.w) < 0 ||
	doubles(&h, rhs, n, &job.nrhs, "rhs", &job.rhs) < 0) goto done;
    npy_intp dims[2] = {(npy_intp) q * q, job.c.m}, pn = p, dims2[2] = {p, job.nrhs};
    if (!(mom = PyArray_EMPTY(2, dims, NPY_FLOAT64, 1)) || !(diag = PyArray_EMPTY(1, &pn, NPY_FLOAT64, 0)) ||
	!(prod = job.rhs ? PyArray_EMPTY(2, dims2, NPY_FLOAT64, 1) : Py_NewRef(Py_None))) goto done;
    job.n = (int) n;
    job.basis = x;
    job.mom = (double *) PyArray_DATA((PyArrayObject *) mom);
    job.diag = (double *) PyArray_DATA((PyArrayObject *) diag);
    if (job.rhs) job.prod = (double *) PyArray_DATA((PyArrayObject *) prod);
    if (run_core(do_cell_moments, &job) == 0) out = PyTuple_Pack(3, mom, diag, prod);
done:
    PyMem_Free(x);
    Py_XDECREF(mom);
    Py_XDECREF(diag);
    Py_XDECREF(prod);
    release(&h);
    return out;
}

/* The operations on cells after the scan of the rows, with one matrix as a result:
   cell_mult(q, p, index, tag, mom, ridge, B): (X'WX + diag(ridge)) B;
   cell_factor(m, q, blocks): the Cholesky factors, or None;
   cell_solve(m, q, factors, B); cell_transform(map, B, transpose). */
typedef struct { int op, m, q, k, nrhs, trans, ok; xtx_cells c; const int *map; const double *a, *r, *B; double *out; } cells_job;
static void do_cells(void *v)
{
    cells_job *a = v;
    a->ok = 1;
    if (a->op == 0) xtx_core_cell_mult(&a->c, a->a, a->r, a->nrhs, a->B, a->out);
    else if (a->op == 1) a->ok = xtx_core_cell_factor(a->m, a->q, a->out);
    else if (a->op == 2) xtx_core_cell_solve(a->m, a->q, a->a, a->nrhs, a->out);
    else xtx_core_cell_transform(a->m, a->k, a->map, a->nrhs, a->B, a->trans, a->out);
}

static PyObject *cells_call(PyObject *args, int op)
{
    PyObject *index, *tag, *a_o, *r_o, *B_o, *out = NULL;
    held h = {0};
    cells_job job = {0};
    int p, k = 0;
    npy_intp nr;
    job.op = op;
    if (op == 0) {
	if (!PyArg_ParseTuple(args, "iiOOOOO", &job.q, &p, &index, &tag, &a_o, &r_o, &B_o)) return NULL;
	if (cells_build(&h, index, tag, job.q, p, &job.c) < 0 || doubles(&h, a_o, (npy_intp) job.q * job.q, &k, "moments", &job.a) < 0 ||
	    doubles(&h, r_o, p, NULL, "ridge", &job.r) < 0 || doubles(&h, B_o, p, &job.nrhs, "v", &job.B) < 0) goto done;
	if (!job.a || !job.r || !job.B || k != job.c.m) goto invalid;
	nr = p;
    } else if (op < 3) {
	B_o = NULL;
	if (op == 1 ? !PyArg_ParseTuple(args, "iiO", &job.m, &job.q, &a_o)
	    : !PyArg_ParseTuple(args, "iiOO", &job.m, &job.q, &a_o, &B_o)) return NULL;
	if (job.m < 1 || job.q < 1 || job.m > INT_MAX / job.q) goto invalid;
	if (doubles(&h, a_o, (npy_intp) job.q * job.q, &k, "blocks", &job.a) < 0 || !job.a || k != job.m) goto invalid;
	nr = op == 1 ? (npy_intp) job.q * job.q : (npy_intp) job.m * job.q;
	if (op == 1) { job.B = job.a; job.nrhs = job.m; }
	else if (doubles(&h, B_o, nr, &job.nrhs, "rhs", &job.B) < 0 || !job.B) goto invalid;
    } else {
	if (!PyArg_ParseTuple(args, "OOp", &index, &B_o, &job.trans)) return NULL;
	PyArrayObject *map = as_array(index, NPY_INT32, 1, 1);
	if (!map || hold(&h, map) < 0) goto done;
	if (PyArray_NDIM(map) != 2 || PyArray_SIZE(map) > INT_MAX) goto invalid;
	job.k = (int) PyArray_DIM(map, 0);
	job.m = (int) PyArray_DIM(map, 1);
	job.map = (const int *) PyArray_DATA(map);
	nr = job.m;
	if (doubles(&h, B_o, nr, &job.nrhs, "rhs", &job.B) < 0 || !job.B) goto invalid;
    }
    npy_intp dims[2] = {nr, job.nrhs};
    if (!(out = PyArray_EMPTY(2, dims, NPY_FLOAT64, 1))) goto done;
    job.out = (double *) PyArray_DATA((PyArrayObject *) out);
    if (op == 1 || op == 2) memcpy(job.out, job.B, sizeof(double) * nr * job.nrhs);
    if (run_core(do_cells, &job) < 0) Py_CLEAR(out);
    else if (!job.ok) {
	Py_DECREF(out);
	out = Py_NewRef(Py_None);
    }
    goto done;
invalid:
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid cell dimensions");
done:
    release(&h);
    return out;
}

static PyObject *py_cell_mult(PyObject *self, PyObject *args) { (void) self; return cells_call(args, 0); }
static PyObject *py_cell_factor(PyObject *self, PyObject *args) { (void) self; return cells_call(args, 1); }
static PyObject *py_cell_solve(PyObject *self, PyObject *args) { (void) self; return cells_call(args, 2); }
static PyObject *py_cell_transform(PyObject *self, PyObject *args) { (void) self; return cells_call(args, 3); }

/* pair_moments(n, basis, w, blocks): the moments of each block (m, coordinates, ids, a, b, na, nb), one after
   the other (see xtx_pair_block). */
typedef struct {
    int n, q, nb; const double *const *basis; const double *w; const xtx_pair_block *blocks; double *out;
} pairs_job;
static void do_pairs(void *v)
{
    pairs_job *a = v;
    xtx_core_pair_moments(a->n, a->q, a->basis, a->w, a->nb, a->blocks, a->out);
}

static PyObject *py_pair_moments(PyObject *self, PyObject *args)
{
    Py_ssize_t n;
    PyObject *basis, *w_o, *blocks, *out = NULL;
    held h = {0};
    const double **x = NULL, *w;
    (void) self;
    if (!PyArg_ParseTuple(args, "nO!OO!", &n, &PyList_Type, &basis, &w_o, &PyList_Type, &blocks)) return NULL;
    Py_ssize_t nb = PyList_GET_SIZE(blocks);
    xtx_pair_block *b = (xtx_pair_block *) PyMem_Calloc(nb > 0 ? nb : 1, sizeof(*b));
    if (!b) return PyErr_NoMemory();
    if (n < 1 || n > INT_MAX) { PyErr_SetString(PyExc_ValueError, "invalid number of rows"); goto done; }
    if (!(x = basis_columns(&h, basis, n)) || doubles(&h, w_o, n, NULL, "weights", &w) < 0) goto done;
    npy_intp total = 0, terms;
    for (Py_ssize_t k = 0; k < nb; k++) {
	PyObject *coord, *ids, *ao, *bo;
	xtx_pair_block *z = b + k;
	if (!PyArg_ParseTuple(PyList_GET_ITEM(blocks, k), "iOOOOii", &z->m, &coord, &ids, &ao, &bo, &z->na, &z->nb)) goto done;
	int paired = ao != Py_None;
	if (z->m < 1 || paired != (bo != Py_None) || (paired && ids == Py_None) || coord == Py_None) {
	    PyErr_SetString(PyExc_ValueError, "invalid Gram block");
	    goto done;
	}
	if (integers(&h, coord, -1, "coordinates", &z->coordinates, &terms) < 0 ||
	    integers(&h, ids, paired ? (npy_intp) z->na * z->nb : n, "ids", &z->ids, NULL) < 0 ||
	    integers(&h, ao, n, "a", &z->a, NULL) < 0 || integers(&h, bo, n, "b", &z->b, NULL) < 0) goto done;
	z->terms = (int) terms;
	total += (npy_intp) z->m * terms;
    }
    if (!(out = PyArray_EMPTY(1, &total, NPY_FLOAT64, 0))) goto done;
    pairs_job job = {(int) n, 1 + (int) PyList_GET_SIZE(basis), (int) nb, x, w, b,
		     (double *) PyArray_DATA((PyArrayObject *) out)};
    if (run_core(do_pairs, &job) < 0) Py_CLEAR(out);
done:
    PyMem_Free(b);
    PyMem_Free(x);
    release(&h);
    return out;
}

/* patterns_new(ni, nd, ns, limit, bytes): a table of distinct rows across batches, freed with the capsule.
   patterns_add(table, ints, dbls, sums, moments): the rows (0-based) of the batch where a pattern first appears,
   or None when the table is full. patterns_totals(table, ns): counts and sums (U x (ns + 1)). */
static void patterns_capsule_free(PyObject *cap)
{
    xtx_patterns_free((xtx_patterns *) PyCapsule_GetPointer(cap, "XtX.patterns"));
}

typedef struct { int ni, nd, ns, limit; double bytes; xtx_patterns *a; } pnew_job;
static void do_pnew(void *v) { pnew_job *a = v; a->a = xtx_patterns_new(a->ni, a->nd, a->ns, a->limit, a->bytes); }

static PyObject *py_patterns_new(PyObject *self, PyObject *args)
{
    pnew_job job = {0};
    (void) self;
    if (!PyArg_ParseTuple(args, "iiiid", &job.ni, &job.nd, &job.ns, &job.limit, &job.bytes)) return NULL;
    if (job.ni < 0 || job.nd < 0 || job.ns < 0 || job.limit < 0 || !(job.bytes > 0)) {
	PyErr_SetString(PyExc_ValueError, "invalid pattern limits");
	return NULL;
    }
    if (run_core(do_pnew, &job) < 0) return NULL;
    PyObject *cap = PyCapsule_New(job.a, "XtX.patterns", patterns_capsule_free);
    if (!cap) xtx_patterns_free(job.a);
    return cap;
}

typedef struct {
    xtx_patterns *a; int ni, nd, ns, n, ok; const int *const *ic; const double *const *dc, *const *values; const int *moments;
} padd_job;
static void do_padd(void *v)
{
    padd_job *a = v;
    a->ok = xtx_patterns_add(a->a, a->ni, a->ic, a->nd, a->dc, a->ns, a->values, a->n, a->moments);
}

static PyObject *py_patterns_add(PyObject *self, PyObject *args)
{
    Py_ssize_t n;
    PyObject *cap, *ints, *dbls, *sums, *mom, *out = NULL;
    held h = {0};
    padd_job job = {0};
    (void) self;
    if (!PyArg_ParseTuple(args, "OnO!O!O!O", &cap, &n, &PyList_Type, &ints, &PyList_Type, &dbls, &PyList_Type, &sums, &mom)) return NULL;
    if (!(job.a = (xtx_patterns *) PyCapsule_GetPointer(cap, "XtX.patterns"))) return NULL;
    if (n < 0 || n > INT_MAX) { PyErr_SetString(PyExc_ValueError, "invalid number of rows"); return NULL; }
    npy_intp len = n;
    job.n = (int) n;
    job.ni = (int) PyList_GET_SIZE(ints);
    job.nd = (int) PyList_GET_SIZE(dbls);
    job.ns = (int) PyList_GET_SIZE(sums);
    const int **ic = (const int **) PyMem_Calloc(job.ni + 1, sizeof(int *));
    const double **dc = (const double **) PyMem_Calloc((size_t) job.nd + job.ns + 1, sizeof(double *));
    if (!ic || !dc) { PyErr_NoMemory(); goto done; }
    for (int j = 0; j < job.ni; j++)
	if (integers(&h, PyList_GET_ITEM(ints, j), len, "keys", ic + j, NULL) < 0) goto done;
    for (int j = 0; j < job.nd + job.ns; j++)
	if (doubles(&h, j < job.nd ? PyList_GET_ITEM(dbls, j) : PyList_GET_ITEM(sums, j - job.nd), len, NULL,
		    "keys or sums", dc + j) < 0) goto done;
    if (integers(&h, mom, 2, "moments", &job.moments, NULL) < 0) goto done;
    job.ic = ic;
    job.dc = dc;
    job.values = dc + job.nd;
    if (job.moments) job.ns += 2;
    int old = xtx_patterns_size(job.a);
    if (run_core(do_padd, &job) < 0) goto done;
    if (!job.ok) { out = Py_NewRef(Py_None); goto done; }
    npy_intp m = xtx_patterns_size(job.a) - old;
    if (!(out = PyArray_EMPTY(1, &m, NPY_INT32, 0))) goto done;
    int *first = (int *) PyArray_DATA((PyArrayObject *) out);
    xtx_patterns_first(job.a, old, first);
    for (npy_intp i = 0; i < m; i++) first[i]--;
done:
    PyMem_Free(ic);
    PyMem_Free(dc);
    release(&h);
    return out;
}

typedef struct { const xtx_patterns *a; int ns; double *out; } ptotals_job;
static void do_ptotals(void *v) { ptotals_job *a = v; xtx_patterns_totals(a->a, a->ns, a->out); }

static PyObject *py_patterns_totals(PyObject *self, PyObject *args)
{
    PyObject *cap;
    int ns;
    (void) self;
    if (!PyArg_ParseTuple(args, "Oi", &cap, &ns)) return NULL;
    xtx_patterns *a = (xtx_patterns *) PyCapsule_GetPointer(cap, "XtX.patterns");
    if (!a) return NULL;
    npy_intp dims[2] = {xtx_patterns_size(a), (npy_intp) ns + 1};
    PyObject *out = ns < 0 ? NULL : PyArray_EMPTY(2, dims, NPY_FLOAT64, 1);
    if (!out) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid number of sums"); return NULL; }
    ptotals_job job = {a, ns, (double *) PyArray_DATA((PyArrayObject *) out)};
    if (run_core(do_ptotals, &job) < 0) Py_CLEAR(out);
    return out;
}

static PyMethodDef methods[] = {
    {"fill", py_fill, METH_VARARGS, "The dense model matrix."},
    {"sparse", py_sparse, METH_VARARGS, "The CSC form of the dense model matrix."},
    {"struct_ok", py_struct_ok, METH_VARARGS, "Can the structured kernels handle the design?"},
    {"colmaps", py_colmaps, METH_VARARGS, "The column map of each term."},
    {"gram", py_gram, METH_VARARGS, "[X Y]' diag(w) [X Y]."},
    {"xty", py_xty, METH_VARARGS, "Moments of X'Y by term."},
    {"mult", py_mult, METH_VARARGS, "X B from per-term tables."},
    {"quad", py_quad, METH_VARARGS, "diag(X S X') from tables."},
    /* 3fya */
    {"safe_scale", py_safe_scale, METH_O, "Can row scales be folded into products?"},
    {"can_fold", py_can_fold, METH_VARARGS, "Check left, right, outer, weights and operand before folding."},
    {"scale_product", py_scale_product, METH_VARARGS, "Compose checked scales and optional weights."},
    {"safe_product", py_safe_product, METH_VARARGS, "Is the operand safe for regrouping, optionally with scale bounds?"},
    {"response_split", py_response_split, METH_O, "Split QR responses into safe bands if necessary."},
    {"response_restore", py_response_restore, METH_VARARGS, "Recombine QR response bands."},
    {"in_range", py_in_range, METH_VARARGS, "Are all values finite, with non-zero absolute values within [lo, hi]?"},
    {"contract_xty", py_contract_xty, METH_VARARGS, "X'Y (p x K), contracted in the core."},
    {"contract_mult", py_contract_mult, METH_VARARGS, "X B, contracted in the core."},
    {"contract_quad", py_contract_quad, METH_VARARGS, "diag(X V X'), or None when the tables are too large."},
    {"contract_gsum", py_contract_gsum, METH_VARARGS, "Sums of the design's columns by group from the cells."},
    {"contract_gsum_plan", py_contract_gsum_plan, METH_VARARGS, "The design-only part of contract_gsum, to cache."},
    {"contract_quad_sparse", py_contract_quad_sparse, METH_VARARGS, "Is the row kernel better than the tables for diag(X V X')?"},
    {"dense_columns", py_dense_columns, METH_VARARGS, "Columns of the dense part."},
    {"gsum", py_gsum, METH_VARARGS, "Sums of the design's columns by group."},
    {"kron_mode", py_kron_mode, METH_VARARGS, "One mode of a Kronecker product."},
    {"selection", py_selection, METH_VARARGS, "A contrast as a selection, or None."},
    {"selection_mode", py_selection_mode, METH_VARARGS, "A mode contracted with a selection."},
    /* xrtg */
    {"rows", py_rows, METH_VARARGS, "Row-entry kernels for designs the structured kernels decline."},
    {"gram_select_plan", py_gram_select_plan, METH_VARARGS, "Select a Gram kernel, or request the row cost."},
    {"large_groups", py_large_groups, METH_VARARGS, "Can a grouped Gram benefit from structured products?"},
    {"gram_partition", py_gram_partition, METH_VARARGS, "Stable row partition for a structured grouped Gram, or None."},
    {"quad_sel", py_quad_sel, METH_VARARGS, "Quadratic forms of selected columns."},
    {"collapse", py_collapse, METH_VARARGS, "Sum repeated coefficients or both dimensions of a square form."},
    {"gram_sel", py_gram_sel, METH_VARARGS, "Gram blocks of selected columns (and per group) by the row-entry kernels."},
    {"all_finite", py_all_finite, METH_VARARGS, "Are all values finite?"},
    {"tiles", py_tiles, METH_VARARGS, "A row loss with its gradient and Hessian in one pass over blocks of rows, or None."},
    {"row_loss", py_row_loss, METH_VARARGS, "A row loss and its derivatives with respect to the predictor."},
    {"contract_predict", py_contract_predict, METH_VARARGS, "(X b, diag(X V X')) from tables, or None."},
    {"rows_predict", py_rows_predict, METH_VARARGS, "(X b, diag(X V X')) from the entries of each row."},
    {"gram_many", py_gram_many, METH_VARARGS, "X' diag(w) X B, a row at a time."},
    {"cell_map", py_cell_map, METH_VARARGS, "The observed combinations of factor levels, or None."},
    {"cell_moments", py_cell_moments, METH_VARARGS, "Weighted basis moments of each cell."},
    {"cell_mult", py_cell_mult, METH_VARARGS, "(X'WX + diag(ridge)) B from the moments."},
    {"cell_factor", py_cell_factor, METH_VARARGS, "Cholesky factors of blocks of moments, or None."},
    {"cell_solve", py_cell_solve, METH_VARARGS, "Solve with the factors of cell_factor()."},
    {"cell_transform", py_cell_transform, METH_VARARGS, "The change of basis of a factorial, or its transpose."},
    {"pair_moments", py_pair_moments, METH_VARARGS, "Weighted basis moments by pairs of factor levels."},
    {"patterns_new", py_patterns_new, METH_VARARGS, "A table of distinct rows across batches."},
    {"patterns_add", py_patterns_add, METH_VARARGS, "Add a batch: the rows of its new patterns, or None when full."},
    {"patterns_totals", py_patterns_totals, METH_VARARGS, "Counts and sums of the patterns."},
    /* a2yq */
    {"group_sum", py_group_sum, METH_VARARGS, "Sums of the columns of a matrix within groups."},
    {"crosstabs", py_crosstabs, METH_VARARGS, "Weighted crosstabs of codes, as compressed sparse rows."},
    {"group_lookup", py_group_lookup, METH_VARARGS, "values[codes], NaN outside 1..G."},
    {"group_nested", py_group_nested, METH_VARARGS, "Is the second code nested in the first?"},
    {"group_code", py_group_code, METH_VARARGS, "Codes of an integer or float vector."},
    {"group_code_pair", py_group_code_pair, METH_VARARGS, "Combined codes of two codings."},
    {"row_groups", py_row_groups, METH_VARARGS, "Groups of identical rows by integer and double key columns."},
    {"blas_threads", py_blas_threads, METH_VARARGS, "The number of threads of SciPy's BLAS (None: not controlled), set to n if it is given."},
    {"accelerate_state", py_accelerate_state, METH_NOARGS, "Whether Accelerate is on one thread here, and whether a kernel has kept it to one since the last call (None: not controlled)."},
    {"max_threads", py_max_threads, METH_NOARGS, "OpenMP's maximum number of threads (1 without OpenMP, or in a forked process)."},
    {"min_chunk_rows", py_min_chunk_rows, METH_VARARGS, "The minimum rows of a threaded reduction's chunk (tests)."},
    /* w0a0 */
    {"col_norms", py_col_norms, METH_O, "Scaled Euclidean column norms."},
    {"center_rows", py_center_rows, METH_O, "Number of rows in the centering prototype."},
    {"center_check", py_center_check, METH_VARARGS, "Check and clean a prototype shift transform."},
    {"center_closed", py_center_closed, METH_VARARGS, "Construct the closed shift transform."},
    {"qr_plan", py_qr_plan, METH_VARARGS, "Prepare a design QR rank decision."},
    {"qr_recheck", py_qr_recheck, METH_VARARGS, "Recheck suspect columns using observed norms."},
    {"qr_update", py_qr_update, METH_VARARGS, "Apply a QR coefficient correction and check convergence."},
    {"chol_pivot", py_chol_pivot, METH_VARARGS, "Pivoted Cholesky factor with limited pivoting."},
    /* (keep this line between the w0a0 and jbye entries) */
    /* jbye */
    /* 3x7y */
    /* m6nd */
    /* c190 */
    /* 6099 */
    {"sql_predict", py_sql_predict, METH_VARARGS, "X B of a remote design as SQL expressions and joins."},
    /* 0hc1 */
    {"sql_estimate", py_sql_estimate, METH_VARARGS, "The statements of the estimate of compressed products."},
    {"graph_stages", py_graph_stages, METH_VARARGS, "Schedule a scoped graph."},
    {"block_rows", py_block_rows, METH_VARARGS, "Rows per dense block, optionally for a subset repair."},
    {"group_size", py_group_size, METH_VARARGS, "Values in a batch of grouped Gram matrices."},
    {"compress_plan", py_compress_plan, METH_VARARGS, "Automatic compression rule and cell cap."},
    {"compress_ok", py_compress_ok, METH_VARARGS, "Does the estimated cell count justify compression?"},
    {"scan_limit", py_scan_limit, METH_VARARGS, "Maximum cells for a compressed trial."},
    {"cell_design", py_cell_design, METH_VARARGS, "The design of the cells of a compressed scan."},
    {"cell_colsums", py_cell_colsums, METH_VARARGS, "Column sums of the design of cells, by weight and group."},
    /* e711 */
    {"sql_translate", py_sql_translate, METH_VARARGS, "A statement in the SQL of another database."},
    {"sql_within", py_sql_within, METH_VARARGS, "Grouped covariance plan for a within Gram."},
    {"sql_repeatable", py_sql_repeatable, METH_VARARGS, "Whether identical expressions can share a column."},
    {"sql_fusible", py_sql_fusible, METH_VARARGS, "Whether a statement can be put with others."},
    {"sql_fuse", py_sql_fuse, METH_VARARGS, "The plan of several statements as fewer."},
    {"sql_quote", py_sql_quote, METH_VARARGS, "Identifiers quoted as DuckDB's driver does."},
    {"sql_vnames", py_sql_vnames, METH_VARARGS, "Names of numeric columns in the base statement."},
    {"sql_request", py_sql_request, METH_VARARGS, "The scan statements and item map of a request."},
    {"remote_gram", py_remote_gram, METH_VARARGS, "X'WX of a remote design from the sums by cell."},
    {"remote_xty", py_remote_xty, METH_VARARGS, "X'WY of a remote design from the sums by cell."},
    {"remote_gsum", py_remote_gsum, METH_VARARGS, "Sums of the columns by group of a remote design."},
    {"remote_na", py_remote_na, METH_VARARGS, "The rules for missing values on X'X, X'y and Y'Y."},
    {"remote_na_gsum", py_remote_na_gsum, METH_VARARGS, "The rules for missing values on sums by group."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_core", "The shared C core of XtX.", -1, methods,
    NULL, NULL, NULL, NULL
};

PyMODINIT_FUNC PyInit__core(void)
{
    load_pid = current_pid();
    import_array();
    if (load_blas() < 0) return NULL;
    PyObject *m = PyModule_Create(&module);
    if (!m) return NULL;
    PyObject *max_cells = PyFloat_FromDouble(XTX_COMPRESS_MAX);
    PyObject *fraction = PyFloat_FromDouble(XTX_SAMPLE_RATIO);
    if (!max_cells || !fraction || PyModule_AddIntConstant(m, "TABLE_CAP", XTX_TABLE_CAP) < 0 ||
        PyModule_AddIntConstant(m, "DENSE_CHUNK", XTX_DENSE_CHUNK) < 0 ||
        PyModule_AddIntConstant(m, "GROUP_MAX", XTX_GROUP_MAX) < 0 ||
        PyModule_AddIntConstant(m, "QR_STEPS", XTX_QR_STEPS) < 0 ||
        PyModule_AddIntConstant(m, "QR_REFINE", XTX_QR_REFINE) < 0 ||
        PyModule_AddIntConstant(m, "QR_CENTER", XTX_QR_CENTER) < 0 ||
        PyModule_AddObjectRef(m, "COMPRESS_MAX", max_cells) < 0 ||
        PyModule_AddObjectRef(m, "SAMPLE_RATIO", fraction) < 0) {
        Py_CLEAR(m);
    }
    Py_XDECREF(max_cells);
    Py_XDECREF(fraction);
    return m;
}
