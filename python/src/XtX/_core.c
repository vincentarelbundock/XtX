/*
 *  XtX._core: the shared C core of XtX (core/xtx_core.h) for Python.
 *
 *  The host hooks: scratch memory is a per-thread arena freed when the
 *  call returns, errors jump back to the wrapper (which raises), and the
 *  BLAS is SciPy's (scipy.linalg.cython_blas, the library NumPy and SciPy
 *  already load).
 *
 *  A design reaches the core as a list of terms, each a tuple
 *  (off, count, components); a component is ("f", var, codes, contrast)
 *  -- int32 codes (1-based, 0 for missing) and a Fortran-ordered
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
#include <time.h>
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

typedef struct arena_block {
    struct arena_block *prev;
    /* (max_align_t padding: the data that follows is aligned for doubles) */
    union { double d; void *p; long long l; } align;
} arena_block;

static XTX_TLS arena_block *arena_head = NULL;
static XTX_TLS jmp_buf *error_env = NULL;
static XTX_TLS char error_msg[512];
/* While run_core() runs on the main thread: its Python state. */
static XTX_TLS PyThreadState *main_state = NULL;
static unsigned long main_thread;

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

/* The core calls this between batches of work, outside of its parallel regions, with nothing half done. Python's
   handler of Ctrl+C runs on the main thread, which has to take the GIL for it: at most every 50 ms. */
static double seconds(void)
{
    struct timespec t;
    timespec_get(&t, TIME_UTC);
    return (double) t.tv_sec + 1e-9 * (double) t.tv_nsec;
}

static XTX_TLS double last_poll;

static void check_interrupt(void)
{
    if (!main_state || !error_env) return;
    double now = seconds();
    if (now >= last_poll && now - last_poll < 0.05) return;
    last_poll = now;
    PyEval_RestoreThread(main_state);
    int stop = PyErr_CheckSignals();
    main_state = PyEval_SaveThread();
    if (stop) {
	error_msg[0] = '\0'; /* (the handler's exception is set) */
	longjmp(*error_env, 1);
    }
}

void (*const xtx_check_interrupt)(void) = check_interrupt;

typedef void (*dgemm_t)(char *, char *, int *, int *, int *, double *, double *, int *,
			double *, int *, double *, double *, int *);
typedef void (*dgemv_t)(char *, int *, int *, double *, double *, int *, double *, int *,
			double *, double *, int *);
typedef void (*dsyrk_t)(char *, char *, int *, int *, double *, double *, int *, double *,
			double *, int *);
typedef void (*dtrmm_t)(char *, char *, char *, char *, int *, int *, double *, double *,
			int *, double *, int *); /* (and dtrsm) */
typedef void (*dpotrf_t)(char *, int *, double *, int *, int *);

static dgemm_t blas_dgemm;
static dgemv_t blas_dgemv;
static dsyrk_t blas_dsyrk;
static dtrmm_t blas_dtrmm, blas_dtrsm;
static dpotrf_t lapack_dpotrf;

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

void xtx_dtrmm(const char *side, const char *uplo, const char *transa, const char *diag,
	       int m, int n, double alpha, const double *A, int lda, double *B, int ldb)
{
    int threads = accelerate_begin();
    blas_dtrmm((char *) side, (char *) uplo, (char *) transa, (char *) diag, &m, &n, &alpha,
	       (double *) A, &lda, B, &ldb);
    accelerate_end(threads);
}

void xtx_dtrsm(const char *side, const char *uplo, const char *transa, const char *diag,
	       int m, int n, double alpha, const double *A, int lda, double *B, int ldb)
{
    int threads = accelerate_begin();
    blas_dtrsm((char *) side, (char *) uplo, (char *) transa, (char *) diag, &m, &n, &alpha,
	       (double *) A, &lda, B, &ldb);
    accelerate_end(threads);
}

int xtx_dpotrf(const char *uplo, int n, double *A, int lda)
{
    int info, threads = accelerate_begin();
    lapack_dpotrf((char *) uplo, &n, A, &lda, &info);
    accelerate_end(threads);
    return info;
}

static void *blas_pointer(PyObject *capi, const char *name)
{
    PyObject *cap = PyDict_GetItemString(capi, name);
    if (!cap) {
	PyErr_Format(PyExc_ImportError, "scipy.linalg has no %s", name);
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
    blas_dtrmm = blas_dsyrk ? (dtrmm_t) blas_pointer(capi, "dtrmm") : NULL;
    blas_dtrsm = blas_dtrmm ? (dtrmm_t) blas_pointer(capi, "dtrsm") : NULL;
    Py_DECREF(capi);
    if (!blas_dtrsm || !(mod = PyImport_ImportModule("scipy.linalg.cython_lapack"))) return -1;
    capi = PyObject_GetAttrString(mod, "__pyx_capi__");
    Py_DECREF(mod);
    if (!capi) return -1;
    lapack_dpotrf = (dpotrf_t) blas_pointer(capi, "dpotrf");
    Py_DECREF(capi);
    return lapack_dpotrf ? 0 : -1;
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
    /* (a signal handler can call the core again, from check_interrupt()) */
    jmp_buf *outer_env = error_env;
    PyThreadState *outer_state = main_state;
    arena_block *mark = arena_head;
    main_state = PyThread_get_thread_ident() == main_thread ? ts : NULL;
    last_poll = main_state ? seconds() : 0;
    error_env = &env;
    if (setjmp(env) == 0) job(arg);
    else failed = 1;
    error_env = outer_env;
    main_state = outer_state;
    arena_free_to(mark);
    PyEval_RestoreThread(ts);
    if (failed) {
	if (error_msg[0])
	    PyErr_SetString(strncmp(error_msg, "cannot allocate", 15) ? PyExc_RuntimeError : PyExc_MemoryError, error_msg);
	return -1;
    }
    return 0;
}

/* The calls into the core, as jobs for run_core(). */
typedef struct { const sctx *S; int T; double *X; } fill_job;
static void do_fill(void *v) { fill_job *a = v; xtx_core_fill(a->S, XTX_ROWS_FORMULAIC, NAN, NULL, a->S->p, a->T, a->X); }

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
    xtx_rows *R = xtx_rows_new(a->S, XTX_ROWS_FORMULAIC, NAN);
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

typedef struct {
    const sctx *S;
    const double *w, *Y;
    int K, T;
    double *G, *rhs;
    int ok;
    const xtx_square *squares;
    int count;
} gram_job;
static void do_gram(void *v)
{
    gram_job *a = v;
    if (a->rhs)
	a->ok = xtx_core_struct_multi(a->S, a->w, a->Y, a->K, a->T, a->G, a->rhs, a->squares, a->count);
    else
	xtx_core_struct_gram(a->S, a->w, a->T, a->G);
}

typedef struct { const sctx *S; int G, Q; } rows_job;
static void do_rows(void *v) { rows_job *a = v; a->Q = xtx_core_gsum_fits(a->S, 1, &a->G) ? xtx_core_gsum_rows(a->S) : -1; }

typedef struct {
    const sctx *S; const int *codes; int G; const double *w;
    int T; double *mat;
} gsum_job;
static void do_gsum(void *v)
{
    gsum_job *a = v;
    xtx_core_struct_gsum(a->S, 1, &a->codes, &a->G, a->w, a->T, &a->mat);
}

/* ------------------------------------------------------------------------
   The design of the kernels, _core.Design(n, p, terms): an sctx from a list
   of terms (first column, columns, components), a component ("n", variable,
   values) or ("f", variable, codes, contrasts), with contrasts a table or
   (index map, columns). It is read and checked here once, and the kernels
   take the object. It keeps the arrays that the terms point to.
   ------------------------------------------------------------------------ */

typedef struct {
    sctx S;
    char *store;      /* the terms' component arrays (xtx_core_term_store()) */
    PyObject *keep;   /* list of the arrays the terms point to */
    PyObject *terms;  /* the terms with these arrays, in tuples: a change of what the design was made from is none here */
    int nvar;         /* the variables are 0 .. nvar - 1 */
} design;

static void design_free(design *D)
{
    PyMem_Free(D->S.t);
    D->S.t = NULL;
    PyMem_Free(D->store);
    D->store = NULL;
    Py_CLEAR(D->keep);
    Py_CLEAR(D->terms);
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

/* (the design holds the array from here on: `a` stays valid) */
static int keep(design *D, PyArrayObject *a)
{
    int r = PyList_Append(D->keep, (PyObject *) a);
    Py_DECREF(a);
    return r;
}

/* Steals `item`, NULL after an error. */
static int put(PyObject *tuple, Py_ssize_t i, PyObject *item)
{
    if (!item) return -1;
    PyTuple_SET_ITEM(tuple, i, item);
    return 0;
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
    if (n < 0 || p < 0) {
	PyErr_SetString(PyExc_ValueError, "a design has a number of rows and of columns");
	return -1;
    }
    D->S.n = n;
    D->S.p = p;
    D->S.nt = 0;
    int next = 0;
    D->terms = PyTuple_New(nt);
    if (!D->terms) return -1;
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
	if (!PyTuple_Check(term)) {
	    PyErr_SetString(PyExc_TypeError, "a term is a tuple: first column, columns, components");
	    return -1;
	}
	if (!PyArg_ParseTuple(term, "iiO!", &off, &count, &PyList_Type, &comps)) return -1;
	sterm *T = &D->S.t[D->S.nt++];
	Py_ssize_t nc = PyList_GET_SIZE(comps);
	/* the kernels write a term's columns off .. off + count - 1 of buffers of p columns, and need every column */
	if (off != next || count < 0 || (nc == 0 && count != 1) || (long long) off + count > p) {
	    PyErr_SetString(PyExc_ValueError, "terms must cover each column once in order");
	    return -1;
	}
	next += count;
	PyObject *kept = PyTuple_New(nc);
	if (put(D->terms, k, kept ? Py_BuildValue("iiN", off, count, kept) : NULL) < 0) return -1;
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
	    if (var < 0 || var == INT_MAX) {
		PyErr_SetString(PyExc_ValueError, "invalid term component");
		return -1;
	    }
	    if (var >= D->nvar) D->nvar = var + 1;
	    if (kind[0] == 'f') {
		PyObject *codes_o, *cm_o;
		if (!PyArg_ParseTuple(comp, "siOO", &kind, &var, &codes_o, &cm_o)) return -1;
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
		    /* (a copy: the kernels write where the map says) */
		    PyArrayObject *map = (PyArrayObject *) PyArray_FromAny(map_o, PyArray_DescrFromType(NPY_INT32), 0, 0,
			NPY_ARRAY_IN_ARRAY | NPY_ARRAY_ENSURECOPY, NULL);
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
		    if (keep(D, map) < 0 ||
			put(kept, c, Py_BuildValue("siO(Oi)", "f", var, (PyObject *) codes, (PyObject *) map, fnc)) < 0) return -1;
		    xtx_core_term_factor_map(T, var, 1, cp, 0, mp, nrc, fnc);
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
		if (keep(D, cm) < 0 ||
		    put(kept, c, Py_BuildValue("siOO", "f", var, (PyObject *) codes, (PyObject *) cm)) < 0) return -1;
		xtx_core_term_factor(T, var, 1, cp, 0, cmp, nrc, fnc);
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
		if (keep(D, x) < 0 || put(kept, c, Py_BuildValue("siO", "n", var, (PyObject *) x)) < 0) return -1;
		xtx_core_term_numeric(T, var, xp, nnc);
	    }
	}
	xtx_core_term_end(T);
	if (T->kc < 0 || T->ns < 0 || (long long) T->kc * T->ns != count) {
	    PyErr_SetString(PyExc_ValueError, "a term's components do not make its count of columns");
	    return -1;
	}
    }
    if (next == p) return 0;
    PyErr_SetString(PyExc_ValueError, "terms must cover each column once in order");
    return -1;
}

typedef struct {
    PyObject_HEAD
    design D;
} py_design;

static void design_dealloc(PyObject *self)
{
    design_free(&((py_design *) self)->D);
    Py_TYPE(self)->tp_free(self);
}

static PyObject *design_new(PyTypeObject *type, PyObject *args, PyObject *kwargs)
{
    Py_ssize_t n;
    int p;
    PyObject *terms;
    if (kwargs && PyDict_GET_SIZE(kwargs)) { PyErr_SetString(PyExc_TypeError, "Design(n, p, terms)"); return NULL; }
    if (!PyArg_ParseTuple(args, "niO", &n, &p, &terms)) return NULL;
    py_design *self = (py_design *) type->tp_alloc(type, 0);
    if (!self) return NULL;
    if (design_build(&self->D, n, p, terms) < 0) { Py_DECREF(self); return NULL; }
    return (PyObject *) self;
}

/* A component for others: an index map is a copy, since a caller can make the
   design's own writeable again and the kernels write where it says. */
static PyObject *component_out(PyObject *comp)
{
    PyObject *cm = PyTuple_GET_SIZE(comp) > 3 ? PyTuple_GET_ITEM(comp, 3) : NULL;
    if (!cm || !PyTuple_Check(cm)) return Py_NewRef(comp);
    PyObject *map = PyArray_NewCopy((PyArrayObject *) PyTuple_GET_ITEM(cm, 0), NPY_CORDER);
    return map ? Py_BuildValue("OOO(NO)", PyTuple_GET_ITEM(comp, 0), PyTuple_GET_ITEM(comp, 1), PyTuple_GET_ITEM(comp, 2), map,
			       PyTuple_GET_ITEM(cm, 1)) : NULL;
}

/* The terms as Design() takes them, in lists of their own. */
static PyObject *design_terms(PyObject *self, void *closure)
{
    PyObject *terms = PySequence_List(((py_design *) self)->D.terms);
    (void) closure;
    for (Py_ssize_t k = 0; terms && k < PyList_GET_SIZE(terms); k++) {
	PyObject *term = PyList_GET_ITEM(terms, k), *comps = PySequence_List(PyTuple_GET_ITEM(term, 2));
	for (Py_ssize_t c = 0; comps && c < PyList_GET_SIZE(comps); c++) {
	    PyObject *comp = component_out(PyList_GET_ITEM(comps, c));
	    if (comp) PyList_SetItem(comps, c, comp);
	    else Py_CLEAR(comps);
	}
	PyObject *copy = comps ? Py_BuildValue("OON", PyTuple_GET_ITEM(term, 0), PyTuple_GET_ITEM(term, 1), comps) : NULL;
	if (copy) PyList_SetItem(terms, k, copy);
	else Py_CLEAR(terms);
    }
    return terms;
}

/* (copied and pickled by its terms) */
static PyObject *design_reduce(PyObject *self, PyObject *noargs)
{
    const py_design *x = (const py_design *) self;
    (void) noargs;
    PyObject *terms = design_terms(self, NULL);
    return terms ? Py_BuildValue("O(niN)", Py_TYPE(self), (Py_ssize_t) x->D.S.n, x->D.S.p, terms) : NULL;
}

static PyMethodDef design_methods[] = {
    {"__reduce__", design_reduce, METH_NOARGS, NULL},
    {NULL, NULL, 0, NULL}
};

static PyGetSetDef design_fields[] = {
    {"terms", design_terms, NULL, "The terms, a new list of them: a change of it is none of the design.", NULL},
    {NULL, NULL, NULL, NULL, NULL}
};

static PyTypeObject DesignType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "XtX._core.Design",
    .tp_doc = "The terms of a design, checked once for the kernels: Design(n, p, terms).",
    .tp_basicsize = sizeof(py_design),
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_new = design_new,
    .tp_dealloc = design_dealloc,
    .tp_methods = design_methods,
    .tp_getset = design_fields,
};

/* For PyArg_ParseTuple(): the format "O&" with this function reads a design,
   and with optional_design() a design or None (NULL). */
static int a_design(PyObject *o, void *out)
{
    if (!PyObject_TypeCheck(o, &DesignType)) {
	PyErr_Format(PyExc_TypeError, "expected a _core.Design, not %s", Py_TYPE(o)->tp_name);
	return 0;
    }
    *(const design **) out = &((py_design *) o)->D;
    return 1;
}

static int optional_design(PyObject *o, void *out)
{
    if (o != Py_None) return a_design(o, out);
    *(const design **) out = NULL;
    return 1;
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
    if (!PyArray_NDIM(a) || PyArray_DIM(a, 0) != n) {
	Py_DECREF(a);
	PyErr_SetString(PyExc_ValueError, "one row per row of the design");
	return -1;
    }
    if (PyArray_NDIM(a) == 2 && PyArray_DIM(a, 1) > INT_MAX) {
	Py_DECREF(a);
	PyErr_SetString(PyExc_OverflowError, "too many response columns");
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
    int nthreads;
    PyObject *out = NULL;
    const design *D;
    if (!PyArg_ParseTuple(args, "O&i", a_design, &D, &nthreads)) return NULL;
    Py_ssize_t n = D->S.n;
    int p = D->S.p;
    npy_intp dims[2] = {n, p};
    out = PyArray_EMPTY(2, dims, NPY_FLOAT64, 1);
    if (!out) goto fail;
    double *X = (double *) PyArray_DATA((PyArrayObject *) out);
    fill_job job = {&D->S, threads_of(nthreads), X};
    if (run_core(do_fill, &job) < 0) goto fail;
    return out;
fail:
    Py_XDECREF(out);
    return NULL;
}

/* (indptr, indices, data) of the CSC form of the dense matrix: int32
   indices, or int64 when the rows or the non-zero entries exceed int32
   (scipy.sparse takes either) or when `wide` (for the tests). */
static PyObject *py_sparse(PyObject *self, PyObject *args)
{
    int wide = 0, nthreads = 1;
    PyObject *indptr = NULL, *indices = NULL, *data = NULL;
    const design *D;
    sparse_job job = {0};
    if (!PyArg_ParseTuple(args, "O&|pi", a_design, &D, &wide, &nthreads)) return NULL;
    int p = D->S.p;
    job.S = &D->S;
    job.T = threads_of(nthreads);
    job.wide = wide;
    job.cp = (int64_t *) malloc(((size_t) p + 1) * sizeof(int64_t));
    if (!job.cp) { PyErr_NoMemory(); goto fail; }
    if (run_core(do_sparse, &job) < 0) goto fail;
    if (job.status == 1) { PyErr_NoMemory(); goto fail; }
    free(job.cp); job.cp = NULL;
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
    return NULL;
fail_py:
    Py_XDECREF(indptr);
    Py_XDECREF(indices);
    Py_XDECREF(data);
    return NULL;
}

static PyObject *py_struct_ok(PyObject *self, PyObject *args)
{
    double cap;
    const design *D;
    xtx_scan *scans = NULL;
    int ok = 0;
    if (!PyArg_ParseTuple(args, "O&d", a_design, &D, &cap)) return NULL;
    scans = (xtx_scan *) PyMem_Calloc(D->nvar > 0 ? D->nvar : 1, sizeof(xtx_scan));
    if (!scans) { PyErr_NoMemory(); goto fail; }
    ok_job job = {&D->S, cap, scans, 0};
    if (run_core(do_ok, &job) < 0) goto fail;
    ok = job.ok;
    PyMem_Free(scans);
    return PyLong_FromLong(ok);
fail:
    PyMem_Free(scans);
    return NULL;
}

static PyObject *py_gram(PyObject *self, PyObject *args)
{
    int nthreads, K, count = 0;
    PyObject *ranges = NULL, *squares = NULL;
    xtx_square *sq = NULL;
    PyObject *w_o, *Y_o, *out = NULL, *rhs = NULL;
    PyArrayObject *w = NULL, *Y = NULL;
    const design *D;
    if (!PyArg_ParseTuple(args, "O&OOi|O!", a_design, &D, &w_o, &Y_o, &nthreads,
                          &PyTuple_Type, &ranges)) return NULL;
    Py_ssize_t n = D->S.n;
    int p = D->S.p;
    if (w_o != Py_None) {
	w = as_array(w_o, NPY_FLOAT64, 0, 1);
	if (!w) goto fail;
	if (PyArray_SIZE(w) != n) { PyErr_SetString(PyExc_ValueError, "one weight per row"); goto fail; }
    }
    if (optional_matrix(Y_o, n, &Y, &K) < 0) goto fail;
    if (ranges && PyTuple_GET_SIZE(ranges)) {
        /* Only the requested disjoint response blocks have destinations.
           Validate without adding the offsets until each range fits. */
        Py_ssize_t m = PyTuple_GET_SIZE(ranges);
        if (m > K) {
            PyErr_SetString(PyExc_ValueError, "invalid response square request");
            goto fail;
        }
        count = (int) m;
        sq = PyMem_Calloc(count, sizeof(*sq));
        if (!sq) { PyErr_NoMemory(); goto fail; }
        int end = 0;
        double area = 0;
        for (int i = 0; i < count; i++) {
            PyObject *range = PyTuple_GET_ITEM(ranges, i);
            int first, q;
            if (!PyTuple_Check(range)) {
                PyErr_SetString(PyExc_TypeError, "expected (first, width) for each response square");
                goto fail;
            }
            if (!PyArg_ParseTuple(range, "ii", &first, &q)) goto fail;
            if (first < end || first >= K || q < 1 || q > K - first) {
                PyErr_SetString(PyExc_ValueError, "invalid response square range");
                goto fail;
            }
            end = first + q;
            area += (double) q * q;
            sq[i].first = first;
            sq[i].width = q;
        }
        /* The core needs at least one accumulator covering every square.
           Decline before allocating any output when that cannot fit. */
        if (area * sizeof(double) > XTX_RED_MAX_BYTES) {
            out = Py_NewRef(Py_None);
            goto done;
        }
        squares = PyTuple_New(count);
        if (!squares) goto fail;
        for (int i = 0; i < count; i++) {
            npy_intp shape[2] = {sq[i].width, sq[i].width};
            PyObject *z = PyArray_EMPTY(2, shape, NPY_FLOAT64, 1);
            if (!z) goto fail;
            PyTuple_SET_ITEM(squares, i, z);
            sq[i].out = PyArray_DATA((PyArrayObject *) z);
        }
    }
    npy_intp dims[2] = {p, p};
    out = PyArray_EMPTY(2, dims, NPY_FLOAT64, 1);
    if (!out) goto fail;
    if (Y) {
	dims[1] = K;
	rhs = PyArray_EMPTY(2, dims, NPY_FLOAT64, 1);
	if (!rhs) goto fail;
    }
    {
	const double *wp = w ? (const double *) PyArray_DATA(w) : NULL;
	const double *Yp = Y ? (const double *) PyArray_DATA(Y) : NULL;
	double *G = (double *) PyArray_DATA((PyArrayObject *) out);
	double *B = rhs ? (double *) PyArray_DATA((PyArrayObject *) rhs) : NULL;
	gram_job job = {&D->S, wp, Yp, K, threads_of(nthreads), G, B, 1, sq, count};
	if (run_core(do_gram, &job) < 0) goto fail;
	if (!job.ok) {
	    Py_CLEAR(rhs);
	    Py_CLEAR(squares);
	    Py_SETREF(out, Py_NewRef(Py_None));
	}
    }
done:
    Py_XDECREF(w);
    Py_XDECREF(Y);
    PyMem_Free(sq);
    if (squares) return Py_BuildValue("NNN", out, rhs, squares);
    return rhs ? Py_BuildValue("NN", out, rhs) : out;
fail:
    PyMem_Free(sq);
    Py_XDECREF(squares);
    Py_XDECREF(w);
    Py_XDECREF(Y);
    Py_XDECREF(rhs);
    Py_XDECREF(out);
    return NULL;
}

typedef struct { const sctx *S; const double *w; int T; double *out; } gdiag_job;
static void do_gram_diag(void *v) { gdiag_job *a = v; xtx_core_gram_diag(a->S, a->w, a->T, a->out); }

/* gram_diag(design, w, nthreads): diag(X' diag(w) X). */
static PyObject *py_gram_diag(PyObject *self, PyObject *args)
{
    int nthreads;
    PyObject *w_o, *out = NULL;
    PyArrayObject *w = NULL;
    const design *D;
    if (!PyArg_ParseTuple(args, "O&Oi", a_design, &D, &w_o, &nthreads)) return NULL;
    Py_ssize_t n = D->S.n;
    int p = D->S.p;
    if (w_o != Py_None) {
	w = as_array(w_o, NPY_FLOAT64, 0, 1);
	if (!w) goto done;
	if (PyArray_SIZE(w) != n) { PyErr_SetString(PyExc_ValueError, "one weight per row"); goto done; }
    }
    npy_intp dim = p;
    out = PyArray_EMPTY(1, &dim, NPY_FLOAT64, 0);
    if (!out) goto done;
    gdiag_job job = {&D->S, w ? (const double *) PyArray_DATA(w) : NULL, threads_of(nthreads),
		     (double *) PyArray_DATA((PyArrayObject *) out)};
    if (run_core(do_gram_diag, &job) < 0) Py_CLEAR(out);
done:
    Py_XDECREF(w);
    return out;
}

typedef struct { const sctx *A, *B; const double *w; int T, ok; double *out; } cross_job;
static void do_cross(void *v)
{
    cross_job *a = v;
    a->ok = xtx_core_cross(a->A, a->B, a->w, XTX_TABLE_CAP, a->T, a->out);
}

/* cross(design, design2, w, nthreads): X' diag(w) Y, or None when the
   core prefers the row entries. */
static PyObject *py_cross(PyObject *self, PyObject *args)
{
    int nthreads;
    PyObject *w_o, *out = NULL;
    PyArrayObject *w = NULL;
    const design *A, *B;
    if (!PyArg_ParseTuple(args, "O&O&Oi", a_design, &A, a_design, &B, &w_o, &nthreads)) return NULL;
    Py_ssize_t n = A->S.n;
    if (B->S.n != n) { PyErr_SetString(PyExc_ValueError, "designs of different sizes"); return NULL; }
    if (w_o != Py_None) {
	w = as_array(w_o, NPY_FLOAT64, 0, 1);
	if (!w) goto done;
	if (PyArray_SIZE(w) != n) { PyErr_SetString(PyExc_ValueError, "one weight per row"); goto done; }
    }
    npy_intp dims[2] = {A->S.p, B->S.p};
    out = PyArray_EMPTY(2, dims, NPY_FLOAT64, 1);
    if (!out) goto done;
    cross_job job = {&A->S, &B->S, w ? (const double *) PyArray_DATA(w) : NULL, threads_of(nthreads), 0,
		     (double *) PyArray_DATA((PyArrayObject *) out)};
    if (run_core(do_cross, &job) < 0) Py_CLEAR(out);
    else if (!job.ok) { Py_DECREF(out); out = Py_NewRef(Py_None); }
done:
    Py_XDECREF(w);
    return out;
}

static PyObject *py_gsum(PyObject *self, PyObject *args)
{
    int G, nthreads;
    PyObject *codes_o, *w_o, *out = NULL;
    PyArrayObject *w = NULL, *codes = NULL;
    const design *D;
    if (!PyArg_ParseTuple(args, "O&OiOi", a_design, &D, &codes_o, &G, &w_o, &nthreads)) return NULL;
    Py_ssize_t n = D->S.n;
    int p = D->S.p;
    codes = as_array(codes_o, NPY_INT32, 0, 1);
    if (!codes) goto done;
    if (PyArray_SIZE(codes) != n) { PyErr_SetString(PyExc_ValueError, "one code per row"); goto done; }
    const int *c = (const int *) PyArray_DATA(codes);
    for (Py_ssize_t i = 0; i < n; i++)
	if (c[i] < 1 || c[i] > G) { PyErr_SetString(PyExc_ValueError, "group codes must be in 1..G"); goto done; }
    if (w_o != Py_None) {
	w = as_array(w_o, NPY_FLOAT64, 0, 1);
	if (!w) goto done;
	if (PyArray_SIZE(w) != n) { PyErr_SetString(PyExc_ValueError, "one weight per row"); goto done; }
    }
    rows_job rj = {&D->S, G, 0};
    if (run_core(do_rows, &rj) < 0) goto done;
    if (rj.Q < 0) { out = Py_NewRef(Py_None); goto done; }
    npy_intp dims[2] = {rj.Q, G};
    out = PyArray_ZEROS(2, dims, NPY_FLOAT64, 1);
    if (!out) goto done;
    gsum_job job = {&D->S, c, G, w ? (const double *) PyArray_DATA(w) : NULL, threads_of(nthreads),
		    (double *) PyArray_DATA((PyArrayObject *) out)};
    if (run_core(do_gsum, &job) < 0) Py_CLEAR(out);
done:
    Py_XDECREF(codes);
    Py_XDECREF(w);
    return out;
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

/* The joint rows of one or two designs: a Design, or (design, scale, design2,
   scale2, columns), row i being scale[i] x1_i + scale2[i] x2_i, a scale None or
   one number per row, and the selected columns 0-based int32, or None for all. */
typedef struct {
    const design *D, *D2;    /* D2: NULL for one design */
    Py_ssize_t n;
    int p;
    PyArrayObject *s, *s2, *cols;
} jspec;

static void jspec_free(jspec *J)
{
    Py_XDECREF(J->s); Py_XDECREF(J->s2); Py_XDECREF(J->cols);
}

static PyArrayObject *row_scale(PyObject *o, Py_ssize_t n)
{
    PyArrayObject *s = as_array(o, NPY_FLOAT64, 0, 1);
    if (s && PyArray_SIZE(s) != n) {
	Py_CLEAR(s);
	PyErr_SetString(PyExc_ValueError, "one scale per row");
    }
    return s;
}

static int jspec_build(jspec *J, PyObject *spec)
{
    PyObject *s_o = Py_None, *s2_o = Py_None, *cols_o = Py_None;
    memset(J, 0, sizeof(*J));
    if (PyTuple_Check(spec)) {
	if (!PyArg_ParseTuple(spec, "O&OO&OO", a_design, &J->D, &s_o, optional_design, &J->D2, &s2_o, &cols_o)) return -1;
    } else if (!a_design(spec, &J->D)) return -1;
    J->n = J->D->S.n;
    J->p = J->D->S.p;
    if (J->D2 ? J->D2->S.n != J->n || J->D2->S.p != J->p : s2_o != Py_None) {
	PyErr_SetString(PyExc_ValueError, "designs of different sizes");
	return -1;
    }
    if (s_o != Py_None && !(J->s = row_scale(s_o, J->n))) return -1;
    if (s2_o != Py_None && !(J->s2 = row_scale(s2_o, J->n))) return -1;
    if (cols_o != Py_None) {
	J->cols = as_array(cols_o, NPY_INT32, 0, 1);
	if (!J->cols) return -1;
	const int *c = (const int *) PyArray_DATA(J->cols);
	for (npy_intp k = 0; k < PyArray_SIZE(J->cols); k++)
	    if (c[k] < 0 || c[k] >= J->p) { PyErr_SetString(PyExc_IndexError, "column index out of range"); return -1; }
    }
    return 0;
}

/* Build the row representation within the current core allocation arena. */
static void jspec_rows(const jspec *A, xtx_jrows *J)
{
    xtx_rows *R = xtx_rows_new(&A->D->S, XTX_ROWS_FORMULAIC, NAN);
    xtx_rows *R2 = A->D2 ? xtx_rows_new(&A->D2->S, XTX_ROWS_FORMULAIC, NAN) : NULL;
    xtx_jrows_init(J, R, A->s ? (const double *) PyArray_DATA(A->s) : NULL, A->n,
                   R2, A->s2 ? (const double *) PyArray_DATA(A->s2) : NULL, A->n);
}

/* The row-entry kernels (xtx_rows_*), for designs the structured kernels
   decline: the entries of each row in formulaic's order of products, a
   missing code as NaN.  One entry point, rows(op, spec, ...), spec the joint
   rows (jspec) with every column: op 0 X B, 1 X' W
   (by group when grp is given), 2 X' diag(w) X, 3 diag(X V X'), 4 whether
   each row's entries are finite, 5 the dense matrix, 6
   diag(X' diag(w) X) (w None for ones). */
typedef struct {
    const jspec *X;
    int op, K, G, T;
    const double *A;
    const int *grp;
    void *out;
} rows_op_job;

static void predict_rows(const jspec *X, const xtx_jrows *J, const double *V,
                         int threads, double *q, const double *b, double *xb)
{
    xtx_partition g = {0};
    if (!X->s && !X->D2) g = xtx_factor_groups(&X->D->S);
    xtx_rows_predict(J, g.first, g.count ? g.count : X->n, V, threads, q, b, xb);
    xtx_expand_rows(g, X->n, q);
    if (xb) xtx_expand_rows(g, X->n, xb);
}

static void do_rows_op(void *v)
{
    rows_op_job *a = v;
    xtx_len n = a->X->n;
    xtx_jrows J;
    jspec_rows(a->X, &J);
    switch (a->op) {
    case 0: xtx_rows_mult(&J, NULL, n, a->A, a->K, a->T, (double *) a->out); break;
    case 1: xtx_rows_crossprod(&J, NULL, n, a->A, a->K, a->grp, a->G, a->T, (double *) a->out); break;
    case 2: xtx_rows_gram_sel(&J, NULL, 0, NULL, NULL, 0, NULL, n, a->A, NULL, 1, a->T, (double *) a->out); break;
    case 3: predict_rows(a->X, &J, a->A, a->T, (double *) a->out, NULL, NULL); break;
    case 5: xtx_rows_dense(&J, a->T, (double *) a->out); break;
    case 6: xtx_rows_gram_diag(&J, NULL, n, a->A, a->T, (double *) a->out); break;
    default: xtx_rows_finite(&J, a->T, (int *) a->out); break;
    }
}

static PyObject *py_rows(PyObject *self, PyObject *args)
{
    int op, nthreads, G;
    PyObject *spec, *A_o, *grp_o, *out = NULL;
    PyArrayObject *A = NULL, *grp = NULL;
    jspec X;
    if (!PyArg_ParseTuple(args, "iOOOii", &op, &spec, &A_o, &grp_o, &G, &nthreads)) return NULL;
    if (op < 0 || op > 6) { PyErr_SetString(PyExc_ValueError, "unknown operation"); return NULL; }
    if (jspec_build(&X, spec) < 0) goto fail;
    if (X.cols) { PyErr_SetString(PyExc_ValueError, "rows() takes every column"); goto fail; }
    Py_ssize_t n = X.n;
    int p = X.p;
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
		if (G < 0) { PyErr_SetString(PyExc_ValueError, "G must be non-negative"); goto fail; }
	    } else G = 1;
	    dims[0] = p; dims[1] = (npy_intp) K * G;
	}
    } else if (op == 2 || op == 6) {
	if (A_o != Py_None) {
	    A = as_array(A_o, NPY_FLOAT64, 0, 1);
	    if (!A) goto fail;
	    if (PyArray_SIZE(A) != n) { PyErr_SetString(PyExc_ValueError, "one weight per row"); goto fail; }
	}
	dims[0] = p; dims[1] = p;
	if (op == 6) nd = 1;
    } else if (op == 3) {
	A = as_array(A_o, NPY_FLOAT64, 1, 2);
	if (!A) goto fail;
	if (PyArray_NDIM(A) != 2 || PyArray_DIM(A, 0) != p || PyArray_DIM(A, 1) != p) {
	    PyErr_SetString(PyExc_ValueError, "V must be p x p");
	    goto fail;
	}
	nd = 1; dims[0] = n;
    } else if (op == 5) {
	dims[0] = n; dims[1] = p;
    } else {
	nd = 1; dims[0] = n; type = NPY_INT32;
    }
    out = PyArray_EMPTY(nd, dims, type, 1);
    if (!out) goto fail;
    {
	rows_op_job job = {&X, op, K, G, threads_of(nthreads),
			   A ? (const double *) PyArray_DATA(A) : NULL,
			   grp ? (const int *) PyArray_DATA(grp) : NULL,
			   PyArray_DATA((PyArrayObject *) out)};
	if (run_core(do_rows_op, &job) < 0) goto fail;
    }
    Py_XDECREF(A);
    Py_XDECREF(grp);
    jspec_free(&X);
    return out;
fail:
    Py_XDECREF(A);
    Py_XDECREF(grp);
    jspec_free(&X);
    Py_XDECREF(out);
    return NULL;
}

static PyObject *py_gram_select_plan(PyObject *self, PyObject *args)
{
    double pp;
    int na, nb;
    if (!PyArg_ParseTuple(args, "dii", &pp, &na, &nb)) return NULL;
    return PyBool_FromLong(xtx_gram_select(pp, na, nb));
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

/* gram_sel(a, b, w, grp, G, nthreads): A[, ca]' diag(w) B[, cb] by the
   row-entry kernels (xtx_rows_gram_sel()), per group with grp.  a, b: joint
   rows and the selected columns (jspec); b
   None: B = A, symmetric when a's cols are also b's (cols_b None with b
   None).  w, grp: None or one value per row (grp int32, 1 .. G; another
   value leaves the row out).  Returns na x nb, or G x na x nb with grp
   (C order, each group's block an F-ordered na x nb matrix). */
typedef struct {
    jspec *A, *B;
    int na, nb, G, T;
    Py_ssize_t n;
    const double *w;
    const int *grp, *cb;  /* cb: other columns of A (B NULL), or NULL */
    double *out;
} gram_sel_job;

/* needed_terms(spec, times): for each term of a joint design, does a product
   list it (xtx_rows_needed())? The kernels ask this themselves; the tests read it. */
typedef struct { jspec *J; double times; char *need; } needed_job;

static void do_needed(void *v)
{
    needed_job *a = v;
    xtx_jrows J;
    jspec_rows(a->J, &J);
    xtx_rows_needed(&J, a->times, a->need);
}

static PyObject *py_needed_terms(PyObject *self, PyObject *args)
{
    double times;
    PyObject *spec, *out = NULL;
    jspec J = {0};
    if (!PyArg_ParseTuple(args, "Od", &spec, &times)) return NULL;
    if (jspec_build(&J, spec) == 0) {
	npy_intp nterm = J.D->S.nt;
	out = PyArray_SimpleNew(1, &nterm, NPY_BOOL);
	if (out) {
	    needed_job job = {&J, times, PyArray_DATA((PyArrayObject *) out)};
	    if (run_core(do_needed, &job) < 0) Py_CLEAR(out);
	}
    }
    jspec_free(&J);
    return out;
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
        jspec_rows(a->design, &J);
        xtx_rows_predict_sel(&J, a->cols, a->k, a->b, a->outer, a->threads, a->out, NULL, NULL);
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
        if (!PyArg_ParseTuple(args, "OOOi", &spec, &b, &o, &job.threads)) return NULL;
        if (jspec_build(&J, spec) < 0) goto done;
        job.n = J.n;
        if (o != Py_None) {
            outer = as_array(o, NPY_FLOAT64, 0, 1);
            if (!outer) goto done;
            if (PyArray_SIZE(outer) != job.n) {
                PyErr_SetString(PyExc_ValueError, "one outer scale per row");
                goto done;
            }
            job.outer = PyArray_DATA(outer);
        }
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

/* Gram entries at aligned index pairs. Validate a private snapshot before
   releasing the GIL so a change to either selector cannot invalidate it. */
typedef struct {
    const sctx *S;
    const double *X;
    xtx_len n, rs, cs;
    int *pairs;
    int count, threads, p, moments;
    double *out, *diagonal;
} gram_pairs_job;

static void do_gram_pairs(void *v)
{
    gram_pairs_job *a = v;
    int *left = a->pairs, *right = left + a->count;
    int *gather = xtx_alloc(a->count, sizeof(int));
    int k = xtx_gram_coordinates(left, right, a->count, gather);
    double *values = xtx_alloc(k, sizeof(double));
    if (a->X) {
        xtx_dense_gram_pairs(a->X, a->n, a->p, a->rs, a->cs, left, right, k, a->threads, values);
    } else if (!a->moments ||
               !xtx_core_struct_projection(a->S, left, right, k, a->threads, values, a->diagonal)) {
        /* Numeric dots and sparse rows only populate the selected pairs. */
        a->diagonal = NULL;
        xtx_rows *rows = xtx_rows_new(a->S, XTX_ROWS_FORMULAIC, NAN);
        xtx_jrows J;
        xtx_jrows_init(&J, rows, NULL, a->S->n, NULL, NULL, a->S->n);
        xtx_rows_gram_pairs(&J, left, right, k, a->threads, values);
    }
    for (int i = 0; i < a->count; i++) a->out[i] = values[gather[i]];
}

static PyObject *py_gram_pairs(PyObject *self, PyObject *args)
{
    gram_pairs_job job = {0};
    int diagonal = 0;
    PyObject *x, *indices, *out = NULL, *diag = NULL;
    if (!PyArg_ParseTuple(args, "OOi|pp", &x, &indices, &job.threads, &job.moments, &diagonal)) return NULL;
    if (PyArray_Check(x)) {
        PyArrayObject *X = (PyArrayObject *)x;
        if (PyArray_NDIM(X) != 2 || PyArray_DIM(X, 1) > INT_MAX || PyArray_TYPE(X) != NPY_DOUBLE ||
            !PyArray_ISALIGNED(X) || !PyArray_ISNOTSWAPPED(X)) {
            PyErr_SetString(PyExc_ValueError, "expected an aligned native double matrix");
            return NULL;
        }
        job.X = PyArray_DATA(X);
        job.n = PyArray_DIM(X, 0);
        job.p = (int)PyArray_DIM(X, 1);
        job.rs = PyArray_STRIDE(X, 0)/(npy_intp)sizeof(double);
        job.cs = PyArray_STRIDE(X, 1)/(npy_intp)sizeof(double);
    } else {
        const design *D;
        if (!a_design(x, &D)) return NULL;
        job.S = &D->S;
        job.p = job.S->p;
    }
    PyArrayObject *pairs = (PyArrayObject *)PyArray_FromAny(indices, PyArray_DescrFromType(NPY_INT32),
        2, 2, NPY_ARRAY_CARRAY | NPY_ARRAY_ENSURECOPY, NULL);
    if (!pairs) return NULL;
    npy_intp count = PyArray_DIM(pairs, 1);
    if (PyArray_DIM(pairs, 0) != 2 || count > INT_MAX) {
        PyErr_SetString(PyExc_ValueError, "expected two rows of paired Gram indices");
        goto done;
    }
    job.pairs = PyArray_DATA(pairs);
    for (npy_intp i = 0; i < PyArray_SIZE(pairs); i++) {
        if (job.pairs[i] < 0 || job.pairs[i] >= job.p) {
            PyErr_SetString(PyExc_IndexError, "Gram index out of range");
            goto done;
        }
    }
    out = PyArray_EMPTY(1, &count, NPY_FLOAT64, 0);
    if (out && count) {
        if (diagonal && job.S && job.moments) {
            npy_intp p = job.p;
            diag = PyArray_EMPTY(1, &p, NPY_FLOAT64, 0);
            if (!diag) { Py_CLEAR(out); goto done; }
            job.diagonal = PyArray_DATA((PyArrayObject *)diag);
        }
        job.count = (int)count;
        job.threads = threads_of(job.threads);
        job.out = PyArray_DATA((PyArrayObject *)out);
        if (run_core(do_gram_pairs, &job) < 0) Py_CLEAR(out);
    }
done:
    Py_DECREF(pairs);
    if (!job.diagonal || !out) Py_CLEAR(diag);
    if (out && diagonal) return Py_BuildValue("NN", out, diag ? diag : Py_NewRef(Py_None));
    return out;
}

static void do_gram_sel(void *v)
{
    gram_sel_job *a = v;
    jspec *A = a->A, *B = a->B;
    xtx_jrows JA, JB;
    jspec_rows(A, &JA);
    if (B) jspec_rows(B, &JB);
    const int *cb = B ? (B->cols ? (const int *) PyArray_DATA(B->cols) : NULL) : a->cb;
    xtx_rows_gram_sel(&JA, A->cols ? (const int *) PyArray_DATA(A->cols) : NULL, a->na,
		      B ? &JB : NULL, cb, a->nb,
		      NULL, a->n, a->w, a->grp, a->G, a->T, a->out);
}

static PyObject *py_gram_sel(PyObject *self, PyObject *args)
{
    int G, nthreads;
    PyObject *a_o, *b_o, *w_o, *grp_o, *cb_o = Py_None, *out = NULL;
    jspec A, B;
    int hasB = 0;
    PyArrayObject *w = NULL, *grp = NULL, *cb = NULL;
    if (!PyArg_ParseTuple(args, "OOOOii|O", &a_o, &b_o, &w_o, &grp_o, &G, &nthreads, &cb_o)) return NULL;
    memset(&B, 0, sizeof(B));
    if (jspec_build(&A, a_o) < 0) { jspec_free(&A); return NULL; }
    Py_ssize_t n = A.n;
    if (b_o != Py_None) {
	hasB = 1;
	if (jspec_build(&B, b_o) < 0) goto fail;
	if (B.n != n) { PyErr_SetString(PyExc_ValueError, "designs of different sizes"); goto fail; }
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

/* threads(n, most): the threads to use of the `most` available, n as in
   xtx_threads() of the core (NaN: by default). */
static PyObject *py_threads(PyObject *self, PyObject *args)
{
    double n;
    int most;
    if (!PyArg_ParseTuple(args, "di", &n, &most)) return NULL;
    return PyLong_FromLong(xtx_threads(n, most));
}

/* cpu_quota(groups, root): the CPUs that the control groups allow. */
static PyObject *py_cpu_quota(PyObject *self, PyObject *args)
{
    const char *groups = "/proc/self/cgroup", *root = "/sys/fs/cgroup";
    if (!PyArg_ParseTuple(args, "|ss", &groups, &root)) return NULL;
    return PyFloat_FromDouble(xtx_cpu_quota(groups, root));
}

/* Every kernel's number of threads is at most this (_options.py). */
static PyObject *py_max_threads(PyObject *self, PyObject *args)
{
#ifdef _OPENMP
    if (current_pid() != load_pid) {
	/* also for a BLAS with OpenMP threads, which the kernels call */
	omp_set_num_threads(1);
	return PyLong_FromLong(1);
    }
    return PyLong_FromLong(xtx_max_threads());
#else
    return PyLong_FromLong(1);
#endif
}

/* min_chunk_rows([rows]): the core's scheduling scale in rows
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
typedef struct { const sctx *S; const double *B; int K, T; double *o; int ok; } cmult_job;
static void do_cmult(void *v) { cmult_job *a = v; xtx_core_mult(a->S, a->B, a->K, a->T, a->o); }
static void do_stream(void *v)
{
    cmult_job *a = v;
    /* As for do_cmult, the caller has checked structured eligibility. */
    a->ok = xtx_core_stream(a->S, a->B, XTX_ROWS_FORMULAIC, a->T, a->o);
}
typedef struct { const sctx *S; const double *M; int ldm, G; double *o; } cgsum_job;
static void do_cgsum(void *v) { cgsum_job *a = v; xtx_core_gsum_contract(a->S, a->M, a->ldm, a->G, a->o); }

/* contract_xty(design, Y, threads): X'Y (p x K); Y None: the column sums. */
static PyObject *py_contract_xty(PyObject *self, PyObject *args)
{
    int nthreads, K;
    PyObject *Y_o, *out = NULL;
    PyArrayObject *Y = NULL;
    const design *D;
    if (!PyArg_ParseTuple(args, "O&Oi", a_design, &D, &Y_o, &nthreads)) return NULL;
    Py_ssize_t n = D->S.n;
    int p = D->S.p;
    if (optional_matrix(Y_o, n, &Y, &K) < 0) goto fail;
    if (!Y) K = 1;
    npy_intp dims[2] = {p, K};
    out = PyArray_EMPTY(2, dims, NPY_FLOAT64, 1);
    if (!out) goto fail;
    {
	cxty_job job = {&D->S, Y ? (const double *) PyArray_DATA(Y) : NULL, K, threads_of(nthreads),
			(double *) PyArray_DATA((PyArrayObject *) out)};
	if (run_core(do_cxty, &job) < 0) goto fail;
    }
    Py_XDECREF(Y);
    return out;
fail:
    Py_XDECREF(Y);
    Py_XDECREF(out);
    return NULL;
}

/* X B (n x K), or its matching row dots with X for a private product. */
static PyObject *py_contract_mult(PyObject *self, PyObject *args)
{
    int nthreads, stream = 0;
    PyObject *B_o, *out = NULL;
    PyArrayObject *B = NULL;
    const design *D;
    if (!PyArg_ParseTuple(args, "O&Oi|p", a_design, &D, &B_o, &nthreads, &stream)) return NULL;
    Py_ssize_t n = D->S.n;
    int p = D->S.p;
    B = as_array(B_o, NPY_FLOAT64, 1, 2);
    if (!B) goto fail;
    if (PyArray_DIM(B, 0) != p) { PyErr_SetString(PyExc_ValueError, "one row of B per column of the design"); goto fail; }
    int K = PyArray_NDIM(B) == 2 ? (int) PyArray_DIM(B, 1) : 1;
    if (stream && (PyArray_NDIM(B) != 2 || PyArray_DIM(B, 1) != p)) {
        PyErr_SetString(PyExc_ValueError, "streaming requires a square coefficient matrix");
        goto fail;
    }
    npy_intp dims[2] = {n, K};
    out = PyArray_EMPTY(stream ? 1 : 2, dims, NPY_FLOAT64, 1);
    if (!out) goto fail;
    {
	cmult_job job = {&D->S, (const double *) PyArray_DATA(B), K, threads_of(nthreads),
			 (double *) PyArray_DATA((PyArrayObject *) out), 0};
	if (run_core(stream ? do_stream : do_cmult, &job) < 0) goto fail;
        if (stream && !job.ok) Py_SETREF(out, Py_NewRef(Py_None));
    }
    Py_XDECREF(B);
    return out;
fail:
    Py_XDECREF(B);
    Py_XDECREF(out);
    return NULL;
}

/* contract_quad_sparse(design): is the row kernel better than the
   tables for diag(X V X')? The same predicate as R's xtx_quad_sparse_rows(). */
static PyObject *py_contract_quad_sparse(PyObject *self, PyObject *args)
{
    const design *D;
    if (!PyArg_ParseTuple(args, "O&", a_design, &D)) return NULL;
    return PyBool_FromLong(xtx_core_quad_sparse_rows(&D->S));
}

/* contract_gsum(design, M): the G x p sums of the design's columns
   within groups from the Q x G matrix M of gsum(). */
static PyObject *py_contract_gsum(PyObject *self, PyObject *args)
{
    PyObject *M_o, *out = NULL;
    PyArrayObject *M = NULL;
    const design *D;
    if (!PyArg_ParseTuple(args, "O&O", a_design, &D, &M_o)) return NULL;
    int p = D->S.p;
    M = (PyArrayObject *) PyArray_FromAny(M_o, PyArray_DescrFromType(NPY_FLOAT64), 2, 2,
					  NPY_ARRAY_ALIGNED | NPY_ARRAY_F_CONTIGUOUS, NULL);
    if (!M) goto fail;
    if (PyArray_DIM(M, 0) != xtx_core_gsum_rows(&D->S) || PyArray_DIM(M, 1) > INT_MAX) {
	PyErr_SetString(PyExc_ValueError, "the sums by cell of another design");
	goto fail;
    }
    npy_intp dims[2] = {PyArray_DIM(M, 1), p};
    out = PyArray_EMPTY(2, dims, NPY_FLOAT64, 1);
    if (!out) goto fail;
    {
	cgsum_job job = {&D->S, (const double *) PyArray_DATA(M), (int) PyArray_DIM(M, 0), (int) PyArray_DIM(M, 1),
			 (double *) PyArray_DATA((PyArrayObject *) out)};
	if (run_core(do_cgsum, &job) < 0) goto fail;
    }
    Py_XDECREF(M);
    return out;
fail:
    Py_XDECREF(M);
    Py_XDECREF(out);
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
    const int *a, *b; npy_intp n; int Ga, Gb, nt; const double *w;
    int *p, *j; double *x;   /* malloc'd, freed by the caller */
    xtx_len nnz;
} grp_ct_job;
static void grp_do_crosstab(void *v)
{
    grp_ct_job *s = v;
    xtx_crosstab *P = xtx_crosstab_begin(s->a, s->n, s->Ga, 1, &s->b, &s->Gb, s->nt);
    s->p = (int *) malloc(sizeof(int) * ((size_t) s->Ga + 1));
    if (!s->p) xtx_error("cannot allocate the crosstab");
    s->nnz = xtx_crosstab_count(P, 0, s->p);
    s->j = (int *) malloc(sizeof(int) * ((size_t) s->nnz + 1));
    s->x = (double *) malloc(sizeof(double) * ((size_t) s->nnz + 1));
    if (!s->j || !s->x) xtx_error("cannot allocate the crosstab");
    xtx_crosstab_fill(P, 0, s->w, s->p, s->j, s->x);
}

/* crosstab(a, Ga, b, Gb, w, nthreads): the compressed rows (p, j, x) of the
   Ga x Gb matrix of weighted counts of (a, b). */
static PyObject *py_crosstab(PyObject *self, PyObject *args)
{
    PyObject *a_o, *b_o, *w_o, *res = NULL;
    int Ga, Gb, nt;
    if (!PyArg_ParseTuple(args, "OiOiOi", &a_o, &Ga, &b_o, &Gb, &w_o, &nt)) return NULL;
    PyArrayObject *a = as_array(a_o, NPY_INT32, 0, 1), *b = a ? as_array(b_o, NPY_INT32, 0, 1) : NULL, *w = NULL;
    grp_ct_job job = {0};
    if (!b) goto done;
    job.n = PyArray_SIZE(a);
    if (PyArray_NDIM(a) != 1 || PyArray_NDIM(b) != 1 || PyArray_SIZE(b) != job.n) {
	PyErr_SetString(PyExc_ValueError, "one code per row");
	goto done;
    }
    if (w_o != Py_None) {
	w = as_array(w_o, NPY_FLOAT64, 0, 1);
	if (!w) goto done;
	if (PyArray_NDIM(w) != 1 || PyArray_SIZE(w) != job.n) {
	    PyErr_SetString(PyExc_ValueError, "one weight per row");
	    goto done;
	}
	job.w = (const double *) PyArray_DATA(w);
    }
    job.a = (const int *) PyArray_DATA(a);
    job.b = (const int *) PyArray_DATA(b);
    job.Ga = Ga; job.Gb = Gb; job.nt = nt;
    if (run_core(grp_do_crosstab, &job) < 0) goto done;
    /* each call takes its buffer, also on failure */
    PyObject *po = owned_array(job.p, (npy_intp) Ga + 1, NPY_INT32);
    PyObject *jo = owned_array(job.j, (npy_intp) job.nnz, NPY_INT32);
    PyObject *xo = owned_array(job.x, (npy_intp) job.nnz, NPY_FLOAT64);
    job.p = job.j = NULL; job.x = NULL;
    if (po && jo && xo) res = PyTuple_Pack(3, po, jo, xo);
    Py_XDECREF(po); Py_XDECREF(jo); Py_XDECREF(xo);
done:
    free(job.p); free(job.j); free(job.x);
    Py_XDECREF(a); Py_XDECREF(b); Py_XDECREF(w);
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

/* The variables of a key (a list of vectors, the kinds of xtx_key): integers, booleans, floats, dates and time
   differences, whose missing value is their least one, or a tuple (codes, G) of codes 1..G, int32. `keep` holds
   the arrays. */
static xtx_key *key_variables(PyObject *vars, PyObject *keep, npy_intp *n)
{
    Py_ssize_t K = PyList_Check(vars) ? PyList_GET_SIZE(vars) : 0;
    if (K < 1 || K > INT_MAX) {
	PyErr_SetString(PyExc_ValueError, "a key is a list of variables");
	return NULL;
    }
    xtx_key *k = (xtx_key *) PyMem_Calloc(K, sizeof(xtx_key));
    if (!k) { PyErr_NoMemory(); return NULL; }
    for (Py_ssize_t j = 0; j < K; j++) {
	PyObject *v = PyList_GET_ITEM(vars, j);
	int coded = PyTuple_Check(v), type = NPY_INT32;
	if (coded && !PyArg_ParseTuple(v, "Oi", &v, &k[j].G)) goto fail;
	PyArrayObject *x = (PyArrayObject *) PyArray_FromAny(v, NULL, 1, 1, 0, NULL);
	if (!x) goto fail;
	char kind = PyArray_DESCR(x)->kind;
	npy_intp size = PyArray_ITEMSIZE(x);
	PyArray_Descr *descr;
	if (coded) {
	    k[j].kind = XTX_KEY_CODES;
	} else if (kind == 'm' || kind == 'M') {
	    k[j].kind = XTX_KEY_INT64;
	    k[j].na = 1;
	} else if (kind == 'f' && size > 8) {
	    PyErr_Format(PyExc_TypeError, "a key variable of type %S has more digits than float64, which would make one group "
			 "of distinct values: convert it first", (PyObject *) PyArray_DESCR(x));
	    Py_DECREF(x);
	    goto fail;
	} else if (kind == 'f') {
	    k[j].kind = XTX_KEY_DOUBLE;
	    type = NPY_FLOAT64;
	} else if (kind == 'b' || (kind == 'i' && size <= 4) || (kind == 'u' && size < 4)) {
	    k[j].kind = XTX_KEY_INT;
	} else if (kind == 'i' || (kind == 'u' && size == 4)) {
	    k[j].kind = XTX_KEY_INT64;
	    type = NPY_INT64;
	} else if (kind == 'u') {
	    k[j].kind = XTX_KEY_UINT64;
	    type = NPY_UINT64;
	} else {
	    Py_DECREF(x);
	    PyErr_SetString(PyExc_TypeError, "a key variable holds numbers, times or codes");
	    goto fail;
	}
	if (kind == 'm' || kind == 'M') {
	    descr = PyArray_DescrNewByteorder(PyArray_DESCR(x), NPY_NATIVE);   /* (with its unit) */
	    if (!descr) { Py_DECREF(x); goto fail; }
	} else {
	    descr = PyArray_DescrFromType(type);
	}
	PyArrayObject *y = (PyArrayObject *) PyArray_FromAny((PyObject *) x, descr, 1, 1,
	    NPY_ARRAY_ALIGNED | NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_NOTSWAPPED, NULL);
	Py_DECREF(x);
	if (!y) goto fail;
	int kept = PyList_Append(keep, (PyObject *) y);
	Py_DECREF(y);
	if (kept < 0) goto fail;
	if (j == 0) *n = PyArray_DIM(y, 0);
	if (PyArray_DIM(y, 0) != *n) {
	    PyErr_SetString(PyExc_ValueError, "key variables of different lengths");
	    goto fail;
	}
	k[j].x = PyArray_DATA(y);
    }
    return k;
fail:
    PyMem_Free(k);
    return NULL;
}

/* The results leave the scratch memory of the core in `copy`: the levels of each variable, then the counts. */
typedef struct { int K; const xtx_key *key; npy_intp n; int *codes; int missing, G; void **copy; } grp_key_job;
static size_t key_level_size(const xtx_key *k) { return k->kind == XTX_KEY_INT || k->kind == XTX_KEY_CODES ? sizeof(int) : 8; }
static void grp_do_key_groups(void *v)
{
    grp_key_job *s = v;
    xtx_groups g;
    s->missing = xtx_key_groups(s->K, s->key, s->n, s->codes, &g);
    if (s->missing) return;
    s->G = g.G;
    if (g.same) memcpy(s->codes, s->key[0].x, sizeof(int) * (size_t) s->n);
    for (int j = 0; j <= s->K; j++) {
	size_t bytes = (j < s->K ? key_level_size(s->key + j) : sizeof(int)) * (size_t) g.G;
	s->copy[j] = malloc(bytes ? bytes : 1);
	if (!s->copy[j]) xtx_error("cannot allocate the levels");
	memcpy(s->copy[j], j < s->K ? g.levels[j] : (const void *) g.counts, bytes);
    }
}

/* key_groups(key): the groups of the rows from the variables of a key, (codes, G, levels, counts), with the values
   of each variable in each group (their positions 1..G for codes, integers for times); or the number, from 1, of the
   first variable with a missing value. */
static PyObject *py_key_groups(PyObject *self, PyObject *vars)
{
    npy_intp n = 0;
    PyObject *keep = PyList_New(0), *codes = NULL, *levels = NULL, *counts = NULL, *res = NULL;
    if (!keep) return NULL;
    grp_key_job job = {0};
    xtx_key *k = key_variables(vars, keep, &n);
    if (!k) goto done;
    job.K = (int) PyList_GET_SIZE(keep);
    job.key = k;
    job.n = n;
    job.copy = (void **) PyMem_Calloc((size_t) job.K + 1, sizeof(void *));
    codes = grp_new_array(1, &n, NPY_INT32, 0);
    levels = PyList_New(job.K);
    if (!job.copy || !codes || !levels) { if (!PyErr_Occurred()) PyErr_NoMemory(); goto done; }
    job.codes = (int *) grp_ARR_DATA(codes);
    if (run_core(grp_do_key_groups, &job) < 0) goto done;
    if (job.missing) { res = PyLong_FromLong(job.missing); goto done; }
    npy_intp G = job.G;
    for (int j = 0; j <= job.K; j++) {
	int kind = j < job.K ? k[j].kind : XTX_KEY_INT;
	PyObject *a = grp_new_array(1, &G, kind == XTX_KEY_DOUBLE ? NPY_FLOAT64 : kind == XTX_KEY_INT64 ? NPY_INT64 :
				    kind == XTX_KEY_UINT64 ? NPY_UINT64 : NPY_INT32, 0);
	if (!a) goto done;
	memcpy(grp_ARR_DATA(a), job.copy[j], (size_t) PyArray_NBYTES((PyArrayObject *) a));
	if (j < job.K) PyList_SET_ITEM(levels, j, a);
	else counts = a;
    }
    res = Py_BuildValue("(OiOO)", codes, job.G, levels, counts);
done:
    if (job.copy) for (int j = 0; j <= job.K; j++) free(job.copy[j]);
    PyMem_Free(job.copy);
    PyMem_Free(k);
    Py_XDECREF(codes); Py_XDECREF(levels); Py_XDECREF(counts); Py_DECREF(keep);
    return res;
}

typedef struct { int K; const xtx_key *key, *level; npy_intp n; int G, problem; int *codes; } grp_match_job;
static void grp_do_match(void *v)
{
    grp_match_job *s = v;
    s->problem = xtx_key_match(s->K, s->key, s->n, s->level, s->G, 0, s->codes);
}

/* key_match(key, levels): the group (1..G, 0 for none) of each row among those with the values `levels`, a vector
   per variable, and whether a level is missing (1) or repeated (2). */
static PyObject *py_key_match(PyObject *self, PyObject *args)
{
    PyObject *key_o, *levels_o;
    if (!PyArg_ParseTuple(args, "OO", &key_o, &levels_o)) return NULL;
    PyObject *keep = PyList_New(0), *codes = NULL, *res = NULL;
    if (!keep) return NULL;
    npy_intp n = 0, G = 0;
    xtx_key *l = NULL, *k = key_variables(key_o, keep, &n);
    if (!k) goto done;
    l = key_variables(levels_o, keep, &G);
    if (!l) goto done;
    if (PyList_GET_SIZE(key_o) != PyList_GET_SIZE(levels_o) || G >= INT_MAX) {
	PyErr_SetString(PyExc_ValueError, "a key and its levels have the same variables");
	goto done;
    }
    codes = grp_new_array(1, &n, NPY_INT32, 0);
    if (!codes) goto done;
    grp_match_job job = {(int) PyList_GET_SIZE(key_o), k, l, n, (int) G, 0, (int *) grp_ARR_DATA(codes)};
    if (run_core(grp_do_match, &job) == 0) res = Py_BuildValue("(Oi)", codes, job.problem);
done:
    PyMem_Free(k);
    PyMem_Free(l);
    Py_XDECREF(codes); Py_DECREF(keep);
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

/* center_shift(x): the constant to subtract from a variable, given its values or a sample of them. */
static PyObject *py_center_shift(PyObject *self, PyObject *arg)
{
    PyArrayObject *x = as_array(arg, NPY_FLOAT64, 0, 1);
    if (!x) return NULL;
    double a = xtx_center_shift(PyArray_SIZE(x), PyArray_DATA(x));
    Py_DECREF(x);
    return PyFloat_FromDouble(a);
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

static PyObject *py_center_terms(PyObject *self, PyObject *args)
{
    const design *D;
    PyObject *a, *b, *out = NULL, *member = NULL;
    if (!PyArg_ParseTuple(args, "O&OO", a_design, &D, &a, &b)) return NULL;
    PyArrayObject *vars = as_array(a, NPY_INT, 0, 2);
    PyArrayObject *shift = as_array(b, NPY_DOUBLE, 0, 2);
    if (!vars || !shift) goto done;
    npy_intp p = D->S.p, nv = PyArray_SIZE(shift);
    if (nv != PyArray_SIZE(vars) || nv > INT_MAX) {
        PyErr_SetString(PyExc_ValueError, "inconsistent QR shift dimensions");
        goto done;
    }
    member = grp_new_array(2, (npy_intp[]){nv, p}, NPY_INT, 1);
    if (!member) goto done;
    out = grp_new_array(2, (npy_intp[]){p, p}, NPY_DOUBLE, 1);
    if (out) {
        int ok;
        Py_BEGIN_ALLOW_THREADS
        ok = xtx_center_terms(&D->S, (int) nv, PyArray_DATA(vars), grp_ARR_DATA(out), grp_ARR_DATA(member)) &&
             xtx_center_closed(p, nv, grp_ARR_DATA(out), grp_ARR_DATA(member), PyArray_DATA(shift), NULL, grp_ARR_DATA(out));
        Py_END_ALLOW_THREADS
        if (!ok) Py_SETREF(out, Py_NewRef(Py_None));
    }
done:
    Py_XDECREF(vars); Py_XDECREF(shift); Py_XDECREF(member);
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

/* The factorization of a design (core/chol.c), whose products `ask(what, W)`
   gives: an array of the size expected, a number, or None for no answer. */
typedef struct {
    PyObject *ask;
    int k, m, flag, rank, centered;  /* k rows of W; flag: remote or shifted */
    double tol;
    const double *R, *G, *h;
    double *out[3], *b;
    int *pivot;
} qr_job;

static int qr_ask(void *host, const char *what, int m, const double *W, double *out, xtx_len size)
{
    qr_job *a = host;
    PyArrayObject *x = NULL;
    npy_intp d[2] = {a->k, m};
    PyGILState_STATE gil = PyGILState_Ensure();
    PyObject *w = W ? grp_new_array(2, d, NPY_FLOAT64, 1) : Py_NewRef(Py_None);
    if (w && W) memcpy(grp_ARR_DATA(w), W, sizeof(double) * (size_t) (d[0] * d[1]));
    PyObject *v = w ? PyObject_CallFunction(a->ask, "sO", what, w) : NULL;
    if (v && v != Py_None && (x = as_array(v, NPY_FLOAT64, 1, 1))) {
	if (PyArray_SIZE(x) == size) memcpy(out, PyArray_DATA(x), sizeof(double) * (size_t) size);
	else PyErr_Format(PyExc_ValueError, "qr() expected %zd values for \"%s\"", (Py_ssize_t) size, what);
    }
    int failed = PyErr_Occurred() != NULL, found = x != NULL;
    Py_XDECREF(w); Py_XDECREF(v); Py_XDECREF(x);
    PyGILState_Release(gil);
    if (failed) {
	error_msg[0] = '\0'; /* (the exception is set) */
	longjmp(*error_env, 1);
    }
    return found;
}

static void do_qr_factor(void *v)
{
    qr_job *a = v;
    a->rank = xtx_qr_factor(qr_ask, a, a->k, a->tol, a->flag, a->out[0], a->pivot, a->out[1], a->out[2], &a->centered);
}

/* qr_factor(ask, p, tol, remote): (rank, pivot, R, G, Rt), the pivot 1-based
   and Rt None but for a centered design. The rank is -1 when X'X is not
   finite, -2 when it gives no factor. */
static PyObject *py_qr_factor(PyObject *self, PyObject *args)
{
    PyObject *o[3] = {NULL, NULL, NULL}, *pivot = NULL, *res = NULL;
    qr_job job = {0};
    if (!PyArg_ParseTuple(args, "Oidp", &job.ask, &job.k, &job.tol, &job.flag)) return NULL;
    npy_intp d[2] = {job.k, job.k};
    pivot = grp_new_array(1, d, NPY_INT32, 0);
    for (int i = 0; i < 3; i++) {
	if (!pivot || !(o[i] = grp_new_array(2, d, NPY_FLOAT64, 1))) goto done;
	job.out[i] = grp_ARR_DATA(o[i]);
    }
    job.pivot = grp_ARR_DATA(pivot);
    if (run_core(do_qr_factor, &job) < 0) goto done;
    res = Py_BuildValue("(iOOOO)", job.rank, pivot, o[0], o[1], job.centered ? o[2] : Py_None);
done:
    Py_XDECREF(pivot);
    for (int i = 0; i < 3; i++) Py_XDECREF(o[i]);
    return res;
}

static void do_qr_solve(void *v)
{
    qr_job *a = v;
    xtx_qr_solve(qr_ask, a, a->k, a->m, a->R, a->G, a->flag, a->h, a->b);
}

/* qr_solve(ask, R, h, G, shifted): the coefficients. */
static PyObject *py_qr_solve(PyObject *self, PyObject *args)
{
    PyObject *R_o, *h_o, *G_o, *b = NULL;
    qr_job job = {0};
    if (!PyArg_ParseTuple(args, "OOOOp", &job.ask, &R_o, &h_o, &G_o, &job.flag)) return NULL;
    PyArrayObject *R = as_array(R_o, NPY_FLOAT64, 1, 2), *h = as_array(h_o, NPY_FLOAT64, 1, 2), *G = NULL;
    if (!R || !h || (G_o != Py_None && !(G = as_array(G_o, NPY_FLOAT64, 1, 2)))) goto done;
    if (PyArray_NDIM(R) != 2 || PyArray_NDIM(h) != 2 || PyArray_DIM(R, 0) != PyArray_DIM(R, 1) ||
	PyArray_DIM(R, 0) != PyArray_DIM(h, 0) || PyArray_DIM(R, 0) > INT_MAX || PyArray_DIM(h, 1) > INT_MAX ||
	(G && PyArray_SIZE(G) != PyArray_SIZE(R))) {
	PyErr_SetString(PyExc_ValueError, "inconsistent dimensions of a factor and of its right-hand side");
	goto done;
    }
    b = grp_new_array(2, PyArray_DIMS(h), NPY_FLOAT64, 1);
    if (!b) goto done;
    job.k = (int) PyArray_DIM(h, 0);
    job.m = (int) PyArray_DIM(h, 1);
    job.R = PyArray_DATA(R);
    job.G = G ? PyArray_DATA(G) : NULL;
    job.h = PyArray_DATA(h);
    job.b = grp_ARR_DATA(b);
    if (run_core(do_qr_solve, &job) < 0) Py_CLEAR(b);
done:
    Py_XDECREF(R); Py_XDECREF(h); Py_XDECREF(G);
    return b;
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

typedef struct { int n; const char *const *x; char **out; int ok; } quote_job;
static void do_quote(void *v)
{
    quote_job *a = v;
    for (int i = 0; i < a->n; i++) {
	char *q = xtx_sql_quote(a->x[i]);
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

typedef struct { const char *op; int n, rc; const xtx_sql_arg *a; char *out; } text_job;
static void do_text(void *v)
{
    text_job *j = v;
    char *s;
    j->rc = xtx_sql_text(j->op, j->n, j->a, &s);
    if (j->rc == 0 && !(j->out = strdup(s))) j->rc = -1;
}

/* sql_text(op, *args): a text of the core by name (xtx_sql_text() in core/sqltext.c); each argument a string, a number, a
   sequence of either, or None. */
static PyObject *py_sql_text(PyObject *self, PyObject *args)
{
    PyObject *keepl = PyList_New(0), *out = NULL;
    Py_ssize_t n = PyTuple_GET_SIZE(args) - 1, m;
    pool P = {0};
    text_job job = {0};
    if (!keepl) return NULL;
    if (n < 0) { PyErr_SetString(PyExc_TypeError, "sql_text(op, ...)"); goto done; }
    if (!(job.op = str_of(PyTuple_GET_ITEM(args, 0)))) goto done;
    xtx_sql_arg *a = pool_alloc(&P, (size_t) (n + 1) * sizeof *a);
    if (!a) goto done;
    memset(a, 0, (size_t) (n + 1) * sizeof *a);
    for (Py_ssize_t i = 0; i < n; i++) {
	PyObject *o = PyTuple_GET_ITEM(args, i + 1);
	if (o == Py_None) continue;
	if (PyUnicode_Check(o) || !PySequence_Check(o)) {      /* a scalar as a sequence of one */
	    PyObject *t = PyTuple_Pack(1, o);
	    if (!t || PyList_Append(keepl, t) < 0) { Py_XDECREF(t); goto done; }
	    Py_DECREF(t);
	    o = t;
	}
	if (!(o = seq_of(o, keepl, "expected strings or numbers"))) goto done;
	m = PySequence_Fast_GET_SIZE(o);
	if (!m) continue;
	if (PyUnicode_Check(PySequence_Fast_GET_ITEM(o, 0))) a[i].s = strings_of(&P, keepl, o, &m);
	else a[i].x = doubles_of(&P, keepl, o, &m);
	if (!a[i].s && !a[i].x) goto done;
	a[i].n = (int) m;
    }
    job.n = (int) n; job.a = a;
    if (run_core(do_text, &job) < 0) goto done;
    if (job.rc == -2) PyErr_Format(PyExc_ValueError, "unknown statement '%s', or arguments that do not fit it", job.op);
    else if (job.rc) PyErr_NoMemory();
    else out = PyUnicode_FromString(job.out);
done:
    free(job.out);
    pool_free(&P);
    Py_DECREF(keepl);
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

/* sql_volatile(sql, definitions): does the source give other rows each time?  definitions: the rows of the query
   sql_text("definitions", sql), (name, text). */
static PyObject *py_sql_volatile(PyObject *self, PyObject *args)
{
    const char *sql, **text = NULL;
    PyObject *defs, *keep = NULL, *out = NULL;
    Py_ssize_t i, n;
    int ok;
    if (!PyArg_ParseTuple(args, "sO", &sql, &defs)) return NULL;
    keep = PySequence_Fast(defs, "definitions must be a sequence");
    if (!keep) return NULL;
    n = PySequence_Fast_GET_SIZE(keep);
    text = (const char **) malloc((size_t) (2 * n + 1) * sizeof(char *));
    if (!text) { PyErr_NoMemory(); goto done; }
    for (i = 0; i < n; i++)
	if (!PyArg_ParseTuple(PySequence_Fast_GET_ITEM(keep, i), "ss", &text[i], &text[n + i])) goto done;
    ok = xtx_sql_volatile(sql, (int) n, text, text + n);
    out = ok < 0 ? PyErr_NoMemory() : PyBool_FromLong(ok);
done:
    free((void *) text);
    Py_DECREF(keep);
    return out;
}

/* sql_fusible(sql, base_only=False): can we schedule this with other scans? */
static PyObject *py_sql_fusible(PyObject *self, PyObject *args)
{
    const char *sql;
    int ok, base_only = 0;
    if (!PyArg_ParseTuple(args, "s|p", &sql, &base_only)) return NULL;
    ok = xtx_sql_fusible(sql, base_only);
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
    const char *dialect = NULL;
    xtx_sql_fusion *f = NULL;
    if (!keepl) return NULL;
    if (!PyArg_ParseTuple(args, "OO!|z", &sql_o, &PyList_Type, &lev_o, &dialect)) goto done;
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
    f = xtx_sql_fuse((int) n, sql, nlev, (const int *const *) lev, dialect);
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

/* sql_is_column(e): whether the expression is a column read as a DOUBLE. */
static PyObject *py_sql_is_column(PyObject *self, PyObject *args)
{
    const char *e;
    return PyArg_ParseTuple(args, "s", &e) ? PyBool_FromLong(xtx_sql_is_column(e)) : NULL;
}

/* sql_quote(names): the names as quoted identifiers. */
static PyObject *py_sql_quote(PyObject *self, PyObject *args)
{
    PyObject *names_o, *keepl = PyList_New(0), *out = NULL;
    pool P = {0};
    quote_job job = {0};
    Py_ssize_t n;
    char **res = NULL;
    if (!keepl) return NULL;
    if (!PyArg_ParseTuple(args, "O", &names_o)) goto done;
    job.x = strings_of(&P, keepl, names_o, &n);
    if (!job.x) goto done;
    res = (char **) calloc(n > 0 ? (size_t) n : 1, sizeof(char *));
    if (!res) { PyErr_NoMemory(); goto done; }
    job.n = (int) n;
    job.out = res;
    if (run_core(do_quote, &job) < 0) goto done;
    if (!job.ok) { PyErr_NoMemory(); goto done; }
    out = strings_to_list(res, (int) n);
done:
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
   (select, filter, kinds, cols, coltypes, nlevels, sql, S, M, strides,
   ncols): per variable its kind, source column (None for a numeric
   variable), type of the column, number of levels and SQL expressions;
   per part its factors S (variable ids), numeric columns M, strides and
   number of design columns. */
typedef struct {
    const char *select, *filter;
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
    if (PySequence_Fast_GET_SIZE(a) != 11) { PyErr_SetString(PyExc_ValueError, "invalid design description"); return -1; }
#define ITEM(i) PySequence_Fast_GET_ITEM(a, i)
    if (!(d->select = str_of(ITEM(0))) || !(d->filter = str_of(ITEM(1)))) return -1;
    Py_ssize_t nv, t;
    int *kind = ints_of(P, keepl, ITEM(2), &nv);
    if (!kind) return -1;
    PyObject *cols = seq_of(ITEM(3), keepl, "invalid columns");
    int *coltype = cols ? ints_of(P, keepl, ITEM(4), &t) : NULL;
    int *nlev = coltype ? ints_of(P, keepl, ITEM(5), &t) : NULL;
    PyObject *vsql = nlev ? seq_of(ITEM(6), keepl, "invalid expressions") : NULL;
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
    PyObject *pS = seq_of(ITEM(7), keepl, "invalid parts"), *pM = pS ? seq_of(ITEM(8), keepl, "invalid parts") : NULL,
	     *pst = pM ? seq_of(ITEM(9), keepl, "invalid parts") : NULL;
    if (!pst) return -1;
    int *pcols = ints_of(P, keepl, ITEM(10), &t);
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
static xtx_sql *sqldesc_make(const sqldesc *d)
{
    xtx_sql *g = xtx_sql_new(d->select, d->filter);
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
    int moments;
    const char *dialect;
    xtx_sql_moments_req q;
    xtx_sql_colsums_req cols;
    /* out: freed by the caller, whatever happened */
    xtx_sql *g;
    xtx_sqlscan *sc;
    int nst, ok;
} sql_job;

static void do_sql_request(void *v)
{
    sql_job *a = v;
    a->g = sqldesc_make(a->d);
    if (!a->g) return;
    a->sc = a->moments ? xtx_sql_moments_scan(a->g, &a->q) : xtx_sql_colsums_scan_ex(a->g, &a->cols);
    if (!a->sc) return;
    xtx_sqlscan_configure(a->sc, a->dialect);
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

/* sql_request(description, op, request[, dialect, guard]): the plan of the scan of
   a request of the generator.  op "moments": request (ys, w, wy, gram,
   sum_y[, response_gram, scale, diagonal]); "colsums": (group, w[, sumw, scale]).  w, wy, scale and group may be
   None.
   See scan_plan() for the result. */
static PyObject *py_sql_request(PyObject *self, PyObject *args)
{
    PyObject *desc_o, *req_o, *keepl = PyList_New(0), *out = NULL;
    const char *op;
    pool P = {0};
    sqldesc d = {0};
    sql_job job = {0};
    if (!keepl) return NULL;
    if (!PyArg_ParseTuple(args, "OsO|sp", &desc_o, &op, &req_o, &job.dialect, &job.q.guard)) goto done;
    if (sqldesc_parse(&d, &P, keepl, desc_o) < 0) goto done;
    job.d = &d;
    job.moments = strcmp(op, "moments") == 0;
    if (!job.moments && strcmp(op, "colsums") != 0) { PyErr_SetString(PyExc_ValueError, "unknown request"); goto done; }
    {
	PyObject *r = seq_of(req_o, keepl, "invalid request");
	if (!r) goto done;
	if (job.moments) {
	    Py_ssize_t K_;
	    PyObject *w = NULL, *wy = NULL;
	    int gram, sum_y;
	    PyObject *ys;
	    Py_ssize_t nr = PySequence_Fast_GET_SIZE(r);
	    if (nr < 5 || nr > 8) { PyErr_SetString(PyExc_ValueError, "invalid request"); goto done; }
	    ys = PySequence_Fast_GET_ITEM(r, 0);
	    w = PySequence_Fast_GET_ITEM(r, 1);
	    wy = PySequence_Fast_GET_ITEM(r, 2);
	    gram = PyObject_IsTrue(PySequence_Fast_GET_ITEM(r, 3));
	    sum_y = PyObject_IsTrue(PySequence_Fast_GET_ITEM(r, 4));
	    if (gram < 0 || sum_y < 0) goto done;
	    job.q.ys = strings_of(&P, keepl, ys, &K_);
	    if (!job.q.ys) goto done;
	    job.q.nys = (int) K_;
	    job.q.w = w == Py_None ? NULL : str_of(w);
	    job.q.wy = wy == Py_None ? NULL : str_of(wy);
	    if ((w != Py_None && !job.q.w) || (wy != Py_None && !job.q.wy)) goto done;
	    job.q.gram = gram;
	    job.q.sum_y = sum_y;
	    job.q.transpose = 1;
	    job.q.response_gram = nr >= 6 ? PyObject_IsTrue(PySequence_Fast_GET_ITEM(r, 5)) : wy == Py_None;
	    if (job.q.response_gram < 0) goto done;
            if (nr >= 7 && PySequence_Fast_GET_ITEM(r, 6) != Py_None) {
                job.q.left = job.q.right = str_of(PySequence_Fast_GET_ITEM(r, 6));
                if (!job.q.left) goto done;
            }
            job.q.diagonal = nr == 8 ? PyObject_IsTrue(PySequence_Fast_GET_ITEM(r, 7)) : 0;
            if (job.q.diagonal < 0) goto done;
	} else {
	    PyObject *g, *w, *s;
	    Py_ssize_t nr = PySequence_Fast_GET_SIZE(r);
	    if (nr < 2 || nr > 4) { PyErr_SetString(PyExc_ValueError, "invalid request"); goto done; }
	    g = PySequence_Fast_GET_ITEM(r, 0);
	    w = PySequence_Fast_GET_ITEM(r, 1);
	    s = nr == 4 ? PySequence_Fast_GET_ITEM(r, 3) : Py_None;
	    job.cols.group = g == Py_None ? NULL : str_of(g);
	    job.cols.w = w == Py_None ? NULL : str_of(w);
	    job.cols.scale = s == Py_None ? NULL : str_of(s);
	    job.cols.sumw = nr >= 3 ? PyObject_IsTrue(PySequence_Fast_GET_ITEM(r, 2)) : 0;
	    if ((g != Py_None && !job.cols.group) || (w != Py_None && !job.cols.w) || (s != Py_None && !job.cols.scale)
		|| job.cols.sumw < 0) goto done;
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

/* ---- 6099: predictions of a remote design (X B as SQL) ---- */

typedef struct {
    const sqldesc *d;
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
    /* (kept in the job: freed by the caller also when the core raised) */
    a->g = sqldesc_make(a->d);
    if (a->g) a->q = xtx_sqlpred_new(a->g, a->select);
    q = a->q;
    if (q) {
	int ok = 1;
	xtx_sqlpred_strict(q);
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

/* sql_predict(description, levels, is_enum, dict, L, C, cols, B, select) -> (expressions, joins):
   X B as SQL for the rows of the source (xtx_sqlpred_*()).  levels, is_enum and dict have one entry per variable
   (levels and dict: a list of strings or None); L, C and cols one per part (None for a part without columns): the
   levels of each factor, the contrasts (levels x columns) and the 1-based rows of B of the columns; B is p x K. */
static PyObject *py_sql_predict(PyObject *self, PyObject *args)
{
    PyObject *desc_o, *lev_o, *enum_o, *dict_o, *L_o, *C_o, *cols_o, *B_o, *sel_o, *keepl = PyList_New(0),
	     *out = NULL;
    pool P = {0};
    sqldesc d = {0};
    pred_job job = {0};
    PyArrayObject *B = NULL;
    if (!keepl) return NULL;
    if (!PyArg_ParseTuple(args, "OOOOOOOOO", &desc_o, &lev_o, &enum_o, &dict_o, &L_o, &C_o, &cols_o, &B_o,
			  &sel_o)) goto done;
    if (sqldesc_parse(&d, &P, keepl, desc_o) < 0) goto done;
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
    pool_free(&P);
    Py_DECREF(keepl);
    return out;
}

typedef struct { int G, p, np; const xtx_cellpart *part; double *X; } cdjob;
static void do_cell_design(void *v) { cdjob *a = v; xtx_core_cell_design(a->G, a->p, a->np, a->part, NAN, a->X); }

/* plan_names(): the numbers of the kinds of operations, of the types of values and of the steps, by name */
static PyObject *py_plan_names(PyObject *self, PyObject *args)
{
    PyObject *out = PyTuple_New(3);
    for (int t = 0; out && t < 3; t++) {
	PyObject *d = PyDict_New();
	if (!d) { Py_CLEAR(out); break; }
	PyTuple_SET_ITEM(out, t, d);
	for (int k = 0; k < 256; k++) {
	    const char *name = xtx_plan_name(t, k);
	    PyObject *v = name ? PyLong_FromLong(k) : NULL;
	    int bad = name && (!v || PyDict_SetItemString(d, name, v) < 0);
	    Py_XDECREF(v);
	    if (bad) { Py_CLEAR(out); break; }
	}
	if (!out) break;
    }
    return out;
}

/* Re-read array headers on each plan. Shape and dtype can change after
   recording, and no data scan or coercion is needed for scheduling. */
static int plan_values(PyObject *list, xtx_value *v)
{
    for (Py_ssize_t i = 0; i < PyList_GET_SIZE(list); i++) {
	PyObject *t = PyList_GET_ITEM(list, i);
	v[i] = (xtx_value) {0};
	if (t == Py_None) continue;
	if (PyArray_CheckExact(t)) {
	    PyArrayObject *a = (PyArrayObject *)t;
	    int n = PyArray_NDIM(a), k = PyArray_TYPE(a);
	    if (n > 2) continue;
	    v[i].type = k == NPY_DOUBLE && PyArray_ISNOTSWAPPED(a) ? XTX_VALUE_DOUBLE :
		PyTypeNum_ISINTEGER(k) ? XTX_VALUE_INTEGER : k == NPY_BOOL ? XTX_VALUE_LOGICAL : XTX_VALUE_OTHER;
	    v[i].ndim = n;
	    v[i].rows = n ? PyArray_DIM(a, 0) : 1;
	    v[i].cols = n == 2 ? PyArray_DIM(a, 1) : 1;
	    continue;
	}
	if (!PyTuple_Check(t) || !PyArg_ParseTuple(t, "iinnii", &v[i].type, &v[i].ndim, &v[i].rows, &v[i].cols, &v[i].design, &v[i].scale))
	    return -1;
    }
    return 0;
}

static PyObject *plan_ints(const int *x, int n)
{
    PyObject *out = PyTuple_New(n);
    for (int i = 0; out && i < n; i++) {
	PyObject *k = PyLong_FromLong(x[i]);
	if (!k) { Py_CLEAR(out); break; }
	PyTuple_SET_ITEM(out, i, k);
    }
    return out;
}

/* plan(graph, state, outside, values): (stages, steps) of a block (xtx_plan()). Each step is a tuple: its kind and
   its numbers. */
static PyObject *py_plan(PyObject *self, PyObject *args)
{
    PyObject *graph, *state, *outside, *values, *steps = NULL, *out = NULL;
    if (!PyArg_ParseTuple(args, "O!O!O!O!", &PyList_Type, &graph, &PyList_Type, &state, &PyList_Type, &outside, &PyList_Type, &values))
	return NULL;
    Py_ssize_t m = PyList_GET_SIZE(graph), n = PyList_GET_SIZE(state), k = PyList_GET_SIZE(outside);
    if (m > INT_MAX / 4 || n > INT_MAX / 4 || k > INT_MAX / 4 || PyList_GET_SIZE(values) != n)
	return PyErr_Format(PyExc_ValueError, "Invalid graph");
    int *mem = malloc((size_t) (m + 2 * n + 1) * sizeof(int)), *plan = NULL, size = 0;
    xtx_value *v = malloc((size_t) (n + k + 1) * sizeof(xtx_value));
    if (!mem || !v) { PyErr_NoMemory(); goto done; }
    for (Py_ssize_t i = 0; i < m + n; i++) {
	long x = PyLong_AsLong(i < m ? PyList_GET_ITEM(graph, i) : PyList_GET_ITEM(state, i - m));
	if (x == -1 && PyErr_Occurred()) goto done;
	mem[i] = x > INT_MAX || x < INT_MIN ? INT_MAX : (int) x; /* (refused below) */
    }
    if (plan_values(outside, v) < 0 || plan_values(values, v + k) < 0) goto done;
    plan = xtx_plan((int) n, (int) m, mem, mem + m, (int) k, v, v + k, 0, mem + m + n, &size);
    if (!plan) { PyErr_SetString(PyExc_ValueError, "Invalid graph"); goto done; }
    if (!(steps = PyList_New(0))) goto done;
    for (int i = 1; i < size; i += plan[i] + 1) {
	PyObject *one = plan_ints(plan + i + 1, plan[i]);
	int bad = !one || PyList_Append(steps, one) < 0;
	Py_XDECREF(one);
	if (bad) goto done;
    }
    out = Py_BuildValue("(NO)", plan_ints(mem + m + n, (int) n), steps);
done:
    Py_XDECREF(steps);
    free(plan);
    free(mem);
    free(v);
    return out;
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

/* ------------------------------------------------------------------------
   Fused products, row expressions and compact Gram operators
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

/* fold_array pins an aligned contiguous double array in either order.
   A singleton dimension can use either convention. */
static xtx_dense_input dense_input(PyArrayObject *x)
{
    return (xtx_dense_input){PyArray_DATA(x), !PyArray_IS_F_CONTIGUOUS(x)};
}

/* A compiled row expression borrows only buffers pinned by the caller.
   No Python operation occurs on the worker threads. */
typedef struct {
    const sctx *S;
    xtx_dense_input matrix;
    const double *b;
    xtx_len n;
    int p, order, threads, ok;
    xtx_expr_program program;
    double *gram, *rhs, value;
    int outputs;
    const int *kind;
    double *dest[XTX_EXPR_MAX];
} expr_job;

static void do_expr(void *v)
{
    expr_job *a = v;
    if (a->outputs) {
        if (!xtx_panel_inputs(&a->program, a->outputs, a->kind, a->kind + a->outputs)) return;
        a->ok = xtx_panel_run(a->S, a->matrix, a->n, a->p, a->b, &a->program,
                              a->outputs, a->kind, a->kind + a->outputs, a->dest, a->threads);
        return;
    }
    if ((a->matrix.data && !xtx_core_safe_product(a->matrix.data, a->n * a->p)) ||
        (a->b && !xtx_core_safe_product(a->b, a->p))) return;
    xtx_tiles *tiles = xtx_tiles_new(a->S, a->matrix, a->n, a->p, a->order, a->S != NULL);
    if (!tiles) return;
    /* A non-null beta selects the callback path, even without an ETA instruction. */
    const double *beta = a->b;
    if (!beta) {
        double *zero = xtx_alloc(a->p, sizeof(double));
        xtx_zero(zero, a->p);
        beta = zero;
    }
    a->value = xtx_tiles_run(tiles, beta, NULL, a->threads, xtx_tile_expr, &a->program,
                             NULL, a->rhs, a->gram);
    a->ok = isfinite(a->value) && (!a->rhs || xtx_core_all_finite(a->rhs, a->p)) &&
        (!a->gram || xtx_core_all_finite(a->gram, (xtx_len) a->p * a->p));
}

static PyObject *py_tile_expr(PyObject *self, PyObject *args)
{
    int p, g, h, sum, threads;
    PyObject *x, *b, *inputs, *out = NULL, *gram = NULL, *rhs = NULL;
    PyArrayObject *ops, *panel = NULL;
    PyObject *stored = NULL;
    double *stores[XTX_EXPR_MAX] = {0};
    const double *values[XTX_EXPR_MAX];
    xtx_len lengths[XTX_EXPR_MAX];
    const design *D = NULL;
    held refs = {0};
    expr_job job = {0};
    (void) self;
    if (!PyArg_ParseTuple(args, "OOO!O!iiii|O!", &x, &b, &PyArray_Type, &ops,
                          &PyTuple_Type, &inputs, &g, &h, &sum, &threads, &PyArray_Type, &panel)) return NULL;
    if (PyArray_Check(x) ? PyArray_NDIM((PyArrayObject *) x) != 2 || PyArray_DIM((PyArrayObject *) x, 1) > INT_MAX : !a_design(x, &D)) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "expected a design or a matrix");
        return NULL;
    }
    Py_ssize_t n = D ? (Py_ssize_t) D->S.n : PyArray_DIM((PyArrayObject *) x, 0);
    p = D ? D->S.p : (int) PyArray_DIM((PyArrayObject *) x, 1);
    Py_ssize_t count = PyTuple_GET_SIZE(inputs);
    if (n <= 0 || p <= 0 || count > XTX_EXPR_MAX || PyArray_TYPE(ops) != NPY_INT || !PyArray_ISCARRAY_RO(ops) ||
        PyArray_NDIM(ops) != 2 || PyArray_DIM(ops, 1) != 3 || PyArray_DIM(ops, 0) > XTX_EXPR_MAX)
        Py_RETURN_NONE;
    for (int i = 0; i < count; i++) {
        PyArrayObject *a = as_array(PyTuple_GET_ITEM(inputs, i), NPY_FLOAT64, 0, 1);
        if (!a || hold(&refs, a) < 0) goto done;
        if (PyArray_NDIM(a) > 1) goto done;
        values[i] = (const double *) PyArray_DATA(a);
        lengths[i] = PyArray_SIZE(a);
    }
    if ((!panel || PyArray_NDIM(panel) == 1 || PyArray_DIM(ops, 0)) && !xtx_expr_init(&job.program, n, (int) PyArray_DIM(ops, 0), (const int *) PyArray_DATA(ops),
                       (int) count, values, NULL, lengths, g, h, sum)) goto done;
    if (job.program.uses_eta && b == Py_None) goto done;
    if (!D) {
        PyArrayObject *a = fold_array(x);
        if (!a || hold(&refs,a) < 0) goto done;
        if (PyArray_NDIM(a) != 2 || PyArray_DIM(a,0) != n || PyArray_DIM(a,1) != p) goto done;
        job.matrix = dense_input(a);
    } else job.S = &D->S;
    if (doubles(&refs, b, p, NULL, "beta", &job.b) < 0) goto done;
    job.n = n;
    job.p = p;
    job.order = h >= 0 ? 2 : g >= 0;
    job.threads = threads_of(threads);
    /* A vector lists row registers, a matrix describes a panel. */
    if (panel && PyArray_NDIM(panel) == 1) {
        if (PyArray_TYPE(panel) != NPY_INT || !PyArray_ISCARRAY_RO(panel) ||
            PyArray_SIZE(panel) > job.program.nodes) goto done;
        stored = PyTuple_New(PyArray_SIZE(panel));
        if (!stored) goto done;
        job.program.stores = stores;
        for (int i = 0; i < PyArray_SIZE(panel); i++) {
            int j = ((int *)PyArray_DATA(panel))[i];
            if (j < 0 || j >= job.program.nodes || stores[j]) goto done;
            npy_intp length = n;
            PyObject *v = PyArray_EMPTY(1,&length,NPY_DOUBLE,0);
            if (!v) goto done;
            PyTuple_SET_ITEM(stored,i,v);
            stores[j] = PyArray_DATA((PyArrayObject *)v);
        }
    } else if (panel) {
        if (PyArray_TYPE(panel) != NPY_INT || !PyArray_ISCARRAY_RO(panel) ||
            PyArray_NDIM(panel) != 2 || PyArray_DIM(panel, 0) != 2 ||
            PyArray_DIM(panel, 1) < 1 || PyArray_DIM(panel, 1) > XTX_EXPR_MAX) goto done;
        job.outputs = (int) PyArray_DIM(panel, 1);
        job.kind = (const int *) PyArray_DATA(panel);
        out = PyTuple_New(job.outputs);
        if (!out) goto done;
        for (int i = 0; i < job.outputs; i++) {
            npy_intp size = xtx_panel_length(job.kind[i], n, p);
            PyObject *v = size ? PyArray_EMPTY(1, &size, NPY_FLOAT64, 0) : NULL;
            if (!v) { Py_CLEAR(out); goto done; }
            PyTuple_SET_ITEM(out, i, v);
            job.dest[i] = (double *) PyArray_DATA((PyArrayObject *) v);
        }
        if (run_core(do_expr, &job) < 0 || !job.ok) Py_CLEAR(out);
        goto done;
    }
    npy_intp dims[] = {p, p};
    if (job.order) {
        rhs = PyArray_EMPTY(1, dims, NPY_FLOAT64, 0);
        if (!rhs) goto done;
        job.rhs = (double *) PyArray_DATA((PyArrayObject *) rhs);
    }
    if (h >= 0) {
        gram = PyArray_EMPTY(2, dims, NPY_FLOAT64, 1);
        if (!gram) goto done;
        job.gram = (double *) PyArray_DATA((PyArrayObject *) gram);
    }
    if (run_core(do_expr, &job) == 0 && job.ok)
        out = Py_BuildValue(stored ? "OOdO" : "OOd", gram ? gram : Py_None, g >= 0 ? rhs : Py_None, job.value, stored);
done:
    Py_XDECREF(stored);
    Py_XDECREF(gram);
    Py_XDECREF(rhs);
    release(&refs);
    if (!out && !PyErr_Occurred()) Py_RETURN_NONE;
    return out;
}

typedef struct { xtx_dense_input X, V; const double *b; npy_intp n; int p, T, ok; double *out, *xb; } dquad_job;
typedef struct {
    const sctx *S;
    const double *X, *R;
    const int *pivot;
    xtx_len n, rs, cs;
    int p, threads;
    double *out;
    const char *err;
} factor_call;

static void do_factor_quad(void *v)
{
    factor_call *a = v;
    xtx_rows *rows = a->S ? xtx_rows_new(a->S,XTX_ROWS_FORMULAIC,NAN) : NULL;
    /* Codes may be mutable. A partition only lives for this call. */
    xtx_partition g = {0};
    if (a->S) g = xtx_factor_groups(a->S);
    a->err = xtx_factor_quad(rows,a->X,a->rs,a->cs,a->n,a->p,a->R,a->pivot,g,a->threads,a->out);
}

static PyObject *py_factor_quad(PyObject *self, PyObject *args)
{
    PyObject *x, *pivot;
    PyArrayObject *R;
    factor_call a = {0};
    (void)self;
    if (!PyArg_ParseTuple(args,"OO!Oi",&x,&PyArray_Type,&R,&pivot,&a.threads)) return NULL;
    if (PyArray_Check(x)) {
        PyArrayObject *X = (PyArrayObject *)x;
        if (PyArray_NDIM(X)!=2 || PyArray_DIM(X,1)>INT_MAX || PyArray_TYPE(X)!=NPY_DOUBLE ||
            !PyArray_ISALIGNED(X) || !PyArray_ISNOTSWAPPED(X)) goto invalid;
        a.n = PyArray_DIM(X,0);
        a.p = (int)PyArray_DIM(X,1);
        a.rs = PyArray_STRIDE(X,0)/(npy_intp)sizeof(double);
        a.cs = PyArray_STRIDE(X,1)/(npy_intp)sizeof(double);
        a.X = PyArray_DATA(X);
    } else {
        const design *D = NULL;
        if (!a_design(x,&D)) return NULL;
        a.S = &D->S;
        a.n = a.S->n;
        a.p = a.S->p;
    }
    if (PyArray_NDIM(R)!=2 || PyArray_DIM(R,0)!=a.p || PyArray_DIM(R,1)!=a.p ||
        PyArray_TYPE(R)!=NPY_DOUBLE || !PyArray_ISFARRAY_RO(R) || !PyArray_ISNOTSWAPPED(R)) goto invalid;
    a.R = PyArray_DATA(R);
    if (pivot != Py_None) {
        PyArrayObject *P = (PyArrayObject *)pivot;
        if (!PyArray_Check(P) || PyArray_NDIM(P)!=1 || PyArray_SIZE(P)!=a.p ||
            PyArray_TYPE(P)!=NPY_INT || !PyArray_ISCARRAY_RO(P) || !PyArray_ISNOTSWAPPED(P)) goto invalid;
        a.pivot = PyArray_DATA(P);
    }
    npy_intp n = a.n;
    PyObject *out = PyArray_EMPTY(1,&n,NPY_DOUBLE,0);
    if (!out) return NULL;
    a.out = PyArray_DATA((PyArrayObject *)out);
    if (run_core(do_factor_quad,&a)<0 || a.err) {
        Py_DECREF(out);
        if (a.err) PyErr_SetString(PyExc_ValueError,a.err);
        return NULL;
    }
    return out;
invalid:
    PyErr_SetString(PyExc_ValueError,"invalid matrix, factor or pivot dimensions or storage");
    return NULL;
}

static void do_dense_quad(void *v)
{
    dquad_job *a = v;
    a->ok = xtx_core_dense_quad(a->X, a->n, a->p, a->V, a->T, a->out, a->b, a->xb);
}

/* dense_quad(X, V, nthreads[, b]): diag(X V X') of a matrix, or (X b, diag(X V X')),
   or None when the core declines. */
static PyObject *py_dense_quad(PyObject *self, PyObject *args)
{
    PyObject *X_o, *V_o, *b_o = Py_None, *q = NULL, *xb = NULL, *out = NULL;
    PyArrayObject *X = NULL, *V = NULL;
    held h = {0};
    const double *b;
    int nthreads;
    if (!PyArg_ParseTuple(args, "OOi|O", &X_o, &V_o, &nthreads, &b_o)) return NULL;
    X = fold_array(X_o);
    V = X ? fold_array(V_o) : NULL;
    if (!V) goto done;
    if (PyArray_NDIM(X) != 2 || PyArray_NDIM(V) != 2 || PyArray_DIM(X, 1) > INT_MAX ||
	PyArray_DIM(V, 0) != PyArray_DIM(X, 1) || PyArray_DIM(V, 1) != PyArray_DIM(X, 1)) {
	PyErr_SetString(PyExc_ValueError, "`V` must have one row and one column per column of `X`");
	goto done;
    }
    if (doubles(&h, b_o, PyArray_DIM(X, 1), NULL, "b", &b) < 0) goto done;
    npy_intp n = PyArray_DIM(X, 0);
    if (!(q = PyArray_EMPTY(1, &n, NPY_FLOAT64, 0)) || (b && !(xb = PyArray_EMPTY(1, &n, NPY_FLOAT64, 0)))) goto done;
    dquad_job job = {dense_input(X), dense_input(V), b, n, (int) PyArray_DIM(X, 1),
		     threads_of(nthreads), 0, (double *) PyArray_DATA((PyArrayObject *) q),
		     b ? (double *) PyArray_DATA((PyArrayObject *) xb) : NULL};
    if (run_core(do_dense_quad, &job) < 0) goto done;
    out = !job.ok ? Py_NewRef(Py_None) : b ? PyTuple_Pack(2, xb, q) : Py_NewRef(q);
done:
    Py_XDECREF(X);
    Py_XDECREF(V);
    Py_XDECREF(q);
    Py_XDECREF(xb);
    release(&h);
    return out;
}

/* contract_predict(design, b, V, cap, threads): (X b, diag(X V X')) from the tables of the terms, or None
   when they would hold more than cap doubles; b None: no X b. */
typedef struct { const sctx *S; const double *b, *V; double cap; int T, ok; double *xb, *q; } cpredict_job;
static void do_cpredict(void *v)
{
    cpredict_job *a = v;
    a->ok = xtx_core_predict(a->S, a->V, a->cap, a->T, a->q, a->b, a->xb);
}

/* rows_predict(spec, b, V, threads): the same from the entries of each row (spec: a jspec). */
typedef struct { jspec *J; const double *b, *V; int k, T; double *xb, *q; } rpredict_job;
static void do_rpredict(void *v)
{
    rpredict_job *a = v;
    xtx_jrows J;
    jspec_rows(a->J, &J);
    if (a->J->cols)
	xtx_rows_predict_sel(&J, (const int *) PyArray_DATA(a->J->cols), a->k, a->V, NULL, a->T, a->q, a->b, a->xb);
    else predict_rows(a->J, &J, a->V, a->T, a->q, a->b, a->xb);
}

static PyObject *predict(PyObject *args, int rows)
{
    int nthreads, k = 0, ok = 0;
    double cap = 0;
    PyObject *spec = NULL, *b_o, *V_o, *xb = NULL, *q = NULL, *out = NULL;
    const double *b, *V;
    const design *D = NULL;
    jspec J = {0};
    held h = {0};
    if (rows ? !PyArg_ParseTuple(args, "OOOi", &spec, &b_o, &V_o, &nthreads)
	: !PyArg_ParseTuple(args, "O&OOdi", a_design, &D, &b_o, &V_o, &cap, &nthreads)) return NULL;
    if (rows && jspec_build(&J, spec) < 0) goto done;
    npy_intp n = rows ? J.n : D->S.n;
    int p = !rows ? D->S.p : J.cols ? (int) PyArray_SIZE(J.cols) : J.p;
    if (doubles(&h, b_o, p, NULL, "b", &b) < 0 || doubles(&h, V_o, p, &k, "V", &V) < 0) goto done;
    if (!V || k != p) { PyErr_SetString(PyExc_ValueError, "`V` must be p x p"); goto done; }
    if (!(xb = b ? PyArray_EMPTY(1, &n, NPY_FLOAT64, 0) : Py_NewRef(Py_None)) || !(q = PyArray_EMPTY(1, &n, NPY_FLOAT64, 0))) goto done;
    double *xbp = b ? (double *) PyArray_DATA((PyArrayObject *) xb) : NULL, *qp = (double *) PyArray_DATA((PyArrayObject *) q);
    if (rows) {
	rpredict_job job = {&J, b, V, p, threads_of(nthreads), xbp, qp};
	if (run_core(do_rpredict, &job) < 0) goto done;
	ok = 1;
    } else {
	cpredict_job job = {&D->S, b, V, cap, threads_of(nthreads), 0, xbp, qp};
	if (run_core(do_cpredict, &job) < 0) goto done;
	ok = job.ok;
    }
    out = ok ? PyTuple_Pack(2, xb, q) : Py_NewRef(Py_None);
done:
    Py_XDECREF(xb);
    Py_XDECREF(q);
    release(&h);
    jspec_free(&J);
    return out;
}

static PyObject *py_contract_predict(PyObject *self, PyObject *args) { (void) self; return predict(args, 0); }
static PyObject *py_rows_predict(PyObject *self, PyObject *args) { (void) self; return predict(args, 1); }

/* gram_many(spec, w, B, threads): X' diag(w) X B (p x K), a row at a time (every column of spec). */
typedef struct { jspec *J; const double *w, *B; int k, T; double *out; } many_job;
static void do_many(void *v)
{
    many_job *a = v;
    xtx_jrows J;
    jspec_rows(a->J, &J);
    xtx_rows_gram_many(&J, a->w, a->B, a->k, a->T, a->out);
}

static PyObject *py_gram_many(PyObject *self, PyObject *args)
{
    int nthreads, k = 0;
    PyObject *spec, *w_o, *B_o, *out = NULL;
    const double *w, *B;
    jspec J = {0};
    held h = {0};
    (void) self;
    if (!PyArg_ParseTuple(args, "OOOi", &spec, &w_o, &B_o, &nthreads)) return NULL;
    if (jspec_build(&J, spec) < 0 || doubles(&h, w_o, J.n, NULL, "weights", &w) < 0 ||
	doubles(&h, B_o, J.p, &k, "v", &B) < 0) goto done;
    if (!B || k < 1 || J.cols) { PyErr_SetString(PyExc_ValueError, "invalid directions"); goto done; }
    npy_intp dims[2] = {J.p, k};
    if (!(out = PyArray_EMPTY(2, dims, NPY_FLOAT64, 1))) goto done;
    many_job job = {&J, w, B, k, threads_of(nthreads), (double *) PyArray_DATA((PyArrayObject *) out)};
    if (run_core(do_many, &job) < 0) Py_CLEAR(out);
done:
    release(&h);
    jspec_free(&J);
    return out;
}

/* gram_operator() (core/cells.c). The plan (int32) and the numbers (float64)
   are the arrays of that file. design: None for a matrix without terms. */
typedef struct {
    const sctx *S; int p, moments, solver, nrhs, ok; int *plan; const int *P; xtx_len len, nv;
    const double *w, *ridge, *rhs, *v; double *diag, *prod, *out;
} gop_job;
static void do_gop_plan(void *v)
{
    gop_job *a = v;
    int *plan;
    a->len = xtx_core_gop_plan(a->S, a->p, a->moments, &plan);
    if ((a->plan = (int *) malloc((size_t) a->len * sizeof(int)))) memcpy(a->plan, plan, (size_t) a->len * sizeof(int));
}
static void do_gop_size(void *v) { gop_job *a = v; a->nv = xtx_core_gop_size(a->P, a->len, a->solver); }
static void do_gop_build(void *v)
{
    gop_job *a = v;
    a->ok = xtx_core_gop_build(a->P, a->len, a->S, a->solver, a->w, a->ridge, a->nrhs, a->rhs, a->diag, a->prod, a->out);
}
static void do_gop_mult(void *v) { gop_job *a = v; xtx_core_gop_mult(a->P, a->len, a->v, a->nv, a->nrhs, a->rhs, a->out); }
static void do_gop_solve(void *v) { gop_job *a = v; a->ok = xtx_core_gop_solve(a->P, a->len, a->v, a->nv, a->nrhs, a->rhs, a->out); }

/* gop_plan(design, p, moments) */
static PyObject *py_gop_plan(PyObject *self, PyObject *args)
{
    PyObject *out = NULL;
    const design *D;
    gop_job job = {0};
    (void) self;
    if (!PyArg_ParseTuple(args, "O&ii", optional_design, &D, &job.p, &job.moments)) return NULL;
    if (D && D->S.p != job.p) { PyErr_SetString(PyExc_ValueError, "one coefficient per column of the design"); return NULL; }
    job.S = D ? &D->S : NULL;
    if (run_core(do_gop_plan, &job) < 0) return NULL;
    out = job.plan ? owned_array(job.plan, (npy_intp) job.len, NPY_INT32) : PyErr_NoMemory();
    return out;
}

/* gop_build(design, plan, solver, w, ridge, rhs, diag): (numbers, diag(X'WX), X' rhs or None), or None when a
   sum is not finite. diag is needed when the products read the rows. */
static PyObject *py_gop_build(PyObject *self, PyObject *args)
{
    PyObject *plan, *w, *ridge, *rhs, *d, *numbers = NULL, *diag = NULL, *prod = NULL, *out = NULL;
    const design *D;
    held h = {0};
    gop_job job = {0};
    npy_intp len, size;
    const double *known;
    (void) self;
    if (!PyArg_ParseTuple(args, "O&OiOOOO", optional_design, &D, &plan, &job.solver, &w, &ridge, &rhs, &d)) return NULL;
    if (integers(&h, plan, -1, "plan", &job.P, &len) < 0) goto done;
    int kind = job.P && len > XTX_GOP_NCOL ? job.P[XTX_GOP_KIND] : -1;
    if (kind < 0 || (D ? D->S.p != job.P[XTX_GOP_NCOL] : kind != XTX_GOP_ROWS)) {
	PyErr_SetString(PyExc_ValueError, "invalid arguments of a Gram operator");
	goto done;
    }
    job.len = len;
    npy_intp p = job.p = job.P[XTX_GOP_NCOL];
    if (doubles(&h, ridge, p, NULL, "ridge", &job.ridge) < 0 || doubles(&h, d, p, NULL, "diag", &known) < 0) goto done;
    if (!job.ridge || (kind == XTX_GOP_ROWS && !known)) {
	PyErr_SetString(PyExc_ValueError, "invalid arguments of a Gram operator");
	goto done;
    }
    if (kind != XTX_GOP_ROWS) { /* (the products by rows read the weights themselves) */
	job.S = &D->S;
	if (doubles(&h, w, D->S.n, NULL, "weights", &job.w) < 0 || doubles(&h, rhs, D->S.n, &job.nrhs, "rhs", &job.rhs) < 0) goto done;
    }
    if (kind != XTX_GOP_CELLS) job.nrhs = 0;
    if (run_core(do_gop_size, &job) < 0) goto done;
    size = (npy_intp) job.nv;
    npy_intp dims[2] = {p, job.nrhs};
    if (!(numbers = PyArray_EMPTY(1, &size, NPY_FLOAT64, 0)) || !(diag = PyArray_EMPTY(1, &p, NPY_FLOAT64, 0)) ||
	!(prod = job.nrhs ? PyArray_EMPTY(2, dims, NPY_FLOAT64, 1) : Py_NewRef(Py_None))) goto done;
    job.out = (double *) PyArray_DATA((PyArrayObject *) numbers);
    job.diag = (double *) PyArray_DATA((PyArrayObject *) diag);
    if (job.nrhs) job.prod = (double *) PyArray_DATA((PyArrayObject *) prod);
    if (kind == XTX_GOP_ROWS) memcpy(job.diag, known, (size_t) p * sizeof(double));
    if (run_core(do_gop_build, &job) == 0) out = job.ok ? PyTuple_Pack(3, numbers, diag, prod) : Py_NewRef(Py_None);
done:
    Py_XDECREF(numbers);
    Py_XDECREF(diag);
    Py_XDECREF(prod);
    release(&h);
    return out;
}

/* gop_apply(p, plan, numbers, B, solve): the product with B, or the approximate solution (None: negative weights). */
static PyObject *py_gop_apply(PyObject *self, PyObject *args)
{
    PyObject *plan, *numbers, *B, *out = NULL;
    held h = {0};
    gop_job job = {0};
    npy_intp len, nv;
    int solve;
    (void) self;
    if (!PyArg_ParseTuple(args, "iOO!Op", &job.p, &plan, &PyArray_Type, &numbers, &B, &solve)) return NULL;
    nv = PyArray_SIZE((PyArrayObject *) numbers);
    if (integers(&h, plan, -1, "plan", &job.P, &len) < 0 || doubles(&h, numbers, nv, NULL, "numbers", &job.v) < 0 ||
	doubles(&h, B, job.p, &job.nrhs, "v", &job.rhs) < 0) goto done;
    if (!job.P || !job.rhs || len <= XTX_GOP_NCOL || job.P[XTX_GOP_NCOL] != job.p) {
	PyErr_SetString(PyExc_ValueError, "invalid arguments of a Gram operator");
	goto done;
    }
    job.len = len;
    job.nv = nv;
    job.ok = 1;
    npy_intp dims[2] = {job.p, job.nrhs};
    if (!(out = PyArray_EMPTY(2, dims, NPY_FLOAT64, 1))) goto done;
    job.out = (double *) PyArray_DATA((PyArrayObject *) out);
    if (run_core(solve ? do_gop_solve : do_gop_mult, &job) < 0) Py_CLEAR(out);
    else if (!job.ok) { Py_DECREF(out); out = Py_NewRef(Py_None); }
done:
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

/* stat_new(stat, G, p): a reduction within groups over blocks of rows
   (xtx_stat_start() in core/xtx_core.h).  stat_add(state, m, codes, X, w): one
   block of m rows (codes and w may be None).  stat_next(state): None when the
   same blocks are needed again, else the results (G x p). */
typedef struct { xtx_stat *A; PyObject *out; } stat_state;

static void stat_free(PyObject *cap)
{
    stat_state *s = (stat_state *) PyCapsule_GetPointer(cap, "XtX.stat");
    PyMem_Free(s->A);
    Py_XDECREF(s->out);
    PyMem_Free(s);
}

static PyObject *py_stat_new(PyObject *self, PyObject *args)
{
    const char *name;
    int G, p;
    if (!PyArg_ParseTuple(args, "sii", &name, &G, &p)) return NULL;
    int op = xtx_stat_code(name);
    if (op < 0 || G < 0 || p < 0) { PyErr_SetString(PyExc_ValueError, "invalid statistic"); return NULL; }
    npy_intp dims[2] = {G, p};
    stat_state *s = (stat_state *) PyMem_Calloc(1, sizeof(stat_state));
    if (!s) return PyErr_NoMemory();
    PyObject *cap = PyCapsule_New(s, "XtX.stat", stat_free);
    if (!cap) { PyMem_Free(s); return NULL; }
    void *memory = PyMem_Malloc(xtx_stat_size(op, G, p));
    s->A = (xtx_stat *) memory;
    s->out = PyArray_EMPTY(2, dims, NPY_FLOAT64, 1);
    if (!memory || !s->out) { Py_DECREF(cap); return PyErr_Occurred() ? NULL : PyErr_NoMemory(); }
    xtx_stat_start(memory, op, G, p, NAN, (double *) PyArray_DATA((PyArrayObject *) s->out));
    return cap;
}

typedef struct { xtx_stat *A; const int *codes; npy_intp m; const double *X, *w; } stat_job;
static void do_stat_add(void *v) { stat_job *a = v; xtx_stat_add(a->A, a->codes, a->m, a->X, a->m, a->w); }

static PyObject *py_stat_add(PyObject *self, PyObject *args)
{
    PyObject *cap, *codes, *X_o, *w, *out = NULL;
    held h = {0};
    stat_job job = {0};
    int p;
    if (!PyArg_ParseTuple(args, "OnOOO", &cap, &job.m, &codes, &X_o, &w)) return NULL;
    stat_state *s = (stat_state *) PyCapsule_GetPointer(cap, "XtX.stat");
    if (!s) return NULL;
    job.A = s->A;
    if (integers(&h, codes, job.m, "codes", &job.codes, NULL) == 0 &&
	doubles(&h, w, job.m, NULL, "weights", &job.w) == 0 && doubles(&h, X_o, job.m, &p, "X", &job.X) == 0) {
	if (!job.X || p != PyArray_DIM((PyArrayObject *) s->out, 1))
	    PyErr_SetString(PyExc_ValueError, "`X` has the wrong dimensions");
	else if (run_core(do_stat_add, &job) == 0) out = Py_NewRef(Py_None);
    }
    release(&h);
    return out;
}

static PyObject *py_stat_next(PyObject *self, PyObject *cap)
{
    stat_state *s = (stat_state *) PyCapsule_GetPointer(cap, "XtX.stat");
    if (!s) return NULL;
    return Py_NewRef(xtx_stat_next(s->A) ? Py_None : s->out);
}

static PyMethodDef methods[] = {
    {"fill", py_fill, METH_VARARGS, "The dense model matrix."},
    {"sparse", py_sparse, METH_VARARGS, "The CSC form of the dense model matrix."},
    {"struct_ok", py_struct_ok, METH_VARARGS, "Can the structured kernels handle the design?"},
    {"gram", py_gram, METH_VARARGS, "X'WX, optional X'WY and requested response squares."},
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
    {"contract_gsum", py_contract_gsum, METH_VARARGS, "Sums of the design's columns by group from the cells."},
    {"contract_quad_sparse", py_contract_quad_sparse, METH_VARARGS, "Is the row kernel better than the tables for diag(X V X')?"},
    {"factor_quad", py_factor_quad, METH_VARARGS, "Squared row norms after a triangular solve."},
    {"dense_quad", py_dense_quad, METH_VARARGS, "diag(X V X') of a matrix, or None when the core declines."},
    {"gram_diag", py_gram_diag, METH_VARARGS, "diag(X' diag(w) X), contracted in the core."},
    {"cross", py_cross, METH_VARARGS, "X' diag(w) Y of two designs, or None when the core prefers the row entries."},
    {"gsum", py_gsum, METH_VARARGS, "Sums of the design's columns by group, or None when the tables would be too large."},
    /* xrtg */
    {"rows", py_rows, METH_VARARGS, "Row-entry kernels for designs the structured kernels decline."},
    {"gram_select_plan", py_gram_select_plan, METH_VARARGS, "Use selected columns if the full temporary is oversized."},
    {"large_groups", py_large_groups, METH_VARARGS, "Can a grouped Gram benefit from structured products?"},
    {"gram_partition", py_gram_partition, METH_VARARGS, "Stable row partition for a structured grouped Gram, or None."},
    {"quad_sel", py_quad_sel, METH_VARARGS, "Quadratic forms of selected columns."},
    {"needed_terms", py_needed_terms, METH_VARARGS, "The terms of a joint design that a product lists."},
    {"collapse", py_collapse, METH_VARARGS, "Sum repeated coefficients or both dimensions of a square form."},
    {"gram_sel", py_gram_sel, METH_VARARGS, "Gram blocks of selected columns (and per group) by the row-entry kernels."},
    {"gram_pairs", py_gram_pairs, METH_VARARGS, "Gram entries at paired column indices."},
    {"all_finite", py_all_finite, METH_VARARGS, "Are all values finite?"},
    {"tile_expr", py_tile_expr, METH_VARARGS, "Evaluate a row expression on tiles, or None."},
    {"contract_predict", py_contract_predict, METH_VARARGS, "(X b, diag(X V X')) from tables, or None."},
    {"rows_predict", py_rows_predict, METH_VARARGS, "(X b, diag(X V X')) from the entries of each row."},
    {"gram_many", py_gram_many, METH_VARARGS, "X' diag(w) X B, a row at a time."},
    {"gop_plan", py_gop_plan, METH_VARARGS, "gram_operator(): what depends on the design alone."},
    {"gop_build", py_gop_build, METH_VARARGS, "gram_operator(): the numbers for given weights."},
    {"gop_apply", py_gop_apply, METH_VARARGS, "gram_operator(): a product, or an approximate solution."},
    {"patterns_new", py_patterns_new, METH_VARARGS, "A table of distinct rows across batches."},
    {"patterns_add", py_patterns_add, METH_VARARGS, "Add a batch: the rows of its new patterns, or None when full."},
    {"patterns_totals", py_patterns_totals, METH_VARARGS, "Counts and sums of the patterns."},
    /* a2yq */
    {"group_sum", py_group_sum, METH_VARARGS, "Sums of the columns of a matrix within groups."},
    {"crosstab", py_crosstab, METH_VARARGS, "A weighted crosstab of two codes, as compressed sparse rows."},
    {"group_lookup", py_group_lookup, METH_VARARGS, "values[codes], NaN outside 1..G."},
    {"group_nested", py_group_nested, METH_VARARGS, "Is the second code nested in the first?"},
    {"key_groups", py_key_groups, METH_O, "The groups of the rows, from the variables of a key."},
    {"key_match", py_key_match, METH_VARARGS, "The rows of new data among the levels of a key."},
    {"blas_threads", py_blas_threads, METH_VARARGS, "The number of threads of SciPy's BLAS (None: not controlled), set to n if it is given."},
    {"accelerate_state", py_accelerate_state, METH_NOARGS, "Whether Accelerate is on one thread here, and whether a kernel has kept it to one since the last call (None: not controlled)."},
    {"threads", py_threads, METH_VARARGS, "The threads to use of those available."},
    {"cpu_quota", py_cpu_quota, METH_VARARGS, "The CPUs that the control groups of the process allow."},
    {"max_threads", py_max_threads, METH_NOARGS, "OpenMP's maximum number of threads (1 without OpenMP, or in a forked process)."},
    {"min_chunk_rows", py_min_chunk_rows, METH_VARARGS, "Scheduling scale in rows (tests)."},
    /* w0a0 */
    {"col_norms", py_col_norms, METH_O, "Scaled Euclidean column norms."},
    {"center_rows", py_center_rows, METH_O, "Number of rows in the centering prototype."},
    {"center_shift", py_center_shift, METH_O, "The constant to subtract from a variable."},
    {"center_check", py_center_check, METH_VARARGS, "Check and clean a prototype shift transform."},
    {"center_terms", py_center_terms, METH_VARARGS, "Construct a shift transform directly from the terms."},
    {"center_closed", py_center_closed, METH_VARARGS, "Construct the closed shift transform."},
    {"qr_factor", py_qr_factor, METH_VARARGS, "Factor of a design from the products that a function gives."},
    {"qr_solve", py_qr_solve, METH_VARARGS, "Refined least squares coefficients from a factor."},
    /* (keep this line between the w0a0 and jbye entries) */
    /* jbye */
    /* 3x7y */
    /* m6nd */
    /* c190 */
    /* 6099 */
    {"sql_predict", py_sql_predict, METH_VARARGS, "X B of a remote design as SQL expressions and joins."},
    /* 0hc1 */
    {"plan_names", py_plan_names, METH_NOARGS, "The numbers of the kinds, types and steps of plan()."},
    {"plan", py_plan, METH_VARARGS, "The stages and the steps of a design_fuse() block."},
    {"block_rows", py_block_rows, METH_VARARGS, "Rows per dense block, optionally for a subset repair."},
    {"group_size", py_group_size, METH_VARARGS, "Values in a batch of grouped Gram matrices."},
    {"cell_design", py_cell_design, METH_VARARGS, "The design of the cells of a grouped scan."},
    /* e711 */
    {"sql_translate", py_sql_translate, METH_VARARGS, "A statement in the SQL of another database."},
    {"sql_text", py_sql_text, METH_VARARGS, "A statement or expression of the core, by name."},
    {"sql_repeatable", py_sql_repeatable, METH_VARARGS, "Whether identical expressions can share a column."},
    {"sql_volatile", py_sql_volatile, METH_VARARGS, "Whether a source gives other rows each time it is read."},
    {"sql_fusible", py_sql_fusible, METH_VARARGS, "Whether a statement can be put with others."},
    {"sql_fuse", py_sql_fuse, METH_VARARGS, "The plan of several statements as fewer."},
    {"sql_quote", py_sql_quote, METH_VARARGS, "Quoted identifiers."},
    {"sql_is_column", py_sql_is_column, METH_VARARGS, "Whether an expression is a column read as a DOUBLE."},
    {"sql_vnames", py_sql_vnames, METH_VARARGS, "Names of numeric columns in the base statement."},
    {"sql_request", py_sql_request, METH_VARARGS, "The scan statements and item map of a request."},
    {"remote_gram", py_remote_gram, METH_VARARGS, "X'WX of a remote design from the sums by cell."},
    {"remote_xty", py_remote_xty, METH_VARARGS, "X'WY of a remote design from the sums by cell."},
    {"remote_gsum", py_remote_gsum, METH_VARARGS, "Sums of the columns by group of a remote design."},
    {"stat_new", py_stat_new, METH_VARARGS, "Start a reduction within groups over blocks of rows."},
    {"stat_add", py_stat_add, METH_VARARGS, "Add a block of rows."},
    {"stat_next", py_stat_next, METH_O, "The results, or None when the same blocks are needed again."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_core", "The shared C core of XtX.", -1, methods,
    NULL, NULL, NULL, NULL
};

PyMODINIT_FUNC PyInit__core(void)
{
    load_pid = current_pid();
    PyObject *threading = PyImport_ImportModule("threading");
    PyObject *thread = threading ? PyObject_CallMethod(threading, "main_thread", NULL) : NULL;
    PyObject *ident = thread ? PyObject_GetAttrString(thread, "ident") : NULL;
    if (ident) main_thread = PyLong_AsUnsignedLong(ident);
    Py_XDECREF(ident); Py_XDECREF(thread); Py_XDECREF(threading);
    if (PyErr_Occurred()) return NULL;
    import_array();
    if (load_blas() < 0) return NULL;
    PyObject *m = PyModule_Create(&module);
    if (!m) return NULL;
    PyObject *max_cells = PyFloat_FromDouble(XTX_COMPRESS_MAX);
    if (!max_cells || PyType_Ready(&DesignType) < 0 || PyModule_AddObjectRef(m, "Design", (PyObject *) &DesignType) < 0 || PyModule_AddIntConstant(m, "TABLE_CAP", XTX_TABLE_CAP) < 0 ||
        PyModule_AddIntConstant(m, "DENSE_CHUNK", XTX_DENSE_CHUNK) < 0 ||
        PyModule_AddIntConstant(m, "PLAN_NONE", XTX_PLAN_NONE) < 0 ||
        PyModule_AddIntConstant(m, "GROUP_MAX", XTX_GROUP_MAX) < 0 ||
        PyModule_AddObjectRef(m, "COMPRESS_MAX", max_cells) < 0) {
        Py_CLEAR(m);
    }
    Py_XDECREF(max_cells);
    return m;
}
