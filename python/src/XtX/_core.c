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
#include <setjmp.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "core/xtx_core.h"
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
    blas_dgemm((char *) transa, (char *) transb, &m, &n, &k, &alpha, (double *) A, &lda,
	       (double *) B, &ldb, &beta, C, &ldc);
}

void xtx_dgemv(const char *trans, int m, int n, double alpha, const double *A,
	       int lda, const double *x, int incx, double beta, double *y, int incy)
{
    blas_dgemv((char *) trans, &m, &n, &alpha, (double *) A, &lda, (double *) x, &incx,
	       &beta, y, &incy);
}

void xtx_dsyrk(const char *uplo, const char *trans, int n, int k, double alpha,
	       const double *A, int lda, double beta, double *C, int ldc)
{
    blas_dsyrk((char *) uplo, (char *) trans, &n, &k, &alpha, (double *) A, &lda, &beta, C, &ldc);
}

double xtx_ddot(int n, const double *x, int incx, const double *y, int incy)
{
    return blas_ddot(&n, (double *) x, &incx, (double *) y, &incy);
}

void xtx_dtrmm(const char *side, const char *uplo, const char *transa, const char *diag,
	       int m, int n, double alpha, const double *A, int lda, double *B, int ldb)
{
    blas_dtrmm((char *) side, (char *) uplo, (char *) transa, (char *) diag, &m, &n, &alpha,
	       (double *) A, &lda, B, &ldb);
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

static int load_blas(void)
{
    PyObject *mod = PyImport_ImportModule("scipy.linalg.cython_blas");
    if (!mod) return -1;
    PyObject *capi = PyObject_GetAttrString(mod, "__pyx_capi__");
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

/* The compressed sparse columns of the dense matrix: each column filled
   by xtx_core_fill_column() (the values of xtx_core_fill(), bit for bit),
   then its exact zeros (+0 and -0) dropped, as scipy.sparse.csc_matrix()
   does on the dense matrix; NaN is kept. One dense column at a time; the
   entries grow in buffers (malloc), which the caller frees. status: 0, or
   1 out of memory, 2 more entries than an int32 index holds. */
typedef struct {
    const sctx *S; int p; int *indptr;
    int *ii; double *xx; size_t cap, nnz; double *col; int status;
} sparse_job;
static void do_sparse(void *v)
{
    sparse_job *a = v;
    xtx_len n = a->S->n;
    a->indptr[0] = 0;
    for (int j = 0; j < a->p; j++) {
	xtx_core_fill_column(a->S, j, a->col);
	if (a->nnz + (size_t) n > a->cap) {
	    size_t cap = a->cap;
	    while (a->nnz + (size_t) n > cap) cap *= 2;
	    int *ii = (int *) realloc(a->ii, cap * sizeof(int));
	    if (!ii) { a->status = 1; return; }
	    a->ii = ii;
	    double *xx = (double *) realloc(a->xx, cap * sizeof(double));
	    if (!xx) { a->status = 1; return; }
	    a->xx = xx;
	    a->cap = cap;
	}
	for (xtx_len r = 0; r < n; r++) {
	    double x = a->col[r];
	    if (x == 0.0) continue;
	    a->ii[a->nnz] = (int) r;
	    a->xx[a->nnz] = x;
	    a->nnz++;
	}
	if (a->nnz > INT_MAX) { a->status = 2; return; }
	a->indptr[j + 1] = (int) a->nnz;
    }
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
    PyObject *keep;   /* list of the arrays the terms point to */
} design;

static void design_free(design *D)
{
    PyMem_Free(D->S.t);
    D->S.t = NULL;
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
    for (Py_ssize_t k = 0; k < nt; k++) {
	PyObject *term = PyList_GET_ITEM(terms, k);
	int off, count;
	PyObject *comps;
	if (!PyArg_ParseTuple(term, "iiO!", &off, &count, &PyList_Type, &comps)) return -1;
	sterm *T = &D->S.t[D->S.nt++];
	Py_ssize_t nc = PyList_GET_SIZE(comps);
	if (nc == 0) { xtx_core_term_intercept(T, off); continue; }
	if (nc >= SMAXC) {
	    PyErr_SetString(PyExc_ValueError, "a term has too many variables");
	    return -1;
	}
	xtx_core_term_begin(T, off, count);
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
		PyArrayObject *x = as_array(PyTuple_GET_ITEM(comp, 2), NPY_FLOAT64, 1, 1);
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

/* (indptr, indices, data) of the CSC form of the dense matrix, int32
   indices; None when the matrix has more non-zero entries than int32
   holds. */
static PyObject *py_sparse(PyObject *self, PyObject *args)
{
    Py_ssize_t n;
    int p;
    PyObject *terms, *indptr = NULL, *indices = NULL, *data = NULL;
    design D = {0};
    sparse_job job = {0};
    if (!PyArg_ParseTuple(args, "niO", &n, &p, &terms)) return NULL;
    if (design_build(&D, n, p, terms) < 0) goto fail;
    npy_intp dp = (npy_intp) p + 1;
    indptr = PyArray_EMPTY(1, &dp, NPY_INT32, 0);
    if (!indptr) goto fail;
    job.S = &D.S;
    job.p = p;
    job.indptr = (int *) PyArray_DATA((PyArrayObject *) indptr);
    job.cap = n > 1024 ? (size_t) n : 1024;
    job.ii = (int *) malloc(job.cap * sizeof(int));
    job.xx = (double *) malloc(job.cap * sizeof(double));
    job.col = (double *) malloc((n > 0 ? (size_t) n : 1) * sizeof(double));
    if (!job.ii || !job.xx || !job.col) { PyErr_NoMemory(); goto fail; }
    if (run_core(do_sparse, &job) < 0) goto fail;
    if (job.status == 1) { PyErr_NoMemory(); goto fail; }
    if (job.status == 2) {
	free(job.ii); free(job.xx); free(job.col);
	design_free(&D);
	Py_DECREF(indptr);
	Py_RETURN_NONE;
    }
    npy_intp dn = (npy_intp) job.nnz;
    indices = PyArray_EMPTY(1, &dn, NPY_INT32, 0);
    data = PyArray_EMPTY(1, &dn, NPY_FLOAT64, 0);
    if (!indices || !data) goto fail;
    if (job.nnz) {
	memcpy(PyArray_DATA((PyArrayObject *) indices), job.ii, job.nnz * sizeof(int));
	memcpy(PyArray_DATA((PyArrayObject *) data), job.xx, job.nnz * sizeof(double));
    }
    free(job.ii); free(job.xx); free(job.col);
    design_free(&D);
    return Py_BuildValue("NNN", indptr, indices, data);
fail:
    free(job.ii); free(job.xx); free(job.col);
    design_free(&D);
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

static PyObject *py_max_threads(PyObject *self, PyObject *args)
{
#ifdef _OPENMP
    return PyLong_FromLong(omp_get_max_threads());
#else
    return PyLong_FromLong(1);
#endif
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
typedef struct { const sctx *S; const double *M; int ldm, G; double *o; } cgsum_job;
static void do_cgsum(void *v) { cgsum_job *a = v; xtx_core_gsum_contract(a->S, a->M, a->ldm, a->G, a->o); }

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

/* contract_gsum(n, p, terms, M): the G x p sums of the design's columns
   within groups from the Q x G matrix M of gsum(). */
static PyObject *py_contract_gsum(PyObject *self, PyObject *args)
{
    Py_ssize_t n;
    int p;
    PyObject *terms, *M_o, *out = NULL;
    PyArrayObject *M = NULL;
    design D = {0};
    if (!PyArg_ParseTuple(args, "niOO", &n, &p, &terms, &M_o)) return NULL;
    if (design_build(&D, n, p, terms) < 0) goto fail;
    M = (PyArrayObject *) PyArray_FromAny(M_o, PyArray_DescrFromType(NPY_FLOAT64), 2, 2,
					  NPY_ARRAY_ALIGNED | NPY_ARRAY_F_CONTIGUOUS, NULL);
    if (!M) goto fail;
    npy_intp dims[2] = {PyArray_DIM(M, 1), p};
    out = PyArray_EMPTY(2, dims, NPY_FLOAT64, 1);
    if (!out) goto fail;
    {
	cgsum_job job = {&D.S, (const double *) PyArray_DATA(M), (int) PyArray_DIM(M, 0),
			 (int) PyArray_DIM(M, 1), (double *) PyArray_DATA((PyArrayObject *) out)};
	if (run_core(do_cgsum, &job) < 0) goto fail;
    }
    Py_XDECREF(M);
    design_free(&D);
    return out;
fail:
    Py_XDECREF(M);
    Py_XDECREF(out);
    design_free(&D);
    return NULL;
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
    {"contract_xty", py_contract_xty, METH_VARARGS, "X'Y (p x K), contracted in the core."},
    {"contract_mult", py_contract_mult, METH_VARARGS, "X B, contracted in the core."},
    {"contract_quad", py_contract_quad, METH_VARARGS, "diag(X V X'), or None when the tables are too large."},
    {"contract_gsum", py_contract_gsum, METH_VARARGS, "Sums of the design's columns by group from the cells."},
    {"dense_columns", py_dense_columns, METH_VARARGS, "Columns of the dense part."},
    {"gsum", py_gsum, METH_VARARGS, "Sums of the design's columns by group."},
    {"kron_mode", py_kron_mode, METH_VARARGS, "One mode of a Kronecker product."},
    {"selection", py_selection, METH_VARARGS, "A contrast as a selection, or None."},
    {"selection_mode", py_selection_mode, METH_VARARGS, "A mode contracted with a selection."},
    /* xrtg */
    {"all_finite", py_all_finite, METH_VARARGS, "Are all values finite?"},
    /* a2yq */
    {"max_threads", py_max_threads, METH_NOARGS, "OpenMP's maximum number of threads (1 without OpenMP)."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_core", "The shared C core of XtX.", -1, methods,
    NULL, NULL, NULL, NULL
};

PyMODINIT_FUNC PyInit__core(void)
{
    import_array();
    if (load_blas() < 0) return NULL;
    return PyModule_Create(&module);
}
