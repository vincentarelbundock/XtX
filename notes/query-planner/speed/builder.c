/* Isolated compact operation builder and Python adapter. The ordinary
   value references and callbacks stay in their original host nodes. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <limits.h>
#include <stdint.h>

typedef struct { int *words; size_t cap, used; } graph;

static int reserve(graph *g, size_t n)
{
    if (n > INT_MAX - g->used) return 0;
    if (g->cap < g->used + n) {
        size_t cap = 2 * (g->used + n);
        if (cap > SIZE_MAX / sizeof(int)) return 0;
        int *p = realloc(g->words, cap * sizeof(int));
        if (!p) return 0;
        g->words = p;
        g->cap = cap;
    }
    return 1;
}

static int operation(graph *g, int kind, int scan, int n, const int *ids)
{
    if (n < 0 || !reserve(g, (size_t)n + 3)) return 0;
    int *p = g->words + g->used;
    p[0] = kind;
    p[1] = scan;
    p[2] = n;
    for (int i = 0; i < n; i++) p[3 + i] = ids[i];
    g->used += n + 3;
    return 1;
}

static void release(PyObject *token)
{
    graph *g = PyCapsule_GetPointer(token, "graph");
    free(g->words);
    free(g);
}

static PyObject *empty(PyObject *self, PyObject *arg)
{
    graph *g = calloc(1, sizeof(graph));
    if (!g) return PyErr_NoMemory();
    PyObject *token = PyCapsule_New(g, "graph", release);
    if (!token) free(g);
    return token;
}

static PyObject *binary(PyObject *self, PyObject *const *args, Py_ssize_t n)
{
    if (n != 5) return PyErr_Format(PyExc_TypeError, "expected graph, kind, scan, a, b");
    graph *g = PyCapsule_GetPointer(args[0], "graph");
    if (!g) return NULL;
    int fields[4];
    for (int i = 0; i < 4; i++) {
        long x = PyLong_AsLong(args[i+1]);
        if (PyErr_Occurred()) return NULL;
        if (x < INT_MIN || x > INT_MAX) return PyErr_Format(PyExc_OverflowError, "id");
        fields[i] = (int)x;
    }
    if (!operation(g, fields[0], fields[1], 2, fields + 2)) return PyErr_NoMemory();
    Py_RETURN_NONE;
}

/* Existing binding's one-time transfer of flat Python integers. */
static PyObject *pack(PyObject *self, PyObject *arg)
{
    if (!PyList_CheckExact(arg)) return PyErr_Format(PyExc_TypeError, "expected list");
    Py_ssize_t n = PyList_GET_SIZE(arg);
    PyObject *token = empty(self, NULL);
    if (!token) return NULL;
    graph *g = PyCapsule_GetPointer(token, "graph");
    if (!reserve(g, n)) { Py_DECREF(token); return PyErr_NoMemory(); }
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *v = PyList_GET_ITEM(arg, i);
        if (!PyLong_CheckExact(v)) {
            Py_DECREF(token);
            return PyErr_Format(PyExc_TypeError, "expected integer");
        }
        long x = PyLong_AsLong(v);
        if (x == -1 && PyErr_Occurred()) { Py_DECREF(token); return NULL; }
        g->words[i] = x < INT_MIN || x > INT_MAX ? INT_MAX : (int)x;
    }
    g->used = n;
    return token;
}

static PyObject *export_words(PyObject *self, PyObject *arg)
{
    graph *g = PyCapsule_GetPointer(arg, "graph");
    if (!g) return NULL;
    return PyBytes_FromStringAndSize((const char *)g->words, g->used * sizeof(int));
}

static PyMethodDef methods[] = {
    {"empty", empty, METH_NOARGS, NULL}, {"binary", (PyCFunction)binary, METH_FASTCALL, NULL},
    {"pack", pack, METH_O, NULL}, {"export_words", export_words, METH_O, NULL}, {NULL}
};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "builder", NULL, -1, methods};
PyMODINIT_FUNC PyInit_builder(void) { return PyModule_Create(&module); }
