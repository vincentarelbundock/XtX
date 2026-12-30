/* PROTOTYPE binding: plan(graph, outside, done) -> (stages, plans). Lists of ints and of (type, ndim, rows, cols). */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include "plan.h"
static int values(PyObject *list, xtx_value *v)
{
    for (Py_ssize_t i = 0; i < PyList_GET_SIZE(list); i++) {
        PyObject *t = PyList_GET_ITEM(list, i);
        v[i] = (xtx_value) {0};
        if (t == Py_None) continue;
        v[i].type = (int) PyLong_AsLong(PyTuple_GET_ITEM(t, 0));
        v[i].ndim = (int) PyLong_AsLong(PyTuple_GET_ITEM(t, 1));
        v[i].rows = PyLong_AsLongLong(PyTuple_GET_ITEM(t, 2));
        v[i].cols = PyLong_AsLongLong(PyTuple_GET_ITEM(t, 3));
    }
    return !PyErr_Occurred();
}
static PyObject *ints(const int *x, int n)
{
    PyObject *out = PyList_New(n);
    for (int i = 0; out && i < n; i++) PyList_SET_ITEM(out, i, PyLong_FromLong(x[i]));
    return out;
}
static PyObject *plan(PyObject *self, PyObject *args)
{
    PyObject *g, *outside, *done, *out = NULL;
    (void) self;
    if (!PyArg_ParseTuple(args, "O!O!O!", &PyList_Type, &g, &PyList_Type, &outside, &PyList_Type, &done)) return NULL;
    int m = (int) PyList_GET_SIZE(g), nx = (int) PyList_GET_SIZE(outside), n = (int) PyList_GET_SIZE(done);
    int *rec = malloc(((size_t) m + 2 * n + 1) * sizeof(int)), *stage = rec + m;
    xtx_value *v = malloc(((size_t) nx + n + 1) * sizeof(xtx_value));
    xtx_tile_plan *p = malloc(((size_t) n + 1) * sizeof(xtx_tile_plan));
    for (int i = 0; i < m; i++) rec[i] = (int) PyLong_AsLong(PyList_GET_ITEM(g, i));
    if (values(outside, v) && values(done, v + nx)) {
        int k = xtx_plan(n, m, rec, nx, v, v + nx, stage, stage + n, p);
        if (k < 0) PyErr_SetString(PyExc_ValueError, "Invalid graph");
        else {
            PyObject *plans = PyList_New(k);
            for (int i = 0; i < k; i++)
                PyList_SET_ITEM(plans, i, Py_BuildValue("(iiiiiiiiiNN)", p[i].gram, p[i].cross, p[i].sum, p[i].design,
                    p[i].coef, p[i].column, p[i].g, p[i].h, p[i].total, ints(p[i].program, 3 * p[i].nodes), ints(p[i].input, p[i].inputs)));
            out = Py_BuildValue("(NNN)", ints(stage, n), ints(stage + n, n), plans);
        }
    }
    free(rec); free(v); free(p);
    return out;
}
static PyMethodDef methods[] = {{"plan", plan, METH_VARARGS, ""}, {NULL, NULL, 0, NULL}};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_xtxplan", NULL, -1, methods, NULL, NULL, NULL, NULL};
PyMODINIT_FUNC PyInit__xtxplan(void) { return PyModule_Create(&module); }
