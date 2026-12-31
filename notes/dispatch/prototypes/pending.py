"""First-read experiment. Put notes/dispatch and .dispatch on PYTHONPATH."""
import os
import threading
import weakref
from functools import partial
from operator import matmul

import numpy as np
from scipy.special import expit

from g3 import Deferred
from XtX._fuse import fuse
from XtX._remote_dialects import DialectConnection, driver_error


_queues = weakref.WeakValueDictionary()
_lock = threading.RLock()


def queue_for(connection):
    c = connection.con if isinstance(connection, DialectConnection) else connection
    key = os.getpid(), id(c)
    with _lock:
        q = _queues.get(key)
        if q is None:
            _queues[key] = q = Queue(c)
        return q


class Queue:
    """Only live results keep this connection's queue alive."""

    def __init__(self, con):
        self.con = con
        self.lock = threading.RLock()
        self.batch = {}
        self.running = False

    def add(self, result):
        key = id(result)

        def discard(_):
            with self.lock:
                self.batch.pop(key, None)

        with self.lock:
            self.batch[key] = weakref.ref(result, discard)

    def flush(self, target):
        with self.lock:
            if target._queue is None:
                return
            if self.running:
                raise RuntimeError("recursive read on the same connection")
            self.running = True
            try:
                live = [v for ref in list(self.batch.values()) if (v := ref()) is not None]
                # fuse handles merged SQL failures. Capture individual outcomes so an
                # error on a different request cannot hide a successfully read value.
                # Keep the whole batch waiting if a KeyboardInterrupt breaks the call.
                outcomes = fuse([v._run for v in live])
                for v, (result, error) in zip(live, outcomes, strict=True):
                    v._result, v._error = result, error
                    v.compute = v._queue = None
                    del self.batch[id(v)]
            finally:
                self.running = False


class Waiting(Deferred):
    def __init__(self, design, shape, call, fn, *args, **kw):
        super().__init__(partial(fn, *args, **kw), shape)
        self._pid, self._call, self._error = os.getpid(), call, None
        self._queue = queue_for(design._con)
        self._queue.add(self)

    def _run(self):
        try:
            value = np.asarray(self.compute())
            if value.shape != self.shape:
                raise ValueError(f"expected shape {self.shape}, got {value.shape}")
            return value, None
        except Exception as err:
            cause = driver_error(err)
            if isinstance(cause, InterruptedError) or 'interrupt' in type(cause).__name__.lower():
                raise KeyboardInterrupt(self._call) from err
            return None, f"{self._call}: {type(cause).__name__}: {cause}"

    def value(self):
        q = self._queue
        if q is not None:
            if os.getpid() != self._pid:
                raise RuntimeError(f"{self._call}: parent process owns this unread request")
            q.flush(self)
        if self._error is not None:
            raise RuntimeError(self._error)
        return self._result

    def __len__(self):
        if not self.ndim:
            raise TypeError("len() of unsized object")
        return self.shape[0]

    def __reduce__(self):
        # Include the array itself in the pickle memo to preserve aliases.
        return np.asarray, (self.value(),)

    def __repr__(self):
        return repr(self.value())

    def __str__(self):
        return str(self.value())

    def __getattribute__(self, key):
        # np.asarray(x) can expose a writable alias, including its shape.
        if key in ("shape", "ndim", "size", "dtype"):
            result = vars(self).get("_result")
            if result is not None:
                return getattr(result, key)
        return super().__getattribute__(key)

    def __setattr__(self, key, value):
        if not key.startswith("_") and key != "compute" and "_result" in vars(self):
            setattr(self.value(), key, value)
        else:
            super().__setattr__(key, value)


def logistic_step(X, y, b, late):
    """Actual eager calls or the same bound operators held until solve."""
    mu = expit(X @ b)
    w = mu * (1 - mu)
    if late:
        G = Waiting(X, (X.p, X.p), "X.T @ (w[:, None] * X)", matmul, X.T, w[:, None] * X)
        r = Waiting(X, (X.p,), "X.T @ (y - mu)", matmul, X.T, y - mu)
    else:
        G, r = X.T @ (w[:, None] * X), X.T @ (y - mu)
    return b + np.linalg.solve(G, r)
