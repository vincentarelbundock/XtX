"""A signal must reach Python between batches of many response columns."""
import signal
import sys
import numpy as np
import pandas as pd
from formulaic import model_matrix
import XtX


class Stop(Exception):
    pass


XtX.options(threads=int(sys.argv[1]))
df = pd.DataFrame({'f': pd.Categorical(range(50)), 'g': pd.Categorical(range(49,-1,-1))})
X = model_matrix('~ 0 + f:g', df, materializer=XtX.FormulaicMaterializer)
assert X.shape == (50,2500)
Y = np.ones((50,12000), order='F')
calls = []


def handler(*_):
    calls.append(1)
    if len(calls) == 2:
        signal.setitimer(signal.ITIMER_REAL, 0)
        raise Stop


previous = signal.signal(signal.SIGALRM, handler)
try:
    signal.setitimer(signal.ITIMER_REAL, .02, .02)
    X.T @ Y
    raise AssertionError('The product finished before two signal polls')
except Stop:
    pass
finally:
    signal.setitimer(signal.ITIMER_REAL, 0)
    signal.signal(signal.SIGALRM, previous)
# A subsequent call must still succeed across a batch boundary.
Y = Y[:, :129]
np.testing.assert_array_equal(X.T @ Y, np.asarray(X).T @ Y)
print('Passed multiresponse signal and recovery check. Worker count', sys.argv[1])
