"""Add joint outputs and pure logical inputs to the established regression guard."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).with_name("guard")))
import workloads as w

setup_original = w.setup

def setup(n,p):
    env = setup_original(n,p)
    r = w.np.random.default_rng(144)
    names = [f'flag{j}' for j in range(p)]
    env['B'] = env['formula']('~ 0 + ' + ' + '.join(names),
                              {name:r.integers(0,2,n).astype(bool) for name in names})
    return env

w.setup = setup
w.cases.update(
    boolean='B.T@y,B.T@z,B.sum(),xt.gram_diagonal(B,weights=w)',
    selected='(D.T@D)[:, 2],(D.T@D)[2,1]',
    mixed_selected='(F.T@F)[:, 2],(F.T@F)[2,1]',
    derived_nan='D.T@(bad-D@b),D.sum(),xt.gram_diagonal(D,weights=w)',
    derived_extreme='D.T@(big-D@b),D.sum(),xt.gram_diagonal(D,weights=w)',
    trace='np.trace(D.T@D)',
)
w.run(w.cases)
