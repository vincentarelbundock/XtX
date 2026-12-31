"""Run under an address-space limit in a disposable Linux process."""
import resource, sys
import numpy as np
import pandas as pd
from _frames import design_matrix
from XtX import _qr
mode, extra = sys.argv[1:]
n,L = 6000,1000
d = pd.DataFrame(dict(x=1024.+np.arange(n)%17,f=pd.Categorical(np.arange(n)%L)))
D = design_matrix("~ f + f:x",d)
with open("/proc/self/status") as status:
    size = next(int(line.split()[1])*1024 for line in status if line.startswith("VmSize:"))
resource.setrlimit(resource.RLIMIT_AS,(size + int(extra)*1024*1024,resource.RLIM_INFINITY))
try:
    result = 'shift' if _qr._centering(D) else 'decline'
except MemoryError:
    result = 'MemoryError'
print(mode, extra, result, sep=',')
