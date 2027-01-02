"""Near-saturated incomplete 17 by 13 design, with a heavily repeated cell."""
import numpy as np
import XtX

XtX.options(threads=1)
p = 17 * 13
cells = np.r_[np.arange(p-3), np.zeros(9, dtype=int)]
labels = np.zeros(cells.size,dtype=int)
labels[-1] = 1
a = np.eye(p)[cells]
w = np.ones(len(a))
w[[0,-2,-1]] = [2.**60,1.,-2.**60]
x = XtX.from_blocks([dict(names=list(map(str,range(p))),factors=[
    dict(codes=cells % 17,positions=list(range(17))),
    dict(codes=cells // 17,positions=list(range(13)))])],n=len(a))
np.testing.assert_array_equal(np.asarray(x),a)
target = np.r_[8., np.ones(p-4), np.zeros(3)]
np.testing.assert_array_equal(x.crossprod(weights=w), np.diag(target))
np.testing.assert_array_equal(XtX.gram_diagonal(x,weights=w),target)
np.testing.assert_array_equal(x.T@w,target)
g = XtX.design_groups(x,labels)
np.testing.assert_array_equal(x.crossprod(weights=w,by=g),
                              np.stack([np.diag(np.r_[2.**60,target[1:]]),np.diag(np.r_[-2.**60,np.zeros(p-1)])]))
print("227 rows, 221 columns, rank 218, exact checks passed")
