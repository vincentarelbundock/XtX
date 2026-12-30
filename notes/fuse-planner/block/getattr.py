import sys
from XtX._graph import _Node
def __getattr__(self, name):
    if name.startswith("_"): raise AttributeError(name)
    return getattr(self.graph.compute(self), name)
_Node.__getattr__ = __getattr__
_Node.__copy__ = lambda self: self.graph.compute(self).copy()
_Node.__deepcopy__ = lambda self, memo: self.graph.compute(self).copy()
_Node.__str__ = lambda self: str(self.graph.compute(self))
_Node.__format__ = lambda self, spec: format(self.graph.compute(self), spec)
_Node.__int__ = lambda self: int(self.graph.compute(self))
_Node.__round__ = lambda self, k=None: round(self.graph.compute(self), k)
exec(open(sys.argv[1]).read())
