# RUN: split-file %s %t
# RUN: rlc %t/source.rl -o %t/lib%sharedext -i %stdlib --shared %pyrlc_lib
# RUN: rlc %t/source.rl -o %t/wrapper.py -i %stdlib --python
# RUN: python %t/to_run.py

#--- source.rl
import python

fun replace(PyObject first, PyObject second):
    let held = first
    held = second
    held = held

fun give(PyObject target, Float value):
    target.call("take", to_pyobject(value))

#--- to_run.py
import sys
import wrapper

class Target:
    def take(self, value):
        # the arguments of the call, this name and the parameter of getrefcount
        self.references = sys.getrefcount(value)

first, second, target = Target(), Target(), Target()
before = sys.getrefcount(first), sys.getrefcount(second)
for i in range(100):
    wrapper.replace(first, second)
after = sys.getrefcount(first), sys.getrefcount(second)
assert before == after, (before, after)

import gc, tracemalloc
tracemalloc.start()
start = tracemalloc.get_traced_memory()[0]
for i in range(20000):
    wrapper.give(target, i + 0.5)
gc.collect()
grown = tracemalloc.get_traced_memory()[0] - start
assert grown < 100000, grown
