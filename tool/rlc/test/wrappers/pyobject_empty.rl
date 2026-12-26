# RUN: split-file %s %t
# RUN: rlc %t/source.rl -o %t/lib%sharedext -i %stdlib --shared %pyrlc_lib
# RUN: rlc %t/source.rl -o %t/wrapper.py -i %stdlib --python
# RUN: python %t/to_run.py

#--- source.rl
import python

fun method_of_empty() -> Bool:
    let empty : PyObject
    return empty.call("take", to_pyobject(1))

fun call_empty() -> Bool:
    let empty : PyObject
    return empty.call()

fun give_empty(PyObject target) -> Bool:
    let empty : PyObject
    return target.call("take", empty)

fun print_empty():
    let empty : PyObject
    pyprint(empty)

fun give_literal(PyObject target) -> Bool:
    return target.call("take", to_pyobject("hello"))

fun give_large(PyObject target) -> Bool:
    return target.call("take", to_pyobject(-9000000000))

fun call_it(PyObject function) -> Bool:
    return function.call()

#--- to_run.py
import wrapper

class Target:
    value = None
    def take(self, value):
        self.value = value

target = Target()
assert not wrapper.method_of_empty()
assert not wrapper.call_empty()
assert not wrapper.give_empty(target)
assert target.value is None
wrapper.print_empty()

assert wrapper.give_literal(target)
assert target.value == "hello"
assert wrapper.give_large(target)
assert target.value == -9000000000

calls = []
def function():
    calls.append(1)
assert wrapper.call_it(function)
assert calls == [1]

def fails():
    raise ValueError("expected")
assert not wrapper.call_it(fails)
