# python

Calls from Rulebook to Python, for programs that Python loads.

```rlc
import python
```

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/python.rl)

## PyObject

```rlc
cls PyObject
```

A reference to an object of Python, which stays alive as long as this does.
It is empty until one is assigned to it. Calling an empty one, or passing it
to a call, prints an error and returns false.

### Methods of PyObject

```rlc
fun<Int X> call(StringLiteral name, PyObject[X] args) -> Bool
fun call(StringLiteral name, PyObject args) -> Bool
fun call(StringLiteral name) -> Bool
```

Calls the method `name` of the object. Its result is lost. Returns false
if there is no such method or if it raises an error.

```rlc
fun<Int X> call(PyObject[X] args) -> Bool
fun call(PyObject args) -> Bool
fun call() -> Bool
```

Calls the object, as a function. Its result is lost. Returns false if it
cannot be called or if it raises an error.

```rlc
fun drop()
```

Releases the object.

```rlc
fun assign(PyObject o)
```

Refers to the object of `o`, and releases the one before.

### Functions on PyObject

```rlc
ext fun pyref_decrease(PyObject self)
ext fun pyref_increase(PyObject self)
```

Changes how many references Python counts. `PyObject` already calls them.

```rlc
ext fun pyinvoke(PyObject obj, StringLiteral name, PyObject args, Int size) -> Bool
ext fun pyinvoke(PyObject obj, PyObject args, Int size) -> Bool
```

What `call` uses. `args` is the first of `size` arguments.

```rlc
ext fun pyprint(PyObject obj)
```

Prints an object, as Python does.

## Functions

```rlc
ext fun to_pyobject(Int value) -> PyObject
ext fun to_pyobject(Bool value) -> PyObject
ext fun to_pyobject(Float value) -> PyObject
ext fun to_pyobject(StringLiteral value) -> PyObject
```

Returns the value as an object of Python.

```rlc
ext fun to_pyobject(Int obj, StringLiteral str) -> PyObject
```

What the generic `to_pyobject` uses.

```rlc
fun<T> to_pyobject(T obj) -> PyObject
```

Returns `obj` as an object of its class in the Python wrapper. It is not a
copy, so it must not be used after `obj` is gone.
The wrapper must be a file called `wrapper.py`, otherwise what is returned is
empty.
