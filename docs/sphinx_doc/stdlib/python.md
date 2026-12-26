# python

```rlc
import python
```

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/python.rl)

## PyObject

```rlc
cls PyObject
```

### Methods of PyObject

```rlc
fun<Int X> call(StringLiteral name, PyObject[X] args) -> Bool
fun call(StringLiteral name, PyObject args) -> Bool
fun call(StringLiteral name) -> Bool
fun<Int X> call(PyObject[X] args) -> Bool
fun call(PyObject args) -> Bool
fun drop()
fun assign(PyObject o)
```

## Functions

```rlc
ext fun pyref_decrease(PyObject self)
ext fun pyref_increase(PyObject self)
ext fun to_pyobject(Int value) -> PyObject
ext fun to_pyobject(Bool value) -> PyObject
ext fun to_pyobject(Float value) -> PyObject
ext fun pyinvoke(PyObject obj, StringLiteral name, PyObject args, Int size) -> Bool
ext fun pyinvoke(PyObject obj, PyObject args, Int size) -> Bool
ext fun to_pyobject(Int obj, StringLiteral str) -> PyObject
ext fun pyprint(PyObject obj)
fun<T> to_pyobject(T obj) -> PyObject
```
