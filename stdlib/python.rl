# Calls from Rulebook to Python, for programs that Python loads.

# A reference to an object of Python, which stays alive as long as this does.
# It is empty until one is assigned to it. Calling an empty one, or passing it
# to a call, prints an error and returns false.
cls PyObject:
    OwningPtr<Int> _ptr

    # Calls the method `name` of the object. Its result is lost. Returns false
    # if there is no such method or if it raises an error.
    fun<Int X> call(StringLiteral name, PyObject[X] args) -> Bool:
        return pyinvoke(self, name, args[0], X)

    fun call(StringLiteral name, PyObject args) -> Bool:
        return pyinvoke(self, name, args, 1)

    fun call(StringLiteral name) -> Bool:
        let x : PyObject
        return pyinvoke(self, name, x, 0)

    # Calls the object, as a function. Its result is lost. Returns false if it
    # cannot be called or if it raises an error.
    fun<Int X> call(PyObject[X] args) -> Bool:
        return pyinvoke(self, args[0], X)

    fun call(PyObject args) -> Bool:
        return pyinvoke(self, args, 1)

    fun call() -> Bool:
        let x : PyObject
        return pyinvoke(self, x, 0)

    # Releases the object.
    fun drop():
        pyref_decrease(self)

    # Refers to the object of `o`, and releases the one before.
    fun assign(PyObject o):
        # o can be this object, so it is held before the old one is released
        let held = o._ptr
        pyref_increase(o)
        pyref_decrease(self)
        self._ptr = held

# Changes how many references Python counts. `PyObject` already calls them.
ext fun pyref_decrease(PyObject self)
# Changes how many references Python counts. `PyObject` already calls them.
ext fun pyref_increase(PyObject self)

# Returns the value as an object of Python.
ext fun to_pyobject(Int value) -> PyObject 
ext fun to_pyobject(Bool value) -> PyObject 
ext fun to_pyobject(Float value) -> PyObject 
ext fun to_pyobject(StringLiteral value) -> PyObject

# What `call` uses. `args` is the first of `size` arguments.
ext fun pyinvoke(PyObject obj, StringLiteral name, PyObject args, Int size) -> Bool
ext fun pyinvoke(PyObject obj, PyObject args, Int size) -> Bool

# What the generic `to_pyobject` uses.
ext fun to_pyobject(Int obj, StringLiteral str) -> PyObject

# Prints an object, as Python does.
ext fun pyprint(PyObject obj)

# Returns `obj` as an object of its class in the Python wrapper. It is not a
# copy, so it must not be used after `obj` is gone.
# The wrapper must be a file called `wrapper.py`, otherwise what is returned is
# empty.
fun<T> to_pyobject(T obj) -> PyObject:
    let name = __builtin_mangled_name(obj)
    return to_pyobject(__builtin_as_ptr_do_not_use(obj), name) 
