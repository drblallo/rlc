# collections.vector

```rlc
import collections.vector
```

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/collections/vector.rl)

## Vector

```rlc
cls<T> Vector
```

Stores elements contiguously, as the vector of C++. Operations that
reallocate storage invalidate references to its elements. Retrieve an
element again after changing the vector.

### Methods of Vector

```rlc
fun init()
fun drop()
fun assign(Vector<T> other)
```

```rlc
fun resize(Int new_size)
```

changes the size of the vector
to be equal to `new_size`
if the original size is larger
than the new size, the extra
elements are destroyed

if the original size is smaller
than the new size, extra elements
are constructed

```rlc
fun back() -> ref T
```

returns a reference to the
last element of the vector

```rlc
fun get(Int index) -> ref T
```

returns a reference to the element
with the provided index

```rlc
fun set(Int index, T value)
```

assigns `value` to the element
of the vector at the provided
index

```rlc
fun append(T value)
```

appends `value` to the
end of the vector

```rlc
fun reserve_more(Int quantity)
```

allocates enough memory to append `quantity`
more elements without reallocating

```rlc
fun append_all(Vector<T> other)
```

appends every element of `other`, which
can be this vector, to the end of the vector

```rlc
fun empty() -> Bool
```

returns true if the
size of the vector is equal
to zero

```rlc
fun clear()
```

erases all the elements
of the vector

```rlc
fun pop() -> T
```

removes the last element
of the vector and returns
it by copy

```rlc
fun drop_back(Int quantity)
```

removes `quantity` elements
from the back of the vector

```rlc
fun erase(Int index)
```

erase the element with the provided
`index`

```rlc
fun size() -> Int
```

## BoundedVector

```rlc
cls<T, Int max_size> BoundedVector
```

A bounded vector is a wrapper
around a vector that prevents
the size of the vector to ever
exced `max_size`
this class is usefull when used
for machine learning techniques,
since it allows the machine learning
to know the maximal possible size
of this vector when converted to
a tensor

### Methods of BoundedVector

```rlc
fun assign(BoundedVector<T, max_size> other)
```

```rlc
fun resize(Int new_size)
```

identical to Vector::resize,
except `new_size` is clamped
to be at most `max_size`

```rlc
fun max_size() -> Int
```

returns the maximal possible
size of this vector

```rlc
fun back() -> ref T
```

same as vector::back

```rlc
fun get(Int index) -> ref T
```

same as vector::get

```rlc
fun set(Int index, T value)
```

same as vector::set

```rlc
fun append(T value)
```

append `value` to the end
of the vector, but only if
doing so would not excede
max vector maximal size

```rlc
fun empty() -> Bool
```

same as vector::empty

```rlc
fun clear()
```

same as vector::clear

```rlc
fun pop() -> T
```

same as vector::pop

```rlc
fun drop_back(Int quantity)
```

same as vector::drop_back

```rlc
fun erase(Int index)
```

same as vector::erase

```rlc
fun size() -> Int
```

same as vector::size

## Functions

```rlc
fun<T, Int N> to_vector(T[N] values) -> Vector<T>
```

returns a vector holding a copy of each element of `values`, as in
to_vector(\[1, 2, 3\])
