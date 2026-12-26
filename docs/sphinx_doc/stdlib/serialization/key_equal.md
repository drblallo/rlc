# serialization.key_equal

```rlc
import serialization.key_equal
```

It also imports `collections.vector`.

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/serialization/key_equal.rl)

## KeyEquivalent

```rlc
trait<T> KeyEquivalent:
    fun compute_equal(T first, T second) -> Bool
```

## Functions

```rlc
fun compute_equal(Int value1, Int value2) -> Bool
fun compute_equal(Float value1, Float value2) -> Bool
fun compute_equal(Bool value1, Bool value2) -> Bool
fun compute_equal(Byte value1, Byte value2) -> Bool
fun<T> compute_equal(Vector<T> vector1, Vector<T> vector2) -> Bool
fun<T, Int N> compute_equal(T[N] array1, T[N] array2) -> Bool
fun<T> compute_equal_of(T value1, T value2) -> Bool
```
