# serialization.key_equal

When two keys of a dictionary are the same.

```rlc
import serialization.key_equal
```

It also imports [`collections.vector`](../collections/vector.md).

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/serialization/key_equal.rl)

## KeyEquivalent

```rlc
trait<T> KeyEquivalent:
    fun compute_equal(T first, T second) -> Bool
```

A type that chooses when two of its values are the same key. The others are
compared through their fields.

**Satisfied by:** `Bool`, `Byte`, `Float`, `Int`, [`Vector`](../collections/vector.md#vector).

## Functions

```rlc
fun compute_equal(Int value1, Int value2) -> Bool
fun compute_equal(Float value1, Float value2) -> Bool
fun compute_equal(Bool value1, Bool value2) -> Bool
fun compute_equal(Byte value1, Byte value2) -> Bool
```

Whether two values are the same.

```rlc
fun<T> compute_equal(Vector<T> vector1, Vector<T> vector2) -> Bool
fun<T, Int N> compute_equal(T[N] array1, T[N] array2) -> Bool
```

Whether the elements are the same, in the same order.

```rlc
fun<T> compute_equal_of(T value1, T value2) -> Bool
```

Whether two values of any type are the same key.
