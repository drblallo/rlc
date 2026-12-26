# algorithms.equal

Comparing values of any type.

```rlc
import algorithms.equal
```

It also imports [`collections.vector`](../collections/vector.md), [`string`](../string.md).

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/algorithms/equal.rl)

## Comparable

```rlc
trait<T> Comparable:
    fun custom_equal(T lhs, T rhs) -> Bool
```

A type that chooses when two of its values are equal. `equal` compares the
others through their fields.

**Satisfied by:** `Bool`, `Byte`, `Float`, `Int`, `StringLiteral`, [`Vector`](../collections/vector.md#vector).

## Functions

```rlc
fun custom_equal(Int lhs, Int rhs) -> Bool
fun custom_equal(Bool lhs, Bool rhs) -> Bool
fun custom_equal(Byte lhs, Byte rhs) -> Bool
fun custom_equal(Float lhs, Float rhs) -> Bool
fun custom_equal(StringLiteral lhs, StringLiteral rhs) -> Bool
```

Whether two values are the same.

```rlc
fun<T, Int X> custom_equal(T[X] lhs, T[X] rhs) -> Bool
fun<T> custom_equal(Vector<T> lhs, Vector<T> rhs) -> Bool
```

Whether the elements are equal, in the same order.

```rlc
fun<T> equal(T lhs, T rhs) -> Bool
```

Whether two values of any type are equal. Two alternatives are if they hold
the same type and equal values.
