# algorithms.equal

```rlc
import algorithms.equal
```

It also imports `collections.vector`, `string`.

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/algorithms/equal.rl)

## Comparable

```rlc
trait<T> Comparable:
    fun custom_equal(T lhs, T rhs) -> Bool
```

## Functions

```rlc
fun custom_equal(Int lhs, Int rhs) -> Bool
fun custom_equal(Bool lhs, Bool rhs) -> Bool
fun custom_equal(Byte lhs, Byte rhs) -> Bool
fun custom_equal(Float lhs, Float rhs) -> Bool
fun custom_equal(StringLiteral lhs, StringLiteral rhs) -> Bool
fun<T, Int X> custom_equal(T[X] lhs, T[X] rhs) -> Bool
fun<T> custom_equal(Vector<T> lhs, Vector<T> rhs) -> Bool
```

```rlc
fun<T> equal(T lhs, T rhs) -> Bool
```

Whether two values are the same, comparing their fields, or using
custom_equal for the types that implement Comparable. Two alternatives are
the same if they hold the same type and the same value.
