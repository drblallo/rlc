# collections.pair

Two values together, and vectors of them.

```rlc
import collections.pair
```

It also imports [`collections.vector`](../collections/vector.md).

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/collections/pair.rl)

## Pair

```rlc
cls<T1,T2> Pair:
    T1 first
    T2 second
```

Two values, which can have different types.

## Functions

```rlc
fun<T1, T2> zip(Vector<T1> x,  Vector<T2> y) -> Vector<Pair<T1, T2>>
```

Returns the pairs of elements of `x` and `y` that are at the same position.
What the longer vector has in excess is left out.
