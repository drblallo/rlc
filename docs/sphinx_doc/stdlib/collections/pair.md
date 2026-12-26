# collections.pair

```rlc
import collections.pair
```

It also imports `collections.vector`.

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/collections/pair.rl)

## Pair

```rlc
cls<T1,T2> Pair:
    T1 first
    T2 second
```

A parameterized container with two fields, first and second

## Functions

```rlc
fun<T1, T2> zip(Vector<T1> x,  Vector<T2> y) -> Vector<Pair<T1, T2>>
```

Accepts two vectors x, y of types T1, T2 of any length and returns
a vector with length equal to the shortest of the lengths of the
two input vectors. output.get(i).first == x.get(i) and
output.get(i).second == y.get(i) for all i from 0 to output.length()
