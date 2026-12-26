# serialization.to_hash

The hashes that dictionaries find keys with.

```rlc
import serialization.to_hash
```

It also imports [`collections.vector`](../collections/vector.md), [`string`](../string.md).

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/serialization/to_hash.rl)

## Hashable

```rlc
trait<T> Hashable:
    fun compute_hash(T to_hash) -> Int
```

A type that chooses its hash. Values that are the same key must have the
same one. The hash of the others is that of their fields.

**Satisfied by:** `Bool`, `Byte`, [`Dict`](../collections/dictionary.md#dict), `Float`, `Int`, [`String`](../string.md#string-1), [`Vector`](../collections/vector.md#vector).

## Functions

```rlc
fun compute_hash(Int value) -> Int
```

Returns a number that is never negative.

```rlc
fun compute_hash(Float value) -> Int
fun compute_hash(Bool value) -> Int
fun compute_hash(Byte value) -> Int
```

Considers six decimals.

```rlc
fun compute_hash(String str) -> Int
```

Considers every character.

```rlc
fun<T> compute_hash(Vector<T> vector) -> Int
fun<T, Int N> compute_hash(T[N] array) -> Int
```

Considers the elements and their order.

```rlc
fun<T> compute_hash_of(T value) -> Int
```

Returns the hash of a value of any type, which is never negative.
