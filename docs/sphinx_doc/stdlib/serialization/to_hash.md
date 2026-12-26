# serialization.to_hash

```rlc
import serialization.to_hash
```

It also imports `collections.vector`, `string`.

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/serialization/to_hash.rl)

## Hashable

```rlc
trait<T> Hashable:
    fun compute_hash(T to_hash) -> Int
```

## Functions

```rlc
fun compute_hash(Int value) -> Int
fun compute_hash(Float value) -> Int
fun compute_hash(Bool value) -> Int
fun compute_hash(Byte value) -> Int
```

Specialized implementations for basic types

```rlc
fun compute_hash(String str) -> Int
```

Add String hashing - assuming a String type exists
Using FNV-1a hash algorithm which is fast and has good distribution

```rlc
fun<T> compute_hash(Vector<T> vector) -> Int
fun<T, Int N> compute_hash(T[N] array) -> Int
```

Implementations for collections

```rlc
fun<T> compute_hash_of(T value) -> Int
```

The public interface
