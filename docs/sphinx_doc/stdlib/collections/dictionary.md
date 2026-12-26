# collections.dictionary

Values found by their key.

```rlc
import collections.dictionary
```

It also imports [`serialization.to_hash`](../serialization/to_hash.md), [`serialization.print`](../serialization/print.md), [`serialization.key_equal`](../serialization/key_equal.md), [`collections.vector`](../collections/vector.md).

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/collections/dictionary.rl)

## Entry

```rlc
cls<KeyType, ValueType> Entry:
    Bool occupied
    Int hash
    KeyType key
    ValueType value
```

An entry of the table of a `Dict`, which is only for the dictionary itself.

## Dict

```rlc
cls<KeyType, ValueType> Dict
```

A hash table, which finds the value of a key without looking at the others.
Keys are compared with `compute_equal_of` and hashed with `compute_hash_of`,
which work on any type.

### Methods of Dict

```rlc
fun init()
```

A dictionary starts empty.

```rlc
fun assign(Dict<KeyType, ValueType> other)
```

Copies the entries of `other`.

```rlc
fun insert(KeyType key, ValueType value) -> Bool
```

Gives `value` to `key`, in place of the value that it had. Always
returns true.

```rlc
fun get(KeyType key) -> ValueType
```

Returns a copy of the value of `key`, which must be in the dictionary:
see `contains`.

```rlc
fun contains(KeyType key) -> Bool
```

Whether `key` has a value.

```rlc
fun remove(KeyType key) -> Bool
```

Removes `key` and its value. Returns whether it was there.

```rlc
fun keys() -> Vector<KeyType>
```

Returns the keys, in no particular order.

```rlc
fun values() -> Vector<ValueType>
```

Returns the values, in the order that `keys` returns their keys.

```rlc
fun empty() -> Bool
```

Whether there are no keys.

```rlc
fun size() -> Int
```

The number of keys.

```rlc
fun clear()
```

Removes all the keys.

```rlc
fun drop()
```

Destroys the entries and releases their memory.
