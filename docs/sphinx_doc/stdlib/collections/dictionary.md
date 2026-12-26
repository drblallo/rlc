# collections.dictionary

```rlc
import collections.dictionary
```

It also imports `serialization.to_hash`, `serialization.print`, `serialization.key_equal`, `collections.vector`.

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/collections/dictionary.rl)

## Entry

```rlc
cls<KeyType, ValueType> Entry:
    Bool occupied
    Int hash
    KeyType key
    ValueType value
```

## Dict

```rlc
cls<KeyType, ValueType> Dict
```

every entry of \_entries is constructed, including those that are not
occupied, so all of them can be assigned and destroyed

### Methods of Dict

```rlc
fun init()
fun assign(Dict<KeyType, ValueType> other)
fun insert(KeyType key, ValueType value) -> Bool
fun get(KeyType key) -> ValueType
fun contains(KeyType key) -> Bool
fun remove(KeyType key) -> Bool
fun keys() -> Vector<KeyType>
fun values() -> Vector<ValueType>
```

```rlc
fun empty() -> Bool
```

returns true if the
size of the dictionary is equal
to zero

```rlc
fun size() -> Int
```

returns the number of keys

```rlc
fun clear()
```

erases all the elements
of the dictionary

```rlc
fun drop()
```
