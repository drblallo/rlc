# machine_learning

```rlc
import machine_learning
```

It also imports `action`, `collections.vector`, `string`.

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/machine_learning.rl)

## Hidden

```rlc
cls<T> Hidden:
    T value
```

A Hidden object rapresents a object that is not visibile to machine
learning algorithms. For example a machine learning algorithms learning
to play black jack should not have access to the deck of cards, so it can be wrapped into a hidden to achieve that effect

### Methods of Hidden

```rlc
fun assign(T content)
```

## HiddenInformation

```rlc
cls<T> HiddenInformation:
    T value
    Int owner
```

### Methods of HiddenInformation

```rlc
fun assign(T content)
fun is_visible_to_all() -> Bool
fun set_visible_by_all()
fun set_visible_by_player(Int player_id)
```

## Functions

```rlc
fun<T> write_in_observation_tensor(Hidden<T> obj, Int observer_id, Vector<Float> output, Int index)
```

since the underlying object is hidden, this function does nothing.

```rlc
fun<T> size_as_observation_tensor(Hidden<T> obj) -> Int
```

since the underlying object is hidden, always returns zero

```rlc
fun<T> append_to_vector(Hidden<T> to_add, Vector<Byte> output)
fun<T> parse_from_vector(Hidden<T> to_add, Vector<Byte> output, Int index) -> Bool
fun<T> append_to_string(Hidden<T> to_add, String output)
fun<T> parse_string(Hidden<T> to_add, String input, Int index) -> Bool
fun<T> write_in_observation_tensor(HiddenInformation<T> obj, Int observer_id, Vector<Float> output, Int index)
fun<T> size_as_observation_tensor(HiddenInformation<T> obj) -> Int
```
