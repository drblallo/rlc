# machine_learning

Values that players and networks do not see.

```rlc
import machine_learning
```

It also imports [`action`](action.md), [`collections.vector`](collections/vector.md), [`string`](string.md).

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/machine_learning.rl)

## Hidden

```rlc
cls<T> Hidden:
    T value
```

A value that machine learning does not observe, whoever the player is. The
deck of a card game is one: no player knows its order.

**Satisfies:** [`ByteVectorParsable`](serialization/to_byte_vector.md#bytevectorparsable), [`ByteVectorSerializable`](serialization/to_byte_vector.md#bytevectorserializable), [`StringParsable`](string.md#stringparsable), [`StringSerializable`](string.md#stringserializable), [`Tensorable`](action.md#tensorable).

### Methods of Hidden

```rlc
fun assign(T content)
```

Changes the value.

### Functions on Hidden

```rlc
fun<T> write_in_observation_tensor(
    Hidden<T> obj,
    Int observer_id,
    Vector<Float> output,
    Int index
)
```

Writes nothing.

```rlc
fun<T> size_as_observation_tensor(Hidden<T> obj) -> Int
```

What is hidden takes no room.

```rlc
fun<T> append_to_vector(Hidden<T> to_add, Vector<Byte> output)
```

Writes the value. It is hidden only from observations.

```rlc
fun<T> parse_from_vector(Hidden<T> to_add, Vector<Byte> output, Int index) -> Bool
```

Reads the value.

```rlc
fun<T> append_to_string(Hidden<T> to_add, String output)
```

Writes the value. It is hidden only from observations.

```rlc
fun<T> parse_string(Hidden<T> to_add, String input, Int index) -> Bool
```

Reads the value.

## HiddenInformation

```rlc
cls<T> HiddenInformation:
    T value
    Int owner
```

A value that only the player `owner` observes, as the cards in a hand, or
that everyone does if `owner` is -1.

**Satisfies:** [`Tensorable`](action.md#tensorable).

### Methods of HiddenInformation

```rlc
fun assign(T content)
```

Changes the value.

```rlc
fun is_visible_to_all() -> Bool
```

Whether every player observes the value.

```rlc
fun set_visible_by_all()
```

Shows the value to every player.

```rlc
fun set_visible_by_player(Int player_id)
```

Shows the value only to a player.

### Functions on HiddenInformation

```rlc
fun<T> write_in_observation_tensor(
    HiddenInformation<T> obj,
    Int observer_id,
    Vector<Float> output,
    Int index
)
```

Writes the value for the players that see it, and zeros for the others.

```rlc
fun<T> size_as_observation_tensor(HiddenInformation<T> obj) -> Int
```

The room of the value, whether it is visible or not.
