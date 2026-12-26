# ui.values

The values that a type of the game can have, as an interface shows them and
gives them to actions.

```rlc
import ui.values
```

It also imports [`string`](../string.md), [`bounded_arg`](../bounded_arg.md), [`enumeration`](../enumeration.md), [`enum_utils`](../enum_utils.md), [`collections.vector`](../collections/vector.md).

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/ui/values.rl)

## ValueRange

```rlc
cls ValueRange:
    Bool bounded
    Int low
    Int high
    Vector<String> names
```

The numbers that stand for the values of a type: those of a `BInt`, the
positions of the members of an enum, 0 and 1 for a `Bool`. They go from
`low` to `high` excluded, and `names` has the names of the values, in order.
A type that is not `bounded` has too many values, and no names.

## Functions

```rlc
fun<V> enum_names(V value) -> Vector<String>
```

Returns the names of the members of an enum, in order, and none for other
types.

```rlc
fun<T> is_bounded_number(T value) -> Bool
```

Whether the type is a number that lists its values, as a `BInt`: an
`Enumerable` class with a single field, `Int value`.

```rlc
fun<T> number_in(T value) -> Int
```

Returns the number in a value of a type that `is_bounded_number` accepts.

```rlc
fun<T> value_range(T value) -> ValueRange
```

Returns the values that a type can have. Without `Enumerable` it has no
range.

```rlc
fun<T> number_fields(T element) -> Vector<String>
```

Returns the names of the fields of `element` that are numbers, as `Int` and
`BInt`.

```rlc
fun<T> is_pixel(T value) -> Bool
```

Whether `value` has the fields `x` and `y`, which are numbers.

```rlc
fun<R> has_field(R value, StringLiteral wanted) -> Bool
```

Whether a value has a field with a name.

```rlc
fun is_internal(StringLiteral name) -> Bool
```

Whether a field is the one where the frame of an action keeps where it
resumes, which is not shown.
