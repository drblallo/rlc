# ui.values

Values of the scene that every backend writes in its own language: the
text of strings, the names of colors and enums, the first face of a cell.

```rlc
import ui.values
```

It also imports [`string`](../string.md), [`bounded_arg`](../bounded_arg.md), [`collections.vector`](../collections/vector.md), [`ui.scene`](../ui/scene.md).

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/ui/values.rl)

## Bounded

```rlc
trait<T> Bounded:
    fun lowest(T value) -> Int
```

The smallest value of a type a cell shows, which shows its first face.

**Satisfied by:** [`BInt`](../bounded_arg.md#bint).

## EnumMembers

```rlc
trait<T> EnumMembers:
    fun max(T value) -> Int
    fun from_int(T value, Int index)
    fun as_string_literal(T value) -> StringLiteral
```

The functions the compiler declares for each enum.

**Satisfied by:** every [`Enum`](../enum_utils.md#enum).

## Functions

```rlc
fun quoted(String text) -> String
fun quoted(StringLiteral text) -> String
```

Text between double quotes, with quotes, backslashes and newlines escaped
as both Python and JavaScript read them.

```rlc
fun palette_name(Palette color) -> StringLiteral
```

The names of Palette, as pygame and the canvas know them.

```rlc
fun<Int min, Int max> lowest(BInt<min, max> value) -> Int
```

The value of the first face is `min`.

```rlc
fun<T> first_face(T value) -> Int
```

The number that the first face of a cell stands for, which is 0 for types
without bounds.

```rlc
fun<V> enum_names(V value) -> Vector<String>
```

The names of the members of the enum V, in order.

```rlc
fun is_internal(StringLiteral name) -> Bool
```

The frame of an action keeps where it resumes in a field the scene does
not show, as to_observation_tensor does.

```rlc
fun<R> has_field(R value, StringLiteral wanted) -> Bool
```

Whether a value has a field with a name.
