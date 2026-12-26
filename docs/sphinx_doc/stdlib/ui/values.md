# ui.values

Values of the scene that every backend writes in its own language: the
text of strings, the names of colors and enums, the first face of a cell.

```rlc
import ui.values
```

It also imports `string`, `bounded_arg`, `collections.vector`, `ui.scene`.

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/ui/values.rl)

## Bounded

```rlc
trait<T> Bounded:
    fun lowest(T value) -> Int
```

the smallest value of a type a cell shows, which shows its first face

## EnumMembers

```rlc
trait<T> EnumMembers:
    fun max(T value) -> Int
    fun from_int(T value, Int index)
    fun as_string_literal(T value) -> StringLiteral
```

the functions the compiler declares for each enum

## Functions

```rlc
fun quoted(String text) -> String
fun quoted(StringLiteral text) -> String
```

text between double quotes, with quotes, backslashes and newlines escaped
as both Python and JavaScript read them

```rlc
fun palette_name(Palette color) -> StringLiteral
```

the names of Palette, as pygame and the canvas know them

```rlc
fun<Int min, Int max> lowest(BInt<min, max> value) -> Int
fun<T> first_face(T value) -> Int
```

```rlc
fun<V> enum_names(V value) -> Vector<String>
```

the names of the members of the enum V, in order
