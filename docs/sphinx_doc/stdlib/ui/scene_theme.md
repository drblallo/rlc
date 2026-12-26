# ui.scene_theme

The colors and the sizes of an interface. `ui.scene` imports this.

```rlc
import ui.scene_theme
```

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/ui/scene_theme.rl)

## Colors

### Palette

```rlc
enum Palette:
    none
    red
    green
    blue
    yellow
    orange
    purple
    black
    white
    gray
```

The colors with a name.

**Satisfies:** [`ByteVectorParsable`](../serialization/to_byte_vector.md#bytevectorparsable), [`ByteVectorSerializable`](../serialization/to_byte_vector.md#bytevectorserializable), [`Enum`](../enum_utils.md#enum), [`EnumMembers`](../ui/values.md#enummembers), [`Enumerable`](../enumeration.md#enumerable), [`StringParsable`](../string.md#stringparsable), [`StringSerializable`](../string.md#stringserializable).

### Rgb

```rlc
cls Rgb:
    Int r
    Int g
    Int b
```

A color by its red, green and blue, from 0 to 255.

### Color

```rlc
using Color = Palette | Rgb
```

A color, where `Palette::none` is that of the theme.

## Sizes

### Inherit

```rlc
enum Inherit:
    theme
```

A size, or the size of the theme.

**Satisfies:** [`ByteVectorParsable`](../serialization/to_byte_vector.md#bytevectorparsable), [`ByteVectorSerializable`](../serialization/to_byte_vector.md#bytevectorserializable), [`Enum`](../enum_utils.md#enum), [`EnumMembers`](../ui/values.md#enummembers), [`Enumerable`](../enumeration.md#enumerable), [`StringParsable`](../string.md#stringparsable), [`StringSerializable`](../string.md#stringserializable).

### Size

```rlc
using Size = Inherit | Int
```

A size, or `Inherit::theme` for that of the theme.

### Weight

```rlc
enum Weight:
    theme
    regular
    bold
```

The thickness of a text, or that of the theme.

**Satisfies:** [`ByteVectorParsable`](../serialization/to_byte_vector.md#bytevectorparsable), [`ByteVectorSerializable`](../serialization/to_byte_vector.md#bytevectorserializable), [`Enum`](../enum_utils.md#enum), [`EnumMembers`](../ui/values.md#enummembers), [`Enumerable`](../enumeration.md#enumerable), [`StringParsable`](../string.md#stringparsable), [`StringSerializable`](../string.md#stringserializable).

### Sizes

```rlc
cls Sizes:
    Size cell
    Size font
    Size gap
    StringLiteral face
    Weight weight
    Color color
```

Sizes and font for the widgets of a part of the scene. Backends that draw
pictures read the sizes as pixels, backends that draw characters ignore
them. What is left out is that of the theme, as in
Sizes{cell: 22, gap: 0}. face is a font file, read from where the pictures
are, as "fonts/map.ttf", or the names of fonts of the computer, as
"Georgia, serif", of which the first there is taken. color is that of the
texts.

## Themes

### SceneTheme

```rlc
trait<T> SceneTheme:
    fun is_scene_theme(T theme)
```

The colors and the sizes of a scene, which is a `Theme`.

**Satisfied by:** [`Theme`](#theme).

### Colors

```rlc
cls Colors:
    Color background
    Color text
    Color button
    Color active
    Color secondary
    Color hover
    Color selected
```

The colors of the whole interface: behind it, of its texts, of buttons and
cells, and of the marks of a widget that a click can act on, that a right
click can, under the mouse, and selected. What is left out is that of the
theme.

### Theme

```rlc
cls<Colors C> Theme
```

The colors of a game, as `to_theme` gives them.

**Satisfies:** [`SceneTheme`](#scenetheme).

### to_theme

```rlc
map to_theme -> SceneTheme:
    for<T> T -> Theme<Colors{}>
```

The theme of a game, by its type:

```rl
map to_theme:
    Game -> Theme<Colors{background: black, text: white}>
```
