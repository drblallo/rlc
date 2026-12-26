# ui.javascript_classes

The classes of ui/widget_classes.rl as JavaScript, for the canvas base
classes of stdlib/ui/canvas/base.mjs. The game is read through the wrapper
rlc --javascript writes.

```rlc
import ui.javascript_classes
```

It also imports [`ui.widget_classes`](../ui/widget_classes.md).

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/ui/javascript_classes.rl)

## JavaScript

```rlc
cls JavaScript
```

**Satisfies:** [`Language`](../ui/widget_classes.md#language).

### Functions on JavaScript

```rlc
fun root_value(JavaScript language) -> String
fun index_value(JavaScript language, Int position) -> String
fun array_element(JavaScript language, String array, String index) -> String
fun vector_element(JavaScript language, String vector, String index) -> String
fun read_number(JavaScript language, String value) -> String
gen class_text(JavaScript language, String name, String base, String doc, String body)
fun class_separator(JavaScript language) -> String
gen module_text(JavaScript language, String declared, Child root, String theme)
gen label_body(
    JavaScript language,
    String source,
    StringLiteral prefix,
    StringLiteral method,
    StringLiteral suffix
)
gen cell_body(JavaScript language, Vector<Face> faces, Int first)
gen button_body(JavaScript language, String title)
gen ring_body(JavaScript language, Circle circle)
gen filled_body(JavaScript language, Rectangle rectangle)
gen picture_body(
    JavaScript language,
    StringLiteral file,
    Int width,
    Int height,
    Vector<String> names
)
gen enum_body(JavaScript language, Vector<String> names)
gen container_body(JavaScript language, Vector<Child> children)
gen tooltip_body(JavaScript language, String name, Vector<Child> children)
gen titled_body(JavaScript language, String title, Child child)
gen theme_text_body(JavaScript language, String colors)
fun theme_body(JavaScript language, Colors colors) -> String
gen paragraph_body(JavaScript language, Int width)
gen boxed_body(JavaScript language, Area area, Vector<Child> children)
gen result_body(
    JavaScript language,
    String name,
    Vector<String> arguments,
    Vector<Child> children
)
gen styled_body(JavaScript language, Sizes sizes, Vector<Child> children)
gen grid_body(JavaScript language, Int columns, Int count, Child item)
gen list_body(JavaScript language, Child item)
gen scatter_body(JavaScript language, String x, String y, Child item)
gen wrap_body(JavaScript language, Int width, Vector<Child> children)
gen asking_body(
    JavaScript language,
    StringLiteral function,
    Bool whole_game,
    Bool viewer,
    Vector<Child> children
)
gen disc_body(
    JavaScript language,
    Circle circle,
    StringLiteral function,
    Bool whole_game,
    Bool viewer,
    Vector<Child> children
)
gen polygon_body(
    JavaScript language,
    Stroke stroke,
    StringLiteral function,
    Bool whole_game,
    Bool viewer,
    Vector<Child> children
)
gen placed_body(JavaScript language, Bool stack, String position, Child item)
fun choice_value(JavaScript language, Int position) -> String
gen spots_body(
    JavaScript language,
    String action,
    Vector<Int> lows,
    Vector<Int> highs,
    Child item
)
gen spot_body(JavaScript language, String position, Child content)
gen face_body(
    JavaScript language,
    Child content,
    StringLiteral action,
    String field,
    ArgumentBounds bounds,
    Int value
)
```

```rlc
gen click_body(
    JavaScript language,
    ResolvedClick click,
    Vector<String> arguments,
    Vector<Bool> optional
)
```

A Select click selects its argument. A click on a function of the game
has the action that it returns, and one on an action builds it. The runtime
applies the action when it is legal. Each is not legal while an argument
that reads a selection has nothing selected.

```rlc
gen selection_method(JavaScript language, String name, String value)
fun selection_value(JavaScript language, String name) -> String
fun function_call(JavaScript language, String name, Vector<String> arguments) -> String
fun pixel_call(JavaScript language, String name, Vector<String> arguments) -> String
fun pair(JavaScript language, String x, String y) -> String
fun viewer_value(JavaScript language) -> String
gen clicks_body(JavaScript language, Vector<Int> buttons, Vector<String> clicks)
gen first_legal_body(JavaScript language, Vector<Int> buttons, Vector<String> clicks)
gen animation_body(
    JavaScript language,
    String action,
    StringLiteral function,
    Bool many,
    Child item
)
gen timed_body(JavaScript language, Int milliseconds, Vector<Child> children)
gen travels_body(
    JavaScript language,
    StringLiteral start,
    StringLiteral end,
    Vector<Child> children
)
gen rises_body(
    JavaScript language,
    StringLiteral at,
    Int pixels,
    Vector<Child> children
)
gen follows_body(JavaScript language, StringLiteral function, Vector<Child> children)
gen expands_body(JavaScript language, StringLiteral at, Circle circle)
```

## Functions

```rlc
fun<T> javascript_classes(T game) -> String
```

## Values

```rlc
fun js_string(String text) -> String
fun js_string(StringLiteral text) -> String
```

```rlc
fun js_color(Color color) -> String
```

A color as CSS, or null for the theme.

```rlc
fun js_faces(Vector<Face> faces) -> String
fun js_strings(Vector<String> texts) -> String
fun js_numbers(Vector<Int> numbers) -> String
fun js_child(Child child) -> String
```

## Containers

```rlc
fun js_style_entry(StringLiteral name, String value, String text)
fun js_size(StringLiteral name, Size given, String text)
fun js_style(Sizes sizes) -> String
fun js_theme(Colors colors) -> String
fun js_theme_color(StringLiteral name, Color color, String text)
```

## The targets and the buttons of an action

```rlc
fun js_ranges(Vector<Int> lows, Vector<Int> highs) -> String
```

The \[low, high\] pairs of the values, with high excluded.

## Clicks

```rlc
fun js_clicks(Int count) -> String
```
