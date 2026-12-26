# ui.python_classes

The classes of ui/widget_classes.rl as Python, for the pygame base
classes of python/rlc/pygame_ui/base.py.

```rlc
import ui.python_classes
```

It also imports [`ui.widget_classes`](../ui/widget_classes.md), [`ui.python_values`](../ui/python_values.md).

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/ui/python_classes.rl)

## Python

```rlc
cls Python
```

**Satisfies:** [`Language`](../ui/widget_classes.md#language).

### Functions on Python

```rlc
fun root_value(Python language) -> String
fun index_value(Python language, Int position) -> String
fun array_element(Python language, String array, String index) -> String
fun vector_element(Python language, String vector, String index) -> String
fun read_number(Python language, String value) -> String
gen class_text(Python language, String name, String base, String doc, String body)
fun class_separator(Python language) -> String
gen module_text(Python language, String declared, Child root, String theme)
gen label_body(
    Python language,
    String source,
    StringLiteral prefix,
    StringLiteral method,
    StringLiteral suffix
)
gen cell_body(Python language, Vector<Face> faces, Int first)
gen button_body(Python language, String title)
gen ring_body(Python language, Circle circle)
gen filled_body(Python language, Rectangle rectangle)
gen picture_body(
    Python language,
    StringLiteral file,
    Int width,
    Int height,
    Vector<String> names
)
gen enum_body(Python language, Vector<String> names)
gen container_body(Python language, Vector<Child> children)
gen tooltip_body(Python language, String name, Vector<Child> children)
gen titled_body(Python language, String title, Child child)
gen theme_text_body(Python language, String colors)
fun theme_body(Python language, Colors colors) -> String
gen paragraph_body(Python language, Int width)
gen boxed_body(Python language, Area area, Vector<Child> children)
gen result_body(
    Python language,
    String name,
    Vector<String> arguments,
    Vector<Child> children
)
gen styled_body(Python language, Sizes sizes, Vector<Child> children)
gen grid_body(Python language, Int columns, Int count, Child item)
gen list_body(Python language, Child item)
gen scatter_body(Python language, String x, String y, Child item)
gen wrap_body(Python language, Int width, Vector<Child> children)
gen asking_body(
    Python language,
    StringLiteral function,
    Bool whole_game,
    Bool viewer,
    Vector<Child> children
)
gen disc_body(
    Python language,
    Circle circle,
    StringLiteral function,
    Bool whole_game,
    Bool viewer,
    Vector<Child> children
)
gen polygon_body(
    Python language,
    Stroke stroke,
    StringLiteral function,
    Bool whole_game,
    Bool viewer,
    Vector<Child> children
)
gen placed_body(Python language, Bool stack, String position, Child item)
fun choice_value(Python language, Int position) -> String
gen spots_body(
    Python language,
    String action,
    Vector<Int> lows,
    Vector<Int> highs,
    Child item
)
gen spot_body(Python language, String position, Child content)
gen face_body(
    Python language,
    Child content,
    StringLiteral action,
    String field,
    ArgumentBounds bounds,
    Int value
)
```

```rlc
gen click_body(
    Python language,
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
gen selection_method(Python language, String name, String value)
fun selection_value(Python language, String name) -> String
fun function_call(Python language, String name, Vector<String> arguments) -> String
fun pixel_call(Python language, String name, Vector<String> arguments) -> String
fun pair(Python language, String x, String y) -> String
fun viewer_value(Python language) -> String
gen clicks_body(Python language, Vector<Int> buttons, Vector<String> clicks)
gen first_legal_body(Python language, Vector<Int> buttons, Vector<String> clicks)
gen animation_body(
    Python language,
    String action,
    StringLiteral function,
    Bool many,
    Child item
)
gen timed_body(Python language, Int milliseconds, Vector<Child> children)
gen travels_body(
    Python language,
    StringLiteral start,
    StringLiteral end,
    Vector<Child> children
)
gen rises_body(Python language, StringLiteral at, Int pixels, Vector<Child> children)
gen follows_body(Python language, StringLiteral function, Vector<Child> children)
gen expands_body(Python language, StringLiteral at, Circle circle)
```

## Functions

```rlc
fun<T> python_classes(T game) -> String
```

## Containers

```rlc
fun py_child(Child child) -> String
fun py_style_entry(StringLiteral name, String value, String text)
fun py_size(StringLiteral name, Size given, String text)
fun py_style(Sizes sizes) -> String
fun py_theme(Colors colors) -> String
fun py_theme_color(StringLiteral name, Color color, String text)
fun py_bool(Bool value) -> String
```

## The targets and the buttons of an action

```rlc
fun py_ranges(Vector<Int> lows, Vector<Int> highs) -> String
```

## Clicks

```rlc
fun py_buttons(Vector<Int> buttons) -> String
fun py_clicks(Int count) -> String
```
