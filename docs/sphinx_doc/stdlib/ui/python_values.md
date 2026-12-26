# ui.python_values

Values of the scene as Python source.

```rlc
import ui.python_values
```

It also imports `ui.values`.

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/ui/python_values.rl)

## Functions

```rlc
fun py_string(StringLiteral text) -> String
fun py_string(String text) -> String
```

```rlc
fun py_color(Color color) -> String
```

a color as Python: a name, an (r, g, b) tuple or None for the theme

```rlc
fun<Int Count> py_faces(Face[Count] faces) -> String
fun py_faces(Vector<Face> faces) -> String
```

the faces of a cell as a Python list of (text, color) pairs, on one line

```rlc
fun py_strings(Vector<String> texts) -> String
```

a list of Python strings
