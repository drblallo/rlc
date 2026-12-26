# ui.pygame_entry

The generator that rlc-pygame runs, which writes the interface of the game
as Python classes for pygame (ui/python_classes.rl). Like learn.rl, it is
added to the command line next to the game, which declares Game.

```rlc
import ui.pygame_entry
```

It also imports [`ui.python_classes`](../ui/python_classes.md).

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/ui/pygame_entry.rl)

## Functions

```rlc
fun emit_ui() -> String
```

Returns the source of the interface, in Python.
