# ui.canvas_entry

The generator of the canvas interface (ui/javascript_classes.rl). Like
pygame_entry.rl, it is added to the command line next to the game.

```rlc
import ui.canvas_entry
```

It also imports [`ui.javascript_classes`](../ui/javascript_classes.md).

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/ui/canvas_entry.rl)

## Functions

```rlc
fun emit_ui() -> String
```

Returns the source of the interface, in JavaScript.
