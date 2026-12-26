# ui.inspect

Lists what can be clicked in the interface of a game, to test it without
drawing.

```rlc
import ui.inspect
```

It also imports [`ui.interface`](../ui/interface.md).

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/ui/inspect.rl)

## Functions

```rlc
fun<G> resolve_scene(G game) -> Vector<SceneTarget>
```

Returns the widgets that take clicks, each before those inside of it. A
collection is visited once, with an element that stands for all, so this
works also when it is empty. The arguments of the clicks are written as in
Python.
