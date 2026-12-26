| Module | Description |
| --- | --- |
| [`action`](action.md) | What is needed to play a game from the outside: listing its actions, telling which are legal, applying them, and reading them from texts and bytes |
| [`algorithms.equal`](algorithms/equal.md) | Comparing values of any type |
| [`bounded_arg`](bounded_arg.md) | Integers with bounds |
| [`collections.dictionary`](collections/dictionary.md) | Values found by their key |
| [`collections.vector`](collections/vector.md) | Sequences of elements whose size can change |
| [`diagnostics`](diagnostics.md) | Errors that generators report about the program they read |
| [`enum_utils`](enum_utils.md) | What all the enums have in common, and loops over their members |
| [`enumeration`](enumeration.md) | Listing every value of a type, as all the moves that an action allows |
| [`hidden`](hidden.md) | Values that players and networks do not see |
| [`learn`](learn.md) | What Python and JavaScript need of a game, to train on it and to show it |
| [`machine_learning`](machine_learning.md) | The old name of what is now in `hidden` and `observation` |
| [`math.numeric`](math/numeric.md) | Functions on numbers |
| [`none`](none.md) | Results that can be missing |
| [`observation`](observation.md) | Turning values into the numbers that machine learning observes |
| [`python`](python.md) | Calls from Rulebook to Python, for programs that Python loads |
| [`range`](range.md) | Loops over numbers |
| [`rng`](rng.md) | Random numbers |
| [`serialization.print`](serialization/print.md) | Printing to the standard output |
| [`serialization.to_byte_vector`](serialization/to_byte_vector.md) | How values are written as bytes and read back |
| [`serialization.to_hash`](serialization/to_hash.md) | The hashes that dictionaries find keys with |
| [`string`](string.md) | Strings, and how values are written as text and read back |
| [`ui.bindings`](ui/bindings.md) | Resolve a scene branch to checked, backend-independent click descriptions |
| [`ui.canvas_entry`](ui/canvas_entry.md) | The generator of the canvas interface (ui/javascript_classes.rl) |
| [`ui.inspect`](ui/inspect.md) | Enumerate a scene's interactive nodes in tree order, once per collection element type |
| [`ui.javascript_classes`](ui/javascript_classes.md) | The classes of ui/widget_classes.rl as JavaScript, for the canvas base classes of stdlib/ui/canvas/base.mjs |
| [`ui.pygame_entry`](ui/pygame_entry.md) | The generator that rlc-pygame runs, which writes the interface of the game as Python classes for pygame (ui/python_classes.rl) |
| [`ui.python_classes`](ui/python_classes.md) | The classes of ui/widget_classes.rl as Python, for the pygame base classes of python/rlc/pygame_ui/base.py |
| [`ui.python_values`](ui/python_values.md) | Values of the scene as Python source |
| [`ui.scene`](ui/scene.md) | Describes how the state of a game is shown, independently of the library that draws it |
| [`ui.values`](ui/values.md) | Values of the scene that every backend writes in its own language: the text of strings, the names of colors and enums, the first face of a cell |
| [`ui.widget_classes`](ui/widget_classes.md) | Writes the interface of a game as classes, one for each distinct widget, in the language L of a backend: ui/python_classes.rl for pygame and ui/javascript_classes.rl for a browser canvas |
