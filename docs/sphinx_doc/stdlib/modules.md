| Module | Description |
| --- | --- |
| [`action`](action.md) | What is needed to play a game from the outside: listing its actions, telling which are legal, applying them, and reading them from texts and bytes |
| [`algorithms.equal`](algorithms/equal.md) | Comparing values of any type |
| [`algorithms.hash`](algorithms/hash.md) | The hashes that dictionaries find keys with |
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
| [`string`](string.md) | Strings, and how values are written as text and read back |
| [`ui.action_input`](ui/action_input.md) | Where the buttons made from actions get the arguments |
| [`ui.behaviour`](ui/behaviour.md) | Which widgets take the clicks on them |
| [`ui.bindings`](ui/bindings.md) | Resolve a scene branch to checked, backend-independent click descriptions |
| [`ui.button_face`](ui/button_face.md) | What the buttons made from actions show |
| [`ui.canvas_entry`](ui/canvas_entry.md) | The generator of the canvas interface (ui/javascript_classes.rl) |
| [`ui.collection_index`](ui/collection_index.md) | The positions of the elements of collections |
| [`ui.collection_item`](ui/collection_item.md) | What goes in a collection besides the widget of its elements |
| [`ui.drawable`](ui/drawable.md) | What an interface can draw: texts, pictures, buttons, and the widgets that arrange others |
| [`ui.event_handler`](ui/event_handler.md) | What the mouse does |
| [`ui.inspect`](ui/inspect.md) | Enumerate a scene's interactive nodes in tree order, once per collection element type |
| [`ui.javascript_classes`](ui/javascript_classes.md) | The classes of ui/widget_classes.rl as JavaScript, for the canvas base classes of stdlib/ui/canvas/base.mjs |
| [`ui.pygame_entry`](ui/pygame_entry.md) | The generator that rlc-pygame runs, which writes the interface of the game as Python classes for pygame (ui/python_classes.rl) |
| [`ui.python_classes`](ui/python_classes.md) | The classes of ui/widget_classes.rl as Python, for the pygame base classes of python/rlc/pygame_ui/base.py |
| [`ui.python_values`](ui/python_values.md) | Values of the scene as Python source |
| [`ui.scene`](ui/scene.md) | Describes how the state of a game is shown, independently of the library that draws it |
| [`ui.scene_theme`](ui/scene_theme.md) | The colors and the sizes of an interface |
| [`ui.selection`](ui/selection.md) | What a player selects |
| [`ui.ui_value`](ui/ui_value.md) | The numbers that an interface gives to the actions and to the functions of a game |
| [`ui.values`](ui/values.md) | Values of the scene that every backend writes in its own language: the text of strings, the names of colors and enums, the first face of a cell |
| [`ui.widget_classes`](ui/widget_classes.md) | Writes the interface of a game as classes, one for each distinct widget, in the language L of a backend: ui/python_classes.rl for pygame and ui/javascript_classes.rl for a browser canvas |
