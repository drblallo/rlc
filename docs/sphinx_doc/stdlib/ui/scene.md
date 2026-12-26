# ui.scene

Describes how the state of a game is shown, independently of the library
that draws it.

The scene of a game is a tree of kinds: types whose template arguments
configure what is drawn. Each type of the game is shown by the kind the
to_scene rules give it, so the scene of a game is itself a type, which
static_print(to_scene(Game)) shows. That leaves out the rules for one place
of the game, as Game.board -> Column\<...>, which are printed one by one with
static_print(type to_scene(Game.board)). A program changes how a type is
shown by adding rules:

```rl
using Mark = Cell<[Face{}, Face{text: "X", color: red}, Face{text: "O", color: blue}]>
using Turn = Label<Text{prefix: "player ", method: "current_player"}>

map to_scene:
    BInt<0, 3> -> Mark
    BInt<0, 3>[9] -> Grid<3>
    Board -> Column<Turn, Field<"slots">>
```

The most specific rule wins, so these replace the defaults for the
types they name. `ui.interface` turns the scene into
classes that draw it, in Python for pygame or in JavaScript for a browser: each frame the root receives the game, and every container
hands each child its part of it.

A widget takes other things between its angle brackets. Three traits say
which: a `cls<Drawable... Kinds> Column` takes what can be drawn, and anything
else is an error where the column is written. The maps say in the same way
what their rules give. Each trait has a module, with the classes that
implement it:

- `ui.drawable`: `Drawable`, what is drawn, with `map to_scene` and
  `map button_face`
- `ui.event`: `Event`, what the mouse does, with `map events` and
  `map simulation_events`
- `ui.ui_value`: `UIValue`, a number for an action or a function, with
  `map argument` and `map value_titles`

The colors and the sizes, with `map to_theme`, are in `ui.theme`. This module
imports all of them.

```rlc
import ui.scene
```

It also imports [`ui.theme`](../ui/theme.md), [`ui.drawable`](../ui/drawable.md), [`ui.event`](../ui/event.md), [`ui.ui_value`](../ui/ui_value.md).

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/ui/scene.rl)
