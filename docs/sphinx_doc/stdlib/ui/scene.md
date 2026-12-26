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
types they name. A backend, ui.python_classes for pygame or
ui.javascript_classes for a browser canvas, turns the scene into classes
that draw it: each frame the root receives the game, and every container
hands each child its part of it.

A widget takes other things between its angle brackets. Traits say which: a
`cls<Drawable... Kinds> Column` takes what can be drawn, and anything else is
an error where the column is written. The maps say in the same way what their
rules give. Each trait has a module, with the classes that implement it:

- `ui.drawable`: `Drawable`, what is drawn, and `map to_scene`
- `ui.collection_item`: `CollectionItem`, what a `Grid` or a `List` takes
- `ui.event_handler`: `EventHandler`, what the mouse does, and `map events`
- `ui.ui_value`: `UIValue`, a number for an action or a function
- `ui.collection_index`: `CollectionIndex`, the position of an element
- `ui.action_input`: `ActionInput`, where a button gets an argument, and
  `map input`
- `ui.button_face`: `ButtonFace`, what a button shows, and `map button_face`
- `ui.behaviour`: `Behaviour`, whether a widget takes clicks
- `ui.selection`: `Selection`, what a player selects
- `ui.scene_theme`: `SceneTheme`, colors and sizes, and `map to_theme`.

This module imports all of them.

```rlc
import ui.scene
```

It also imports [`ui.scene_theme`](../ui/scene_theme.md), [`ui.drawable`](../ui/drawable.md), [`ui.collection_item`](../ui/collection_item.md), [`ui.collection_index`](../ui/collection_index.md), [`ui.event_handler`](../ui/event_handler.md), [`ui.selection`](../ui/selection.md), [`ui.ui_value`](../ui/ui_value.md), [`ui.action_input`](../ui/action_input.md), [`ui.button_face`](../ui/button_face.md), [`ui.behaviour`](../ui/behaviour.md).

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/ui/scene.rl)
