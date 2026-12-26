# How an interface is generated

You describe how a game is shown with a few rules. RLC turns them into
classes that draw the game and handle clicks. This page follows one game,
tic-tac-toe, through each step. To write an interface of your own, read
[](game-interfaces.md) first: this page explains what happens behind it.

![Tic-tac-toe in a window. The squares that can be clicked have a green border.](imgs/tic_tac_toe_ui.png)

## The steps

![The rules and the interface are built separately, and meet in the window.](imgs/ui_generation.svg)

1. **Describe.** `tic_tac_toe_ui.rl` says how each part of the game looks and
   what a click on it does.
2. **Generate.** The interpreter of `rlc` runs `emit_ui`, a function that
   walks the game from the outside in and writes `ui.py`. It has a class
   for each different widget.
3. **Compile.** The rules are compiled as for training, to `lib.so` and its
   Python wrapper.
4. **Run.** The window creates the widgets of `ui.py` once. For each frame it
   hands them the current game, and they draw it.

`rlc-pygame tic_tac_toe_ui.rl` does all four. The generated classes contain
nothing about the rules of the game. They read its fields, and ask the
compiled game whether a move is legal.

In a browser the steps are the same. `ui.mjs` takes the place of `ui.py`, and
the game is compiled to WebAssembly.

## 1. Describe: rules from types to widgets

These are the parts of tic-tac-toe that matter here:

```rl
cls Board:
    BInt<0, 3>[3][3] slots
    Bool playerTurn

@classes
act play() -> Game:
    frm board : Board
    frm score = 10
    ...
        act mark(BInt<0, 3> x, BInt<0, 3> y)
```

And this is its whole interface:

```rl
import tic_tac_toe
import ui.scene

using Mark = Cell<[Face{}, Face{text: "X", color: red}, Face{text: "O", color: blue}]>
using Turn = Label<Text{prefix: "player ", method: "current_player"}>

map to_scene:
    Game.board -> Column<Turn, Field<"slots">>
    Game.board.slots -> Grid2D
    Game.board.slots[Int][Int] -> Mark

map simulation_events:
    for<X, Y> Game.board.slots[Y][X] -> OnClick<GameMark, X, Y>
```

`Column`, `Label`, `Cell` and `Grid2D` are **kinds**. A kind is a type that
says what a widget looks like, and its template arguments are the settings.

There are two questions, each with its own `map`:

| Question | Map | In the example |
| --- | --- | --- |
| How is this shown? | `to_scene` | a square is a `Mark` |
| What does a click on it do? | `simulation_events` | on a square, `GameMark` with its position |

The left side of a rule is a part of the game, such as `Game.board.slots`, or
a type, such as `Board`, for all the places where it appears. The most
specific rule wins. What has no rule gets the default for its type: nothing
above mentions `score`, which is an `Int`, so it is a `Label` with its number.

Other maps give the buttons made from actions, the colors and the animations.
They work in the same way, and [](game-interfaces.md) describes them.

## 2. Generate: walk the game and write classes

`emit_ui` starts from `Game`. For each part of the game it does the same four
things:

1. It asks `to_scene` for the kind.
2. It collects the clicks. Those of `simulation_events` are handed down until a
   kind that can be clicked, such as `Cell` or `Button`, takes them. Layouts
   such as `Column` and `Grid` pass them on.
3. It does the same for each child, if the kind has any.
4. It writes a class for the widget. If an identical one exists already, it
   uses that.

For tic-tac-toe the walk finds this tree:

| Part of the game | Kind | Chosen by | Class in `ui.py` |
| --- | --- | --- | --- |
| `Game` | `Fields` | default | `GameFields` |
| ` └ board` | `Column` | rule | `BoardColumn` |
| `    ├ board` again, for the turn | `Label` | inside the `Column` | `BoardLabel` |
| `    └ slots` | `Grid2D` | rule | `BoardSlotsGrid2D` |
| `       └ slots[i0]`, a row | `Grid` | inside `Grid2D` | `BoardSlotsGrid` |
| `          └ slots[i0][i1]`, a square | `Cell` | rule | `BoardSlotsCell` |
| ` └ score` | `Label` | default | none: `Label` is enough |

`Fields` also puts the name of each field before it, with the classes
`BoardTitled` and `ScoreTitled`.

The walk is about types, not about a game being played. The nine squares are
one class, because they look and behave alike. No move has been made yet, and
the game does not have to be compiled.

### Why the interpreter

The rules exist only while the program is compiled: once it runs, nobody can
ask which kind shows a type. `rlc --interpret` runs a function of the program
inside the compiler, so `emit_ui` can ask, and its result is a text that is
written to a file. A mistake in a rule is reported at this point, with its line
in the source.

## 3. What a class looks like

This is what comes out for a square, together with the rule that each part
comes from:

```python
# Game.board.slots[i0][i1]: Cell
class BoardSlotsCell(Cell):
    faces = [("", None), ("X", "red"), ("O", "blue")]    # Mark

    buttons = (1,)                                       # OnClick, the left button

    def action(self, state, button):
        if button == 1:
            x = self.indices[1]                          # X
            if not 0 <= x < 3:                           # BInt<0, 3> x
                return None
            y = self.indices[0]                          # Y
            if not 0 <= y < 3:
                return None
            action = state.module.GameMark()             # GameMark
            action.x.value = x
            action.y.value = y
            return action
        return None
```

The comments on the right are only on this page. The class says what is special
about this widget. How a cell is measured and drawn is in its base, `Cell`,
which is written by hand in `rlc.pygame_ui.base`.

Containers list their children:

```python
class BoardColumn(Column):
    children = [
        ("label", BoardLabel, ""),
        ("slots", BoardSlotsGrid2D, "slots"),
    ]
```

Each child is a name, a class, and the field to read. This is how the pieces
compose: **a container reads a part of its value and hands it to the
child**. The column receives the board. It gives `board.slots` to the grid,
and the board itself to the label, whose field is empty. A widget draws what
it is given, without knowing which part of the game it is.

Collections do the same with elements, and also tell each child its position.
The square in the first row and third column is created with `indices = (0, 2)`:
row first, because `slots[Y][X]` is written in that order. A click there
reads `y = 0` and `x = 2` from it.

To see the whole file, run this from the root of the repository:

```bash
rlc tool/rlc/test/ui/tic_tac_toe_ui.rl stdlib/ui/pygame_entry.rl -i stdlib -i tool/rlc/test --interpret=emit_ui -o ui.py
```

## 4. Run: a frame and a click

For each frame, the window hands the current game to the root widget, which
passes its parts down the tree three times:

1. `measure`: each widget returns its size, children first.
2. `place`: each parent gives its children a rectangle.
3. `draw`: each widget draws its value. Those with clicks are remembered, and
   marked if the click is legal now.

A click then goes the other way, from the screen to the rules:

1. The window looks for the widgets under the mouse, the topmost first.
2. It calls `action` of the widget, which returns `GameMark(x: 2, y: 0)`.
3. It asks the game whether that action can be applied. If not, it tries the
   next widget below.
4. It applies the action. The next frame shows the new game.

Widgets keep no copy of the game, so there is nothing to update after a move.

## Which module does what

![Each module uses the one above it. Python and JavaScript separate only at the end.](imgs/ui_modules.svg)

| Module | What it does | Step |
| --- | --- | --- |
| [`ui.scene`](stdlib/ui/scene.md) | declares the kinds, the maps and their defaults. Games import only this one, unless they add kinds | 1 |
| [`ui.bindings`](stdlib/ui/bindings.md) | checks each click against the action it makes, and finds out where the arguments come from | 2 |
| [`ui.widget_classes`](stdlib/ui/widget_classes.md) | walks the game, and decides for each kind its base, its children and its name | 2 |
| [`ui.python_classes`](stdlib/ui/python_classes.md), [`ui.javascript_classes`](stdlib/ui/javascript_classes.md) | write what the walk found as text of one language | 2 |
| [`ui.pygame_entry`](stdlib/ui/pygame_entry.md), [`ui.canvas_entry`](stdlib/ui/canvas_entry.md) | declare `emit_ui`, which starts the walk with one language | 2 |
| `rlc.pygame_ui.base`, `ui/canvas/base.mjs` | the ready made widgets, the frames and the clicks | 4 |

[`ui.values`](stdlib/ui/values.md) and
[`ui.python_values`](stdlib/ui/python_values.md) are small helpers that write
texts and colors. [`ui.inspect`](stdlib/ui/inspect.md) is not part of the
generation: it does a walk of its own to list what can be clicked.

Everything down to `ui.widget_classes` is the same for both languages. A
language is a class, `Python` or `JavaScript`, with a function for each kind of
text, such as `cell_body` and `click_body`. `ui.widget_classes` calls them
without knowing which language it writes.

## Where to make a change

| To | Change |
| --- | --- |
| show something differently in one game | the rules in the interface file of the game |
| add a kind for one game | the interface file, as in [Your own widget](interface-details.md#your-own-widget) |
| add a kind for every game | see below |
| change how an existing kind is drawn | both bases, `base.py` and `base.mjs` |
| change what clicks can express | `ui.scene` and `ui.bindings` |

A kind for every game is spread over several files: its type in `ui.scene`,
its `widget_of` in `ui.widget_classes`, what is written for it in both
languages, and its base class in both bases. If it has children, `ui.inspect`
needs it too.
