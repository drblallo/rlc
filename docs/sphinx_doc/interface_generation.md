# How an interface is generated

RLC reads the rules of your interface and **writes a Python program that draws the
game**. This page shows that program and how it works.

You don't need this to make an interface. For that, read the
[guide](game-interfaces.md).

## The whole idea

![Your interface file becomes ui.py, your game becomes lib.so, and the window uses both](imgs/ui_overview.svg)

* `ui.py` knows how to draw, but not how the game is played.
* `lib.so` knows how the game is played, but not how to draw.
* The window uses both. `rlc-pygame` makes the two files and opens it.

We will follow the tic-tac-toe of the guide:

```rl
using Mark = Cell<[Face{}, Face{text: "X", color: red}, Face{text: "O", color: orange}]>
using Turn = Label<Text{prefix: "Player ", method: "current_player"}>

map to_scene:
    Game -> Field<"board">
    Game.board -> Column<Turn, Field<"slots">>
    Game.board.slots -> Grid2D
    Game.board.slots[Int][Int] -> Mark

map simulation_events:
    for<X, Y> Game.board.slots[Y][X] -> OnClick<GameMark, X, Y>
```

## A rule becomes a class

Take the rule for a square. You wrote:

```rl
Game.board.slots[Int][Int] -> Cell<[
    Face{},
    Face{text: "X", color: red},
    Face{text: "O", color: orange}
]>
```

RLC writes this in `ui.py`:

```python
class BoardSlotsCell(Cell):
    faces = [("", None), ("X", "red"), ("O", "orange")]
```

It is the same information, now in Python. The name says what it draws: a `Cell` for
the `slots` of the `board`.

The code that paints a square isn't here. It is in `Cell`, a class that comes with
RLC. All that RLC writes is what is special about your game.

## Classes go inside each other

Each part of the window is drawn by one class. A class can contain others:

![The window, with a colored border around what each class draws](imgs/ui_nested.svg)

In `ui.py`, the column lists what is inside it:

```python
class BoardColumn(Column):
    children = [
        ("label", BoardLabel, ""),
        ("slots", BoardSlotsGrid2D, "slots"),
    ]
```

The last word of each line is the field to pass on. The column gets the board, so
the grid gets `board.slots`. The label has no field, so it gets the whole board.

That is how all the pieces fit together: **each class takes its part of the game, and
gives a smaller part to the classes inside it.**

There is one class for the squares, used nine times.

## How RLC finds the classes

It starts from the whole game and goes inwards. At each step it asks: which rule is
for this?

| RLC looks at | It finds the rule | So it writes |
| --- | --- | --- |
| the game | `Field<"board">` | `Scene`, which shows only the board |
| the board | `Column<Turn, Field<"slots">>` | `BoardColumn` |
| the first thing in the column | `Turn` | `BoardLabel` |
| the slots | `Grid2D` | `BoardSlotsGrid2D`, and `BoardSlotsGrid` for its rows |
| one slot | `Mark` | `BoardSlotsCell` |

If you wrote no rule for something, RLC uses a standard one for its type, such as a
text for a number.

This happens before anyone plays. If a rule is wrong, RLC stops here and shows you
the line.

## The classes that come with RLC

Every class in `ui.py` extends a ready one, and adds only what is special about your
game:

![Node is at the top. Label, Cell and Layout extend it, and the classes of the game extend those](imgs/ui_hierarchy.svg)

| Class | What it adds |
| --- | --- |
| `Node` | what every widget has: a position in the window, and the functions below |
| `Label`, `Cell` | draw one value, with nothing inside. So do `Button`, `Picture` and `Ring` |
| `Layout` | has widgets inside. Measures them, leaves out those with nothing to show, and draws the rest |
| `Grid` | the same widget for each element of an array |
| `Container` | a fixed list of widgets, `children`. It creates one of each |
| `Column` | puts them one under the other. `Row` is a `Column` turned on its side |
| `Layers` | puts them over each other. `When`, `Computed` and `Style` start from it, because they mostly pass things on |
| `Root` | the whole window, with the colors of the game |

`List` and `Scatter` are like `Grid`, for lists that can grow.

A widget has four functions. A class redefines only those it needs:

| Function | What it does |
| --- | --- |
| `measure(value, ctx)` | returns the size it needs, or `None` if there is nothing to show |
| `place(rect)` | remembers where it goes, and places the widgets inside |
| `draw(surface, value, ctx)` | draws itself |
| `action(state, button)` | returns the move that a click makes |

To draw the window, RLC calls the first three on `Scene`, in this order. Each widget
calls them on those inside it. `measure` comes first because a column can't place its
widgets before it knows how large they are.

## What each widget receives

Three things travel from a widget to those inside it. This is the way down to the
square at the top right:

![The value gets smaller at each step, the indices get longer, and ctx stays the same](imgs/ui_passed.svg)

### `value`: what to draw

Each widget takes a part of its value and passes that on. A square gets one slot and
can't see the rest of the board. This is what a `Container` does, a little shortened:

```python
for child, field in self.children:
    child.draw(surface, getattr(value, field), ctx)
```

A widget gets its value again every time the window is drawn.

### `indices`: where it is

A widget gets its position once, when it is created. A grid adds a number for each
widget it creates:

```python
self.items = [make(indices + (i,)) for i in range(self.count)]
```

Here one grid adds the row and the next one adds the column, so the square gets
`(0, 2)`. Other widgets pass the position on as it is. It is used for clicks.

### `ctx`: everything else

There is one `Context` for the window. It holds what any widget may need:

| In `ctx` | What it is |
| --- | --- |
| `ctx.state` | the running game |
| `ctx.viewer` | who looks, to hide secrets |
| `ctx.theme`, `ctx.font` | colors, sizes and the font |
| `ctx.pictures` | the pictures already read from files |
| `ctx.targets` | the widgets that can be clicked, in the order they were drawn |
| `ctx.tooltips`, `ctx.animations` | what to show over the rest |
| `ctx.clock` | the time, for animations |

Two of these work in a special way:

* **Information also comes back through `ctx`.** While it is drawn, a widget that
  takes clicks is added to `ctx.targets`. That is how the window later finds what is
  under the mouse. The last one drawn is on top, so it is tried first.
* **`Style` changes `ctx` for what is inside it.** It passes on a copy with other
  sizes. The copy shares everything else, so clicks still work.

### `state`: the running game

`ctx.state` is not only the game. It also has what goes with it:

| In `state` | What it is |
| --- | --- |
| `state.state` | the game itself, which is the `value` of `Scene` |
| `state.module` | the functions and actions of the game, such as `GameMark` |
| `state.can_apply(move)`, `state.step(move)` | ask if a move is legal, and make it |
| `state.ui_selection` | what the player selected, by name |
| `state.viewer` | who looks, as a number that the functions of the game can take |
| `state.version` | goes up after each move or selection, to know when to compute the legal moves again |

This is how a widget can use more than its own value. `Computed` calls your function
through `state.module` and passes the result on as the `value` of what is inside it.
`Selected<"mine">` reads `state.ui_selection`.

## What happens on a click

The rule for clicks adds a function to the class of the square. It turns the position
of the square into a move:

```python
    def action(self, state, button):
        if button == 1:
            x = self.indices[1]
            ...
            y = self.indices[0]
            ...
            action = state.module.GameMark()
            action.x.value = x
            action.y.value = y
            return action
```

The first number in `self.indices` is the row, the second is the column. The lines left out
check that the numbers are in range.

Here player 2 clicks the square at the top, in the middle:

![A click becomes a position, then a move, and the game applies it](imgs/ui_click.svg)

1. The window finds the square under the mouse.
2. The square knows its row and column.
3. Its function `action` makes the move.
4. The window asks the game whether the move is legal. If it is, the game applies it.
   If it isn't, nothing happens.
5. The window draws the new game.

The window is drawn again many times a second, always from the current game. So
nothing has to be updated after a move.

## See it yourself

This writes the `ui.py` of your interface, to read it:

```bash
rlc tic_tac_toe_ui.rl $STDLIB/ui/pygame_entry.rl --interpret=emit_ui -o ui.py
```

`$STDLIB` is the folder `lib/rlc/stdlib` of your installation. With `canvas_entry.rl`
and `-o ui.mjs` you get the same classes in JavaScript, for the browser.

`--interpret=emit_ui` runs the function `emit_ui` inside the compiler. That function
is written in Rulebook and is what writes the classes. It has to run there because
the rules are gone once a program is compiled.

## For those who work on RLC

These are the files behind each step:

| Step | File |
| --- | --- |
| the widgets and rules you can write | [`ui.scene`](stdlib/ui/scene.md) |
| go through the game and find the rules | [`ui.widget_classes`](stdlib/ui/widget_classes.md) |
| check the clicks | [`ui.bindings`](stdlib/ui/bindings.md) |
| write the classes, in Python or JavaScript | [`ui.python_classes`](stdlib/ui/python_classes.md), [`ui.javascript_classes`](stdlib/ui/javascript_classes.md) |
| start it all, with `emit_ui` | [`ui.pygame_entry`](stdlib/ui/pygame_entry.md), [`ui.canvas_entry`](stdlib/ui/canvas_entry.md) |
| the ready classes, such as `Cell`, and the window | `python/rlc/pygame_ui/base.py`, `stdlib/ui/canvas/base.mjs` |

Where to make a change:

| You want to | Change |
| --- | --- |
| change how a widget is drawn | both `base.py` and `base.mjs` |
| add a widget for one game | the interface file of the game. See [Your own widget](interface-details.md#your-own-widget) |
| add a widget for all games | `ui.scene`, `ui.widget_classes`, both languages and both bases. If other widgets go inside it, also [`ui.inspect`](stdlib/ui/inspect.md) |
| add something that clicks can do | `ui.scene` and `ui.bindings` |
