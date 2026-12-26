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

RLC runs this function on the whole game:

```text
write_class(part, clicks):
    widget = the rule for part in to_scene, or the standard one for its type
    clicks = clicks + the rules for part in simulation_events

    if widget can be clicked:
        the class gets an action() made from clicks
        clicks = nothing

    for each inner part that widget shows:
        write_class(inner part, clicks)

    write the class of widget to ui.py, unless the same class is already there
```

For tic-tac-toe, the calls are:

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

## How the window is drawn

When the window opens, the widgets are created once:

```text
create(class, indices):
    widget = new class
    widget.indices = indices

    if class is a Container:
        for each child class:
            create(child class, indices)

    if class is a Grid:
        for i in 0 .. count - 1:
            create(item class, indices + [i])
```

A square is inside two grids, so its `indices` are `[row, column]`.

Then this runs for every frame:

```text
draw_frame(state, ctx):
    game = state.state
    size = scene.measure(game, ctx)
    scene.place(rectangle of that size)
    ctx.targets = []
    scene.draw(surface, game, ctx)
```

`draw` calls itself on the inner widgets, and so does `measure`. Shortened, it is:

```text
Container.draw(surface, value, ctx):
    for each child, field:
        draw_child(child, value.field, ctx)

Grid.draw(surface, value, ctx):
    for i in 0 .. count - 1:
        draw_child(items[i], value[i], ctx)

Cell.draw(surface, value, ctx):
    text, color = faces[value]
    fill the square with color, write text

draw_child(child, value, ctx):
    child.draw(surface, value, ctx)
    if child can be clicked:
        add child to ctx.targets
        if its move is legal now:
            draw a green border
```

These are the values when the square at the top right is drawn. Each row is called by
the one above it:

![The value, the indices and ctx in each widget, from Scene to BoardSlotsCell](imgs/ui_passed.svg)

| Name | What it is | Who sets it |
| --- | --- | --- |
| `value` | the part of the game to draw | the caller, in every frame |
| `indices` | the position in the grids | `create`, only once |
| `ctx` | what all widgets share | the window. All widgets get the same one |

### What is in `ctx`

| Field | What it is |
| --- | --- |
| `ctx.state` | the running game, see below |
| `ctx.viewer` | who looks, to hide secrets |
| `ctx.theme`, `ctx.font` | colors, sizes and the font |
| `ctx.pictures` | the pictures already read from files |
| `ctx.targets` | the widgets that can be clicked, filled by `draw_child` |
| `ctx.tooltips`, `ctx.animations` | the tooltips and animations of this frame |
| `ctx.clock` | the time, for animations |

`Style` is the only widget that changes the sizes and the font. It gives a changed
copy to its children:

```text
Style.draw(surface, value, ctx):
    copy = ctx with other sizes, and the same state, targets and viewer
    for each child, field:
        draw_child(child, value.field, copy)
```

### What is in `state`

| Field | What it is |
| --- | --- |
| `state.state` | the game |
| `state.module` | the functions and actions of the game, such as `GameMark` |
| `state.can_apply(move)` | whether a move is legal |
| `state.step(move)` | makes a move |
| `state.ui_selection` | what the player selected, by name |
| `state.viewer` | who looks, as a number for the functions of the game |
| `state.version` | a counter of moves and selections. When it changes, the legal moves are computed again |

`Computed` uses it to call your function:

```text
Computed.draw(surface, value, ctx):
    result = ctx.state.module.your_function(value or the whole game)
    for each child, field:
        draw_child(child, result.field, ctx)
```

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

```text
click(position, button):
    for widget in ctx.targets, the last drawn first:
        if position is inside widget:
            move = widget.action(state, button)
            if state.can_apply(move):
                state.step(move)
                return
```

A click that selects something runs the same loop. It changes `state.ui_selection`
instead of calling `state.step`.

The next frame draws the changed game.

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
