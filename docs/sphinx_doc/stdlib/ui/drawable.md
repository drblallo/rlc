# ui.drawable

What an interface can draw: texts, pictures, buttons, and the widgets that
arrange others. `ui.scene` imports this.

```rlc
import ui.drawable
```

It also imports [`string`](../string.md), [`bounded_arg`](../bounded_arg.md), [`collections.vector`](../collections/vector.md), [`hidden`](../hidden.md), [`ui.theme`](../ui/theme.md), [`ui.event`](../ui/event.md), [`ui.ui_value`](../ui/ui_value.md).

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/ui/drawable.rl)

## Drawable

```rlc
trait<T> Drawable:
    fun is_drawable(T kind)
```

What is drawn. A kind declared by a program needs this to go inside the
others:

```rl
fun is_drawable(HealthBar kind):
    return
```

**Satisfied by:** [`ActionButtons`](#actionbuttons), [`ActionSpots`](#actionspots), [`ActionSpotsAt`](#actionspotsat), [`ActionTitle`](#actiontitle), [`Animation`](#animation), [`Boxed`](#boxed), [`Button`](#button), [`Caption`](#caption), [`Cell`](#cell), [`Column`](#column), [`Computed`](#computed), [`ComputedFor`](#computedfor), [`Delayed`](#delayed), [`Disc`](#disc), [`EnumLabel`](#enumlabel), [`EveryIndex`](#everyindex), [`Expands`](#expands), [`Field`](#field), [`Fields`](#fields), [`Filled`](#filled), [`Follows`](#follows), [`Framed`](#framed), [`Grid`](#grid), [`Grid2D`](#grid2d), [`Label`](#label), [`Lasts`](#lasts), [`Layers`](#layers), [`LegalButtons`](#legalbuttons), [`List`](#list), [`NamedFields`](#namedfields), [`OwnerOnly`](#owneronly), [`Paragraph`](#paragraph), [`Picture`](#picture), [`PictureOf`](#pictureof), [`Placed`](#placed), [`PlacedAt`](#placedat), [`Polygon`](#polygon), [`Ring`](#ring), [`Rises`](#rises), [`Row`](#row), [`Scatter`](#scatter), [`Stacked`](#stacked), [`Style`](#style), [`Titled`](#titled), [`Tooltip`](#tooltip), [`Travels`](#travels), [`Unmarked`](#unmarked), [`Unseen`](#unseen), [`When`](#when), [`WithEvents`](#withevents), [`Wrap`](#wrap).

## Clickable

```rlc
trait<T> Clickable:
    fun is_clickable(T kind)
```

A widget that takes the clicks on it, as a `Button`. The rules of
`simulation_events` give a click to the first one they find. `Row` and
`Label` leave it to what is inside or around them. A program can make any
other widget take clicks:

```rl
fun is_clickable(HealthBar kind):
    return
```

**Satisfied by:** [`Button`](#button), [`Cell`](#cell), [`Disc`](#disc), [`Filled`](#filled), [`Framed`](#framed), [`PictureOf`](#pictureof), [`Ring`](#ring).

## Showing one value

### Text

```rlc
cls Text:
    StringLiteral prefix
    StringLiteral method
    StringLiteral suffix
```

The text of a label: the shown value, or the result of calling its method
named method when it is not empty, between prefix and suffix.

### Label

```rlc
cls<Text T> Label
```

The value, written as text.

```rl
map to_scene:
    Game -> Column<
        Field<"turn", Label<Text{prefix: "Turn "}>>,
        Field<"units", Label<Text{method: "size", suffix: " units"}>>
    >
```

**Satisfies:** [`Drawable`](#drawable).

### Paragraph

```rlc
cls<Int Width> Paragraph
```

The shown text, continuing on another line after Width pixels.

```rl
map to_scene:
    Game -> Field<"story", Paragraph<220>>
```

**Satisfies:** [`Drawable`](#drawable).

### EnumLabel

```rlc
cls EnumLabel
```

The name of the member of an enum.

```rl
map to_scene:
    Game -> Field<"color", EnumLabel>
```

**Satisfies:** [`Drawable`](#drawable).

### Face

```rlc
cls Face:
    StringLiteral text
    Color color
```

What a cell shows for one value of what it shows.

### Cell

```rlc
cls<Int Count, Face[Count] Faces> Cell
```

A square showing one of the faces for each value of a bounded integer or an
enum: the first face for the smallest value. Count is deduced from the faces.

```rl
using Mark = Cell<[Face{}, Face{text: "X", color: red}, Face{text: "O"}]>

map to_scene:
    Game.board[Int][Int] -> Mark
```

**Satisfies:** [`Clickable`](#clickable), [`Drawable`](#drawable).

### Caption

```rlc
cls<StringLiteral Title> Caption
```

A fixed text.

```rl
map to_scene:
    Game -> Column<Caption<"My game">, Field<"board">>
```

**Satisfies:** [`Drawable`](#drawable).

### Unseen

```rlc
cls Unseen
```

Nothing, which takes no space and leaves no gap in a `Column` or a `Row`.

```rl
map to_scene:
    Unit.id -> Unseen
```

**Satisfies:** [`Drawable`](#drawable).

## Shapes and pictures

### Circle

```rlc
cls Circle:
    Int radius
    Int width
    Color color
```

A circle of a radius in pixels, drawn with a line width pixels wide, or
filled when width is 0.

### Ring

```rlc
cls<Circle C> Ring
```

A circle.

```rl
map to_scene:
    Game -> Row<Ring<Circle{radius: 20, width: 4, color: orange}>, Field<"turn">>
```

**Satisfies:** [`Clickable`](#clickable), [`Drawable`](#drawable).

### Rectangle

```rlc
cls Rectangle:
    Int width
    Int height
    Color color
```

A size in pixels. Without a color it has that of the cells of the theme.

### Filled

```rlc
cls<Rectangle R> Filled
```

A rectangle filled with its color, as a table under the other `Layers`.

```rl
map to_scene:
    Game -> Layers<
        Filled<Rectangle{width: 880, height: 600, color: green}>,
        Field<"board">
    >
```

**Satisfies:** [`Clickable`](#clickable), [`Drawable`](#drawable).

### Picture

```rlc
cls<StringLiteral File, Int Width, Int Height> Picture
```

The picture in File scaled to Width by Height pixels. The renderer is told
in which directory the files are. A file that is missing is drawn as a box
with its name.

```rl
map to_scene:
    Game -> Layers<Picture<"map.png", 880, 600>, Field<"board">>
```

**Satisfies:** [`Drawable`](#drawable).

### PictureOf

```rlc
cls<StringLiteral Pattern, Int Width, Int Height> PictureOf
```

The picture whose file has the shown value in place of {} in Pattern: a
number, a text, or the name of the member of an enum. This shows
cards/7.png when the card is 7.

```rl
map to_scene:
    Game -> Field<"card", PictureOf<"cards/{}.png", 120, 190>>
```

**Satisfies:** [`Clickable`](#clickable), [`Drawable`](#drawable).

## Parts of the value

### Field

```rlc
cls<StringLiteral Name, Drawable... Kinds> Field:
    Kinds children...
```

The field Name of the value, shown with the kind of its type, or with the
kind given after the name.

```rl
map to_scene:
    Game -> Column<
        Field<"board">,
        Field<"turn", Label<Text{prefix: "Turn "}>>
    >
```

**Satisfies:** [`Drawable`](#drawable).

### NamedFields

```rlc
cls<Int Count, StringLiteral[Count] Names> NamedFields
```

The fields Names of the value, in that order, each after its name and
shown with the kind of its type.

```rl
map to_scene:
    Game -> NamedFields<["turn", "score"]>
```

**Satisfies:** [`Drawable`](#drawable).

### Fields

```rlc
cls<Drawable... Kinds> Fields:
    Kinds children...
```

Every field of the value, each after its name and shown with the kind of
its type. A class without a rule is shown so. Kinds are the kinds of the
fields, in order.

```rl
map to_scene:
    # the four fields of a Player: name, health, coins, color
    Player -> Fields<Label<Text{}>, Label<Text{}>, Label<Text{}>, EnumLabel>
```

**Satisfies:** [`Drawable`](#drawable).

## Showing part of the time, and to one player

The function F of these kinds is one of the interface file, or of the
game, that takes the shown value or the whole game. It can take the viewer
after it, as an Int: the player who looks, -1 for someone who only sees
what everyone knows, or -2 for someone who sees everything. So can the
functions that give a pixel, after their other arguments.

### When

```rlc
cls<Function F, Drawable K, Drawable... Otherwise> When:
    K child
    Otherwise otherwise...
```

K while F returns true, and otherwise the kind after it, or nothing.

```rl
fun is_last(Game game) -> Bool:
    return game.turn == 10

map to_scene:
    Game -> When<is_last, Caption<"Last turn">, Field<"turn">>
```

**Satisfies:** [`Drawable`](#drawable).

### Computed

```rlc
cls<Function F, Drawable K> Computed:
    K child
```

K showing what F returns. There is nothing while the precondition of F does
not hold.

```rl
fun turns_left(Game game) -> Int:
    return 10 - game.turn

map to_scene:
    Game -> Computed<turns_left, Label<Text{suffix: " turns left"}>>
```

**Satisfies:** [`Drawable`](#drawable).

### ComputedFor

```rlc
cls<Function F, Drawable K, UIValue... Args> ComputedFor:
    K child
    Args args...
```

K showing what F returns for the game and Args, which are arguments of a
click, as `Selected`. F takes the game followed by Ints. There is nothing
while nothing is selected, or while the precondition of F does not hold.
This shows the health of the selected unit:

```rl
fun health_of(Game game, Int unit) -> Int:
    return game.units[unit].health

map to_scene:
    Game -> ComputedFor<health_of, Label<Text{prefix: "Health "}>, Selected<"unit">>
```

**Satisfies:** [`Drawable`](#drawable).

### Disc

```rlc
cls<Function F, Circle C, Drawable K> Disc:
    K child
```

The circle C with K at its center. Its radius in pixels is what F returns
instead of that of C. As a `Computed`, it is not shown while the precondition
of F does not hold. This is a larger circle for a unit with more health:

```rl
fun size_of(Unit unit) -> Int:
    return 10 + unit.health

map to_scene:
    Unit -> Disc<size_of, Circle{color: blue}, Field<"health">>
```

**Satisfies:** [`Clickable`](#clickable), [`Drawable`](#drawable).

### Stroke

```rlc
cls Stroke:
    Int width
    Color color
```

How a shape is drawn: with a line width pixels wide, or filled when it is 0.

### Polygon

```rlc
cls<Function F, Stroke S> Polygon
```

The shape whose corners F returns, drawn as S says. F returns a Vector or an
array of any class with Int or BInt fields x and y, in the order of the
border. They are pixels from the top left corner of what holds the shape,
which takes no space there, or from its place in a `PlacedAt`. As a `Computed`,
it is not shown while the precondition of F does not hold.

```rl
fun shore(Game game) -> Vector<Pixel>:
    let corners : Vector<Pixel>
    corners.append(pixel(30, 4))
    corners.append(pixel(56, 50))
    corners.append(pixel(4, 50))
    return corners

map to_scene:
    Game -> Layers<Field<"board">, Polygon<shore, Stroke{color: blue}>>
```

**Satisfies:** [`Drawable`](#drawable).

### OwnerOnly

```rlc
cls<Drawable K, Drawable... Otherwise> OwnerOnly:
    K child
    Otherwise otherwise...
```

K, only to the player in the field owner of the shown value, or to
everyone when that is -1. The others see the kind after K, or nothing. This
is how a HiddenInformation is shown.

```rl
map to_scene:
    HiddenInformation<Card> -> OwnerOnly<Field<"value">, Caption<"a card">>
```

**Satisfies:** [`Drawable`](#drawable).

## Layout

### Column

```rlc
cls<Drawable... Kinds> Column:
    Kinds children...
```

Children stacked vertically, each showing the whole value.

```rl
map to_scene:
    Game -> Column<Caption<"My game">, Field<"board">, Field<"score">>
```

**Satisfies:** [`Drawable`](#drawable).

### Row

```rlc
cls<Drawable... Kinds> Row:
    Kinds children...
```

Children side by side, each showing the whole value.

```rl
map to_scene:
    Game -> Row<Field<"board">, Field<"score">>
```

**Satisfies:** [`Drawable`](#drawable).

### Wrap

```rlc
cls<Int Width, Drawable... Kinds> Wrap:
    Kinds children...
```

Children side by side in lines of at most Width pixels, each showing the
whole value. The elements of a `List` and the buttons of `ActionButtons`, of
`LegalButtons` or of a `Row` of buttons continue on the next line. Other
children stay whole.

```rl
map to_scene:
    Game -> Wrap<300, LegalButtons<GameWait, GamePaint>>
```

**Satisfies:** [`Drawable`](#drawable).

### Layers

```rlc
cls<Drawable... Kinds> Layers:
    Kinds children...
```

Children drawn over each other at the same place, the first at the bottom.

```rl
map to_scene:
    Game -> Layers<Picture<"map.png", 880, 600>, Field<"score">>
```

**Satisfies:** [`Drawable`](#drawable).

### Grid

```rlc
cls<Int Columns, Drawable... Kinds> Grid:
    Kinds children...
```

The elements of an array in rows of Columns elements, each shown with
the kind of its type, or with the kind given after Columns.

```rl
map to_scene:
    # two rows of three
    Game.hand -> Grid<3, Label<Text{}>>
```

**Satisfies:** [`Drawable`](#drawable).

### Grid2D

```rlc
cls Grid2D
```

An array of rows. The rules of the squares, as Game.board\[Int\]\[Int\], tell how
they look and what they do.

```rl
map to_scene:
    Game.board -> Grid2D
    Game.board[Int][Int] -> Label<Text{}>
```

**Satisfies:** [`Drawable`](#drawable).

### List

```rlc
cls<Drawable... Kinds> List:
    Kinds children...
```

The elements of a vector or an array stacked vertically, each shown with
the kind of its type, or with the kind given.

```rl
map to_scene:
    Game -> Field<"units", List<Field<"health">>>
```

**Satisfies:** [`Drawable`](#drawable).

### Scatter

```rlc
cls<StringLiteral X, StringLiteral Y, Drawable... Kinds> Scatter:
    Kinds children...
```

The elements of a vector or an array, each drawn on the square of a grid
at the column and row its fields X and Y hold, so that over a `Grid` in
`Layers` they appear on the squares of the grid. As in `Grid`, a kind given
after Y replaces the kind of the type of the elements.

```rl
map to_scene:
    Game -> Layers<
        Field<"board", Grid2D>,
        Field<"units", Scatter<"x", "y", Field<"health">>>
    >
```

**Satisfies:** [`Drawable`](#drawable).

### Placed

```rlc
cls<Function X, Function Y, Drawable... Kinds> Placed:
    Kinds children...
```

The elements of a vector or an array, each centered at the pixel that the
functions X and Y give, from the game and the position of the element in
the collection. As a `Scatter` it takes no space, so that it lies over a
picture in `Layers`. Elements at the same pixel are put side by side, and an
element is not shown while the precondition of X or Y does not hold.

```rl
fun unit_x(Game game, Int unit) -> Int:
    return 20 + (game.units[unit].x * 40)

fun unit_y(Game game, Int unit) -> Int:
    return 20 + (game.units[unit].y * 40)

map to_scene:
    Game -> Layers<
        Picture<"map.png", 880, 600>,
        Field<"units", Placed<unit_x, unit_y, Field<"health">>>
    >
```

**Satisfies:** [`Drawable`](#drawable), [`Placement`](#placement).

### PlacedAt

```rlc
cls<Function F, Drawable... Kinds> PlacedAt:
    Kinds children...
```

`Placed` with a single function F, which returns any class with Int or BInt
fields x and y.

```rl
cls Pixel:
    Int x
    Int y

fun unit_at(Game game, Int unit) -> Pixel:
    let place : Pixel
    place.x = 20 + (game.units[unit].x * 40)
    place.y = 20 + (game.units[unit].y * 40)
    return place

map to_scene:
    Game -> Layers<
        Picture<"map.png", 880, 600>,
        Field<"units", PlacedAt<unit_at, Field<"health">>>
    >
```

**Satisfies:** [`Drawable`](#drawable), [`Placement`](#placement).

### Placement

```rlc
trait<T> Placement:
    fun is_placement(T kind)
```

What puts the elements of a collection at pixels: `Placed` and `PlacedAt`, also
inside of `Stacked` and `EveryIndex`, which take nothing else.

**Satisfied by:** [`EveryIndex`](#everyindex), [`Placed`](#placed), [`PlacedAt`](#placedat), [`Stacked`](#stacked).

### Stacked

```rlc
cls<Placement K> Stacked:
    K child
```

A `Placed` or a `PlacedAt` that draws the elements at the same pixel over each
other, instead of side by side. unit_at is that of `PlacedAt`.

```rl
map to_scene:
    Game.units -> Stacked<PlacedAt<unit_at, Field<"health">>>
```

**Satisfies:** [`Drawable`](#drawable), [`Placement`](#placement).

### EveryIndex

```rlc
cls<Placement K> EveryIndex:
    K child
```

A `Placed` or a `PlacedAt` in a list inside of a list, whose functions take the
position in each list, outermost first. Without it they only take the last.
Here each player has cards, and card_at takes the number of the player and
that of the card:

```rl
fun card_at(Game game, Int player, Int card) -> Pixel:
    let place : Pixel
    place.x = 20 + (card * 40)
    place.y = 20 + (player * 60)
    return place

map to_scene:
    Game.players[Int].cards -> EveryIndex<PlacedAt<card_at, Label<Text{}>>>
```

**Satisfies:** [`Drawable`](#drawable), [`Placement`](#placement).

### Functions

```rlc
fun<T, Int Columns, Int Rows> matrix_layout(
    T[Columns][Rows] matrix
) -> Grid<1, Grid<Columns>>
```

Returns the grid that shows a matrix.

## Decoration

### Titled

```rlc
cls<StringLiteral Title, Drawable K> Titled:
    K child
```

A text before the child.

```rl
map to_scene:
    Game -> Titled<"Turn ", Field<"turn">>
```

**Satisfies:** [`Drawable`](#drawable).

### Area

```rlc
cls Area:
    Int width
    Int height
    Int padding
    Int radius
    Color color
    Color border
    Bool centered
```

A rectangle around a child: padding pixels away from it, at least width by
height, with round corners of the given radius. Without a color it is only
the space, and without a border it has no line around. The child is at the
top left corner, or in the middle when centered.

### Boxed

```rlc
cls<Area A, Drawable K> Boxed:
    K child
```

A child in a rectangle.

```rl
map to_scene:
    Game -> Boxed<Area{padding: 10, radius: 8, color: yellow}, Field<"score">>
```

**Satisfies:** [`Drawable`](#drawable).

### Style

```rlc
cls<Sizes S, Drawable K> Style:
    K child
```

The child with other sizes, another font or another color of the texts.

```rl
map to_scene:
    Game -> Style<Sizes{font: 44, weight: bold}, Field<"score">>
```

**Satisfies:** [`Drawable`](#drawable).

### Framed

```rlc
cls<Drawable K> Framed:
    K child
```

The child on the background of a button, to click something else than a
`Button`.

```rl
map to_scene:
    Game -> WithEvents<Framed<Field<"score">>, OnClick<GameWait>>
```

**Satisfies:** [`Clickable`](#clickable), [`Drawable`](#drawable).

### Unmarked

```rlc
cls<Drawable K> Unmarked:
    K child
```

The child without the marks of what can be clicked now, for a scene where
that is nearly everything. What is selected and what is under the mouse are
still marked.

```rl
map to_scene:
    Game -> Unmarked<Field<"board">>
```

**Satisfies:** [`Drawable`](#drawable).

### Tooltip

```rlc
cls<StringLiteral Name, Drawable K> Tooltip:
    K child
```

The child beside the mouse and over everything else, while the mouse rests on
a widget that has OnHover\<Select\<Name>, ...>. It takes no space and no clicks.
This shows the health of the unit under the mouse:

```rl
fun health_of(Game game, Int unit) -> Int:
    return game.units[unit].health

map to_scene:
    Game -> Layers<
        Field<"units">,
        Tooltip<"looked", ComputedFor<health_of, Label<Text{}>, Selected<"looked">>>
    >
    Unit -> Field<"color", Cell<[Face{text: "R"}, Face{text: "B"}]>>

map simulation_events:
    for<I> Game.units[I] -> OnHover<Select<"looked">, I>
```

**Satisfies:** [`Drawable`](#drawable).

## Clicks

### Button

```rlc
cls<StringLiteral Title, Event... Handlers> Button:
    Handlers handlers...
```

A button with a title, and what it does.

```rl
map to_scene:
    Game -> Column<Field<"board">, Button<"I am done", OnClick<GameWait>>>
```

**Satisfies:** [`Clickable`](#clickable), [`Drawable`](#drawable), [`HasEvents`](../ui/emittable.md#hasevents).

### WithEvents

```rlc
cls<Drawable K, Event... Handlers> WithEvents:
    K child
    Handlers handlers...
```

A widget with its own events. The rules of `simulation_events` give events to
a part of the game, wherever it is shown, and this only to one widget.

```rl
map to_scene:
    Game -> WithEvents<Ring<Circle{radius: 20, color: red}>, OnClick<GameWait>>
```

**Satisfies:** [`Drawable`](#drawable), [`HasEvents`](../ui/emittable.md#hasevents).

## Buttons made from actions

### ActionButtons

```rlc
cls<Actions...> ActionButtons:
    Actions items...
```

A row of buttons for Actions, titled after them: the button of GameEndMove
is "End move". The rules of `argument` tell where the arguments of an action
come from. One of them can have no rule, which makes a button for each of its
values, as "Paint red" and "Paint blue" here:

```rl
map to_scene:
    Game -> Column<Field<"board">, ActionButtons<GameEndMove, GamePaint>>
```

**Satisfies:** [`Drawable`](#drawable).

### LegalButtons

```rlc
cls<Actions...> LegalButtons:
    Actions items...
```

The buttons of `ActionButtons` that are legal, without the others.

```rl
map to_scene:
    Game -> Column<Field<"board">, LegalButtons<GameEndMove, GamePaint>>
```

**Satisfies:** [`Drawable`](#drawable).

### ActionSpots

```rlc
cls<Action, Function X, Function Y, Drawable K> ActionSpots:
    Action action
    K child
```

A target for each legal Action, with every value of the arguments that no
rule of `argument` gives. Each is centered at the pixel that the
functions X and Y give from the game and the arguments of the action, as
Ints, and those at the same pixel are put side by side. K is what a target
looks like, and what marks it under the mouse. It shows the action, as the
kinds of `button_face` do.

```rl
fun square_x(Game game, Int x, Int y) -> Int:
    return 20 + (x * 40)

fun square_y(Game game, Int x, Int y) -> Int:
    return 20 + (y * 40)

map to_scene:
    Game -> Layers<
        Field<"board">,
        ActionSpots<GameMark, square_x, square_y, Ring<Circle{radius: 16, width: 4}>>
    >
```

**Satisfies:** [`Drawable`](#drawable).

### ActionSpotsAt

```rlc
cls<Action, Function F, Drawable K> ActionSpotsAt:
    Action action
    K child
```

`ActionSpots` with a single function F, which returns any class with Int or
BInt fields x and y, as the Pixel of `PlacedAt`.

```rl
fun square_at(Game game, Int x, Int y) -> Pixel:
    let place : Pixel
    place.x = 20 + (x * 40)
    place.y = 20 + (y * 40)
    return place

map to_scene:
    Game -> Layers<
        Field<"board">,
        ActionSpotsAt<GameMark, square_at, Ring<Circle{radius: 16, width: 4}>>
    >
```

**Satisfies:** [`Drawable`](#drawable).

### ActionTitle

```rlc
cls ActionTitle
```

The title of an action, as "End move" for GameEndMove. It shows an action, so
it goes in the rules of `button_face` and in `ActionSpots`.

```rl
map button_face:
    GameEndMove -> Row<Picture<"flag.png", 20, 20>, ActionTitle>
```

**Satisfies:** [`Drawable`](#drawable).

### button_face

```rlc
map button_face -> Drawable:
    for<T> T -> ActionTitle
```

What the button of an action shows instead of its title. The widget shows the
action, so that Field\<"card", ...> shows the argument the button stands
for.

```rl
map button_face:
    GameWait -> Caption<"Stay in the harbor">
    GamePlay -> Field<"card", PictureOf<"cards/{}.png", 120, 190>>
```

## Animations

### Animation

```rlc
cls<Action, Function F> Animation:
    Action action
```

Something that plays while the game goes on. When Action is about to be
applied, F receives the game, which has not changed yet, and the action, and
returns what to show: a value, or a vector or an array of them, which all
play at once. F can have a precondition, and plays nothing while it does not
hold.

Each value is shown with the kind of its type, over what comes before in the
Layers that hold the Animation, whose top left corner is where the pixels of
the value are counted from. The game never waits for it, and clicks go
through it. A shot that ends in an explosion is:

```rl
cls Pixel:
    Int x
    Int y

cls Shot:
    Pixel start
    Pixel end

fun shots(Game game, GameShoot action) -> Vector<Shot> { ... }

map to_scene:
    Game -> Layers<Table, Animation<GameShoot, shots>>
    Shot -> Layers<
        Lasts<400, Travels<"start", "end", Ring<Circle{radius: 4, color: yellow}>>>,
        Delayed<400, Lasts<250, Expands<"end", Circle{radius: 20, width: 3, color: orange}>>>
    >
```

**Satisfies:** [`Drawable`](#drawable).

### animated_value

```rlc
map animated_value:
    for<T> T -> T
    for<T> Vector<T> -> T
    for<T, Int N> T[N] -> T
    for<T, Int N> BoundedVector<T, N> -> T
```

What F returns, as the values to show.

### Lasts

```rlc
cls<Int Milliseconds, Drawable K> Lasts:
    K child
```

K for that many milliseconds from the start of the animation, during which
the progress of what is inside goes from 0 to 1000. An animation is over when
nothing in it lasts any more, and what is not in a `Lasts` is not shown. Shot is
the class in the example of `Animation`.

```rl
map to_scene:
    Shot -> Lasts<400, Travels<"start", "end", Ring<Circle{radius: 4, color: yellow}>>>
```

**Satisfies:** [`Drawable`](#drawable).

### Delayed

```rlc
cls<Int Milliseconds, Drawable K> Delayed:
    K child
```

K that many milliseconds later. This explodes after the shot has arrived:

```rl
map to_scene:
    Shot -> Layers<
        Lasts<400, Travels<"start", "end", Ring<Circle{radius: 4}>>>,
        Delayed<400, Lasts<250, Expands<"end", Circle{radius: 20, color: orange}>>>
    >
```

**Satisfies:** [`Drawable`](#drawable).

### Travels

```rlc
cls<StringLiteral Start, StringLiteral End, Drawable K> Travels:
    K child
```

K centered on the straight line between the pixels in two fields of the
value, of a class with Int fields x and y, and moving along it.

```rl
map to_scene:
    Shot -> Lasts<400, Travels<"start", "end", Picture<"arrow.png", 30, 30>>>
```

**Satisfies:** [`Drawable`](#drawable).

### Rises

```rlc
cls<StringLiteral At, Int Pixels, Drawable K> Rises:
    K child
```

K centered at the pixel in a field of the value, and moving up by Pixels, as a
number of points does.

```rl
map to_scene:
    Shot -> Lasts<800, Rises<"end", 30, Caption<"Hit!">>>
```

**Satisfies:** [`Drawable`](#drawable).

### Follows

```rlc
cls<Function F, Drawable K> Follows:
    K child
```

K centered at the pixel that F returns for the value and the progress, from 0
to 1000, which can follow any path. This one goes down faster and faster:

```rl
fun falls(Shot shot, Int progress) -> Pixel:
    let place = shot.start
    place.y = place.y + ((progress * progress) / 10000)
    return place

map to_scene:
    Shot -> Lasts<600, Follows<falls, Ring<Circle{radius: 6}>>>
```

**Satisfies:** [`Drawable`](#drawable).

### Expands

```rlc
cls<StringLiteral At, Circle C> Expands
```

A circle around the pixel in a field of the value, which grows from nothing
to the radius of C.

```rl
map to_scene:
    Shot -> Lasts<250, Expands<"end", Circle{radius: 20, width: 3, color: orange}>>
```

**Satisfies:** [`Drawable`](#drawable).

## Defaults

### to_scene

```rlc
map to_scene -> Drawable:
    for<T> T -> default_scene(T)
    for<T, Int N> T[N] -> Grid<N>
    for<T> Vector<T> -> List<>
    for<T, Int M> BoundedVector<T, M> -> List<>
    for<Int A, Int B> BInt<A, B> -> Field<"value">
    for<T> Hidden<T> -> Unseen
    for<T> HiddenInformation<T> -> OwnerOnly<Field<"value">>
    Int, Float, Bool, String -> Label<Text{}>
```

The kind that shows each type of the game. The most specific rule wins, so
those that a program adds replace these.

### scene_element

```rlc
map scene_element:
    for<T, Int N> T[N] -> T
    for<T, Int N> BoundedVector<T, N> -> T
    for<T> Vector<T> -> T
```

What the elements of a list are. A game with a list type of its own, which has
get and size, adds a rule for it.

### Functions

```rlc
fun default_scene(type T) -> type
```

The kind of a type no rule names: the name of the member for enums, the
fields otherwise.
