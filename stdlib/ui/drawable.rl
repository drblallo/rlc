# What an interface can draw: texts, pictures, buttons, and the widgets that
# arrange others. `ui.scene` imports this.

import string
import bounded_arg
import collections.vector
import hidden
import ui.theme
import ui.event
import ui.ui_value

# What is drawn. A kind declared by a program needs this to go inside the
# others:
#
#     fun is_drawable(HealthBar kind):
#         return
trait<T> Drawable:
    fun is_drawable(T kind)

# A widget that takes the clicks on it, as a `Button`. The rules of
# `simulation_events` give a click to the first one they find. `Row` and
# `Label` leave it to what is inside or around them. A program can make any
# other widget take clicks:
#
#     fun is_clickable(HealthBar kind):
#         return
trait<T> Clickable:
    fun is_clickable(T kind)

# ---- showing one value

# The text of a label: the shown value, or the result of calling its method
# named method when it is not empty, between prefix and suffix.
cls Text:
    StringLiteral prefix
    StringLiteral method
    StringLiteral suffix

# The value, written as text.
#
#     map to_scene:
#         Game -> Column<
#             Field<"turn", Label<Text{prefix: "Turn "}>>,
#             Field<"units", Label<Text{method: "size", suffix: " units"}>>
#         >
cls<Text T> Label:
    Bool unused

fun<Text T> is_drawable(Label<T> kind):
    return

# The shown text, continuing on another line after Width pixels.
#
#     map to_scene:
#         Game -> Field<"story", Paragraph<220>>
cls<Int Width> Paragraph:
    Bool unused

fun<Int Width> is_drawable(Paragraph<Width> kind):
    return

# The name of the member of an enum.
#
#     map to_scene:
#         Game -> Field<"color", EnumLabel>
cls EnumLabel:
    Bool unused

fun is_drawable(EnumLabel kind):
    return

# what a cell shows for one value of what it shows
cls Face:
    StringLiteral text
    Color color

# A square showing one of the faces for each value of a bounded integer or an
# enum: the first face for the smallest value. Count is deduced from the faces.
#
#     using Mark = Cell<[Face{}, Face{text: "X", color: red}, Face{text: "O"}]>
#
#     map to_scene:
#         Game.board[Int][Int] -> Mark
cls<Int Count, Face[Count] Faces> Cell:
    Bool unused

fun<Int Count, Face[Count] Faces> is_drawable(Cell<Count, Faces> kind):
    return

fun<Int Count, Face[Count] Faces> is_clickable(Cell<Count, Faces> kind):
    return

# A fixed text.
#
#     map to_scene:
#         Game -> Column<Caption<"My game">, Field<"board">>
cls<StringLiteral Title> Caption:
    Bool unused

fun<StringLiteral Title> is_drawable(Caption<Title> kind):
    return

# Nothing, which takes no space and leaves no gap in a `Column` or a `Row`.
#
#     map to_scene:
#         Unit.id -> Unseen
cls Unseen:
    Bool unused

fun is_drawable(Unseen kind):
    return

# ---- shapes and pictures

# A circle of a radius in pixels, drawn with a line width pixels wide, or
# filled when width is 0.
cls Circle:
    Int radius
    Int width
    Color color

# A circle.
#
#     map to_scene:
#         Game -> Row<Ring<Circle{radius: 20, width: 4, color: orange}>, Field<"turn">>
cls<Circle C> Ring:
    Bool unused

fun<Circle C> is_drawable(Ring<C> kind):
    return

fun<Circle C> is_clickable(Ring<C> kind):
    return

# A size in pixels. Without a color it has that of the cells of the theme.
cls Rectangle:
    Int width
    Int height
    Color color

# A rectangle filled with its color, as a table under the other `Layers`.
#
#     map to_scene:
#         Game -> Layers<
#             Filled<Rectangle{width: 880, height: 600, color: green}>,
#             Field<"board">
#         >
cls<Rectangle R> Filled:
    Bool unused

fun<Rectangle R> is_drawable(Filled<R> kind):
    return

fun<Rectangle R> is_clickable(Filled<R> kind):
    return

# The picture in File scaled to Width by Height pixels. The renderer is told
# in which directory the files are. A file that is missing is drawn as a box
# with its name.
#
#     map to_scene:
#         Game -> Layers<Picture<"map.png", 880, 600>, Field<"board">>
cls<StringLiteral File, Int Width, Int Height> Picture:
    Bool unused

fun<StringLiteral File, Int Width, Int Height> is_drawable(Picture<File, Width, Height> kind):
    return

# The picture whose file has the shown value in place of {} in Pattern: a
# number, a text, or the name of the member of an enum. This shows
# cards/7.png when the card is 7.
#
#     map to_scene:
#         Game -> Field<"card", PictureOf<"cards/{}.png", 120, 190>>
cls<StringLiteral Pattern, Int Width, Int Height> PictureOf:
    Bool unused

fun<StringLiteral Pattern, Int Width, Int Height> is_drawable(PictureOf<Pattern, Width, Height> kind):
    return

fun<StringLiteral Pattern, Int Width, Int Height> is_clickable(PictureOf<Pattern, Width, Height> kind):
    return

# ---- parts of the value

# The field Name of the value, shown with the kind of its type, or with the
# kind given after the name.
#
#     map to_scene:
#         Game -> Column<
#             Field<"board">,
#             Field<"turn", Label<Text{prefix: "Turn "}>>
#         >
cls<StringLiteral Name, Drawable... Kinds> Field:
    Kinds children...

fun<StringLiteral Name, Kinds...> is_drawable(Field<Name, Kinds...> kind):
    return

# The fields Names of the value, in that order, each after its name and
# shown with the kind of its type.
#
#     map to_scene:
#         Game -> NamedFields<["turn", "score"]>
cls<Int Count, StringLiteral[Count] Names> NamedFields:
    Bool unused

fun<Int Count, StringLiteral[Count] Names> is_drawable(NamedFields<Count, Names> kind):
    return

# Every field of the value, each after its name and shown with the kind of
# its type. A class without a rule is shown so. Kinds are the kinds of the
# fields, in order.
#
#     map to_scene:
#         # the four fields of a Player: name, health, coins, color
#         Player -> Fields<Label<Text{}>, Label<Text{}>, Label<Text{}>, EnumLabel>
cls<Drawable... Kinds> Fields:
    Kinds children...

fun<Kinds...> is_drawable(Fields<Kinds...> kind):
    return

# ---- showing part of the time, and to one player
#
# The function F of these kinds is one of the interface file, or of the
# game, that takes the shown value or the whole game. It can take the viewer
# after it, as an Int: the player who looks, -1 for someone who only sees
# what everyone knows, or -2 for someone who sees everything. So can the
# functions that give a pixel, after their other arguments.

# K while F returns true, and otherwise the kind after it, or nothing.
#
#     fun is_last(Game game) -> Bool:
#         return game.turn == 10
#
#     map to_scene:
#         Game -> When<is_last, Caption<"Last turn">, Field<"turn">>
cls<Function F, Drawable K, Drawable... Otherwise> When:
    K child
    Otherwise otherwise...

fun<Function F, K, Otherwise...> is_drawable(When<F, K, Otherwise...> kind):
    return

# K showing what F returns. There is nothing while the precondition of F does
# not hold.
#
#     fun turns_left(Game game) -> Int:
#         return 10 - game.turn
#
#     map to_scene:
#         Game -> Computed<turns_left, Label<Text{suffix: " turns left"}>>
cls<Function F, Drawable K> Computed:
    K child

fun<Function F, K> is_drawable(Computed<F, K> kind):
    return

# K showing what F returns for the game and Args, which are arguments of a
# click, as `Selected`. F takes the game followed by Ints. There is nothing
# while nothing is selected, or while the precondition of F does not hold.
# This shows the health of the selected unit:
#
#     fun health_of(Game game, Int unit) -> Int:
#         return game.units[unit].health
#
#     map to_scene:
#         Game -> ComputedFor<health_of, Label<Text{prefix: "Health "}>, Selected<"unit">>
cls<Function F, Drawable K, UIValue... Args> ComputedFor:
    K child
    Args args...

fun<Function F, K, Args...> is_drawable(ComputedFor<F, K, Args...> kind):
    return

# The circle C with K at its center. Its radius in pixels is what F returns
# instead of that of C. As a `Computed`, it is not shown while the precondition
# of F does not hold. This is a larger circle for a unit with more health:
#
#     fun size_of(Unit unit) -> Int:
#         return 10 + unit.health
#
#     map to_scene:
#         Unit -> Disc<size_of, Circle{color: blue}, Field<"health">>
cls<Function F, Circle C, Drawable K> Disc:
    K child

fun<Function F, Circle C, K> is_drawable(Disc<F, C, K> kind):
    return

fun<Function F, Circle C, K> is_clickable(Disc<F, C, K> kind):
    return

# how a shape is drawn: with a line width pixels wide, or filled when it is 0
cls Stroke:
    Int width
    Color color

# The shape whose corners F returns, drawn as S says. F returns a Vector or an
# array of any class with Int or BInt fields x and y, in the order of the
# border. They are pixels from the top left corner of what holds the shape,
# which takes no space there, or from its place in a `PlacedAt`. As a `Computed`,
# it is not shown while the precondition of F does not hold.
#
#     fun shore(Game game) -> Vector<Pixel>:
#         let corners : Vector<Pixel>
#         corners.append(pixel(30, 4))
#         corners.append(pixel(56, 50))
#         corners.append(pixel(4, 50))
#         return corners
#
#     map to_scene:
#         Game -> Layers<Field<"board">, Polygon<shore, Stroke{color: blue}>>
cls<Function F, Stroke S> Polygon:
    Bool unused

fun<Function F, Stroke S> is_drawable(Polygon<F, S> kind):
    return

# K, only to the player in the field owner of the shown value, or to
# everyone when that is -1. The others see the kind after K, or nothing. This
# is how a HiddenInformation is shown.
#
#     map to_scene:
#         HiddenInformation<Card> -> OwnerOnly<Field<"value">, Caption<"a card">>
cls<Drawable K, Drawable... Otherwise> OwnerOnly:
    K child
    Otherwise otherwise...

fun<K, Otherwise...> is_drawable(OwnerOnly<K, Otherwise...> kind):
    return

# ---- layout

# Children stacked vertically, each showing the whole value.
#
#     map to_scene:
#         Game -> Column<Caption<"My game">, Field<"board">, Field<"score">>
cls<Drawable... Kinds> Column:
    Kinds children...

fun<Kinds...> is_drawable(Column<Kinds...> kind):
    return

# Children side by side, each showing the whole value.
#
#     map to_scene:
#         Game -> Row<Field<"board">, Field<"score">>
cls<Drawable... Kinds> Row:
    Kinds children...

fun<Kinds...> is_drawable(Row<Kinds...> kind):
    return

# Children side by side in lines of at most Width pixels, each showing the
# whole value. The elements of a `List` and the buttons of `ActionButtons`, of
# `LegalButtons` or of a `Row` of buttons continue on the next line. Other
# children stay whole.
#
#     map to_scene:
#         Game -> Wrap<300, LegalButtons<GameWait, GamePaint>>
cls<Int Width, Drawable... Kinds> Wrap:
    Kinds children...

fun<Int Width, Kinds...> is_drawable(Wrap<Width, Kinds...> kind):
    return

# Children drawn over each other at the same place, the first at the bottom.
#
#     map to_scene:
#         Game -> Layers<Picture<"map.png", 880, 600>, Field<"score">>
cls<Drawable... Kinds> Layers:
    Kinds children...

fun<Kinds...> is_drawable(Layers<Kinds...> kind):
    return

# The elements of an array in rows of Columns elements, each shown with
# the kind of its type, or with the kind given after Columns.
#
#     map to_scene:
#         # two rows of three
#         Game.hand -> Grid<3, Label<Text{}>>
cls<Int Columns, Drawable... Kinds> Grid:
    Kinds children...

fun<Int Columns, Kinds...> is_drawable(Grid<Columns, Kinds...> kind):
    return

# An array of rows. The rules of the squares, as Game.board[Int][Int], tell how
# they look and what they do.
#
#     map to_scene:
#         Game.board -> Grid2D
#         Game.board[Int][Int] -> Label<Text{}>
cls Grid2D:
    Bool unused

fun is_drawable(Grid2D kind):
    return

# Returns the grid that shows a matrix.
fun<T, Int Columns, Int Rows> matrix_layout(T[Columns][Rows] matrix) -> Grid<1, Grid<Columns>>:
    let layout : Grid<1, Grid<Columns>>
    return layout

# The elements of a vector or an array stacked vertically, each shown with
# the kind of its type, or with the kind given.
#
#     map to_scene:
#         Game -> Field<"units", List<Field<"health">>>
cls<Drawable... Kinds> List:
    Kinds children...

fun<Kinds...> is_drawable(List<Kinds...> kind):
    return

# The elements of a vector or an array, each drawn on the square of a grid
# at the column and row its fields X and Y hold, so that over a `Grid` in
# `Layers` they appear on the squares of the grid. As in `Grid`, a kind given
# after Y replaces the kind of the type of the elements.
#
#     map to_scene:
#         Game -> Layers<
#             Field<"board", Grid2D>,
#             Field<"units", Scatter<"x", "y", Field<"health">>>
#         >
cls<StringLiteral X, StringLiteral Y, Drawable... Kinds> Scatter:
    Kinds children...

fun<StringLiteral X, StringLiteral Y, Kinds...> is_drawable(Scatter<X, Y, Kinds...> kind):
    return

# The elements of a vector or an array, each centered at the pixel that the
# functions X and Y give, from the game and the position of the element in
# the collection. As a `Scatter` it takes no space, so that it lies over a
# picture in `Layers`. Elements at the same pixel are put side by side, and an
# element is not shown while the precondition of X or Y does not hold.
#
#     fun unit_x(Game game, Int unit) -> Int:
#         return 20 + (game.units[unit].x * 40)
#
#     fun unit_y(Game game, Int unit) -> Int:
#         return 20 + (game.units[unit].y * 40)
#
#     map to_scene:
#         Game -> Layers<
#             Picture<"map.png", 880, 600>,
#             Field<"units", Placed<unit_x, unit_y, Field<"health">>>
#         >
cls<Function X, Function Y, Drawable... Kinds> Placed:
    Kinds children...

fun<Function X, Function Y, Kinds...> is_drawable(Placed<X, Y, Kinds...> kind):
    return

# `Placed` with a single function F, which returns any class with Int or BInt
# fields x and y.
#
#     cls Pixel:
#         Int x
#         Int y
#
#     fun unit_at(Game game, Int unit) -> Pixel:
#         let place : Pixel
#         place.x = 20 + (game.units[unit].x * 40)
#         place.y = 20 + (game.units[unit].y * 40)
#         return place
#
#     map to_scene:
#         Game -> Layers<
#             Picture<"map.png", 880, 600>,
#             Field<"units", PlacedAt<unit_at, Field<"health">>>
#         >
cls<Function F, Drawable... Kinds> PlacedAt:
    Kinds children...

fun<Function F, Kinds...> is_drawable(PlacedAt<F, Kinds...> kind):
    return

# What puts the elements of a collection at pixels: `Placed` and `PlacedAt`, also
# inside of `Stacked` and `EveryIndex`, which take nothing else.
trait<T> Placement:
    fun is_placement(T kind)

fun<Function X, Function Y, Kinds...> is_placement(Placed<X, Y, Kinds...> kind):
    return

fun<Function F, Kinds...> is_placement(PlacedAt<F, Kinds...> kind):
    return

# A `Placed` or a `PlacedAt` that draws the elements at the same pixel over each
# other, instead of side by side. unit_at is that of `PlacedAt`.
#
#     map to_scene:
#         Game.units -> Stacked<PlacedAt<unit_at, Field<"health">>>
cls<Placement K> Stacked:
    K child

fun<K> is_drawable(Stacked<K> kind):
    return

fun<K> is_placement(Stacked<K> kind):
    return

# A `Placed` or a `PlacedAt` in a list inside of a list, whose functions take the
# position in each list, outermost first. Without it they only take the last.
# Here each player has cards, and card_at takes the number of the player and
# that of the card:
#
#     fun card_at(Game game, Int player, Int card) -> Pixel:
#         let place : Pixel
#         place.x = 20 + (card * 40)
#         place.y = 20 + (player * 60)
#         return place
#
#     map to_scene:
#         Game.players[Int].cards -> EveryIndex<PlacedAt<card_at, Label<Text{}>>>
cls<Placement K> EveryIndex:
    K child

fun<K> is_drawable(EveryIndex<K> kind):
    return

fun<K> is_placement(EveryIndex<K> kind):
    return

# ---- decoration

# A text before the child.
#
#     map to_scene:
#         Game -> Titled<"Turn ", Field<"turn">>
cls<StringLiteral Title, Drawable K> Titled:
    K child

fun<StringLiteral Title, K> is_drawable(Titled<Title, K> kind):
    return

# A rectangle around a child: padding pixels away from it, at least width by
# height, with round corners of the given radius. Without a color it is only
# the space, and without a border it has no line around. The child is at the
# top left corner, or in the middle when centered.
cls Area:
    Int width
    Int height
    Int padding
    Int radius
    Color color
    Color border
    Bool centered

# A child in a rectangle.
#
#     map to_scene:
#         Game -> Boxed<Area{padding: 10, radius: 8, color: yellow}, Field<"score">>
cls<Area A, Drawable K> Boxed:
    K child

fun<Area A, K> is_drawable(Boxed<A, K> kind):
    return

# The child with other sizes, another font or another color of the texts.
#
#     map to_scene:
#         Game -> Style<Sizes{font: 44, weight: bold}, Field<"score">>
cls<Sizes S, Drawable K> Style:
    K child

fun<Sizes S, K> is_drawable(Style<S, K> kind):
    return

# The child on the background of a button, to click something else than a
# `Button`.
#
#     map to_scene:
#         Game -> WithEvents<Framed<Field<"score">>, OnClick<GameWait>>
cls<Drawable K> Framed:
    K child

fun<K> is_drawable(Framed<K> kind):
    return

fun<K> is_clickable(Framed<K> kind):
    return

# The child without the marks of what can be clicked now, for a scene where
# that is nearly everything. What is selected and what is under the mouse are
# still marked.
#
#     map to_scene:
#         Game -> Unmarked<Field<"board">>
cls<Drawable K> Unmarked:
    K child

fun<K> is_drawable(Unmarked<K> kind):
    return

# The child beside the mouse and over everything else, while the mouse rests on
# a widget that has OnHover<Select<Name>, ...>. It takes no space and no clicks.
# This shows the health of the unit under the mouse:
#
#     fun health_of(Game game, Int unit) -> Int:
#         return game.units[unit].health
#
#     map to_scene:
#         Game -> Layers<
#             Field<"units">,
#             Tooltip<"looked", ComputedFor<health_of, Label<Text{}>, Selected<"looked">>>
#         >
#         Unit -> Field<"color", Cell<[Face{text: "R"}, Face{text: "B"}]>>
#
#     map simulation_events:
#         for<I> Game.units[I] -> OnHover<Select<"looked">, I>
cls<StringLiteral Name, Drawable K> Tooltip:
    K child

fun<StringLiteral Name, K> is_drawable(Tooltip<Name, K> kind):
    return

# ---- clicks

# A button with a title, and what it does.
#
#     map to_scene:
#         Game -> Column<Field<"board">, Button<"I am done", OnClick<GameWait>>>
cls<StringLiteral Title, Event... Handlers> Button:
    Handlers handlers...

fun<StringLiteral Title, Handlers...> is_drawable(Button<Title, Handlers...> kind):
    return

fun<StringLiteral Title, Handlers...> is_clickable(Button<Title, Handlers...> kind):
    return

# A widget with its own events. The rules of `simulation_events` give events to
# a part of the game, wherever it is shown, and this only to one widget.
#
#     map to_scene:
#         Game -> WithEvents<Ring<Circle{radius: 20, color: red}>, OnClick<GameWait>>
cls<Drawable K, Event... Handlers> WithEvents:
    K child
    Handlers handlers...

fun<K, Handlers...> is_drawable(WithEvents<K, Handlers...> kind):
    return

fun<Clickable K, Handlers...> is_clickable(WithEvents<K, Handlers...> kind):
    return

# ---- buttons made from actions

# A row of buttons for Actions, titled after them: the button of GameEndMove
# is "End move". The rules of `argument` tell where the arguments of an action
# come from. One of them can have no rule, which makes a button for each of its
# values, as "Paint red" and "Paint blue" here:
#
#     map to_scene:
#         Game -> Column<Field<"board">, ActionButtons<GameEndMove, GamePaint>>
cls<Actions...> ActionButtons:
    Actions items...

fun<Actions...> is_drawable(ActionButtons<Actions...> kind):
    return

# The buttons of `ActionButtons` that are legal, without the others.
#
#     map to_scene:
#         Game -> Column<Field<"board">, LegalButtons<GameEndMove, GamePaint>>
cls<Actions...> LegalButtons:
    Actions items...

fun<Actions...> is_drawable(LegalButtons<Actions...> kind):
    return

# A target for each legal Action, with every value of the arguments that no
# rule of `argument` gives. Each is centered at the pixel that the
# functions X and Y give from the game and the arguments of the action, as
# Ints, and those at the same pixel are put side by side. K is what a target
# looks like, and what marks it under the mouse. It shows the action, as the
# kinds of `button_face` do.
#
#     fun square_x(Game game, Int x, Int y) -> Int:
#         return 20 + (x * 40)
#
#     fun square_y(Game game, Int x, Int y) -> Int:
#         return 20 + (y * 40)
#
#     map to_scene:
#         Game -> Layers<
#             Field<"board">,
#             ActionSpots<GameMark, square_x, square_y, Ring<Circle{radius: 16, width: 4}>>
#         >
cls<Action, Function X, Function Y, Drawable K> ActionSpots:
    Action action
    K child

fun<Action, Function X, Function Y, K> is_drawable(ActionSpots<Action, X, Y, K> kind):
    return

# `ActionSpots` with a single function F, which returns any class with Int or
# BInt fields x and y, as the Pixel of `PlacedAt`.
#
#     fun square_at(Game game, Int x, Int y) -> Pixel:
#         let place : Pixel
#         place.x = 20 + (x * 40)
#         place.y = 20 + (y * 40)
#         return place
#
#     map to_scene:
#         Game -> Layers<
#             Field<"board">,
#             ActionSpotsAt<GameMark, square_at, Ring<Circle{radius: 16, width: 4}>>
#         >
cls<Action, Function F, Drawable K> ActionSpotsAt:
    Action action
    K child

fun<Action, Function F, K> is_drawable(ActionSpotsAt<Action, F, K> kind):
    return

# The title of an action, as "End move" for GameEndMove. It shows an action, so
# it goes in the rules of `button_face` and in `ActionSpots`.
#
#     map button_face:
#         GameEndMove -> Row<Picture<"flag.png", 20, 20>, ActionTitle>
cls ActionTitle:
    Bool unused

fun is_drawable(ActionTitle kind):
    return

# What the button of an action shows instead of its title. The widget shows the
# action, so that Field<"card", ...> shows the argument the button stands
# for.
#
#     map button_face:
#         GameWait -> Caption<"Stay in the harbor">
#         GamePlay -> Field<"card", PictureOf<"cards/{}.png", 120, 190>>
map button_face -> Drawable:
    for<T> T -> ActionTitle

# ---- animations

# Something that plays while the game goes on. When Action is about to be
# applied, F receives the game, which has not changed yet, and the action, and
# returns what to show: a value, or a vector or an array of them, which all
# play at once. F can have a precondition, and plays nothing while it does not
# hold.
#
# Each value is shown with the kind of its type, over what comes before in the
# Layers that hold the Animation, whose top left corner is where the pixels of
# the value are counted from. The game never waits for it, and clicks go
# through it. A shot that ends in an explosion is:
#
#     cls Pixel:
#         Int x
#         Int y
#
#     cls Shot:
#         Pixel start
#         Pixel end
#
#     fun shots(Game game, GameShoot action) -> Vector<Shot> { ... }
#
#     map to_scene:
#         Game -> Layers<Table, Animation<GameShoot, shots>>
#         Shot -> Layers<
#             Lasts<400, Travels<"start", "end", Ring<Circle{radius: 4, color: yellow}>>>,
#             Delayed<400, Lasts<250, Expands<"end", Circle{radius: 20, width: 3, color: orange}>>>
#         >
cls<Action, Function F> Animation:
    Action action

fun<Action, Function F> is_drawable(Animation<Action, F> kind):
    return

# What F returns, as the values to show.
map animated_value:
    for<T> T -> T
    for<T> Vector<T> -> T
    for<T, Int N> T[N] -> T
    for<T, Int N> BoundedVector<T, N> -> T

# K for that many milliseconds from the start of the animation, during which
# the progress of what is inside goes from 0 to 1000. An animation is over when
# nothing in it lasts any more, and what is not in a `Lasts` is not shown. Shot is
# the class in the example of `Animation`.
#
#     map to_scene:
#         Shot -> Lasts<400, Travels<"start", "end", Ring<Circle{radius: 4, color: yellow}>>>
cls<Int Milliseconds, Drawable K> Lasts:
    K child

fun<Int Milliseconds, K> is_drawable(Lasts<Milliseconds, K> kind):
    return

# K that many milliseconds later. This explodes after the shot has arrived:
#
#     map to_scene:
#         Shot -> Layers<
#             Lasts<400, Travels<"start", "end", Ring<Circle{radius: 4}>>>,
#             Delayed<400, Lasts<250, Expands<"end", Circle{radius: 20, color: orange}>>>
#         >
cls<Int Milliseconds, Drawable K> Delayed:
    K child

fun<Int Milliseconds, K> is_drawable(Delayed<Milliseconds, K> kind):
    return

# K centered on the straight line between the pixels in two fields of the
# value, of a class with Int fields x and y, and moving along it.
#
#     map to_scene:
#         Shot -> Lasts<400, Travels<"start", "end", Picture<"arrow.png", 30, 30>>>
cls<StringLiteral Start, StringLiteral End, Drawable K> Travels:
    K child

fun<StringLiteral Start, StringLiteral End, K> is_drawable(Travels<Start, End, K> kind):
    return

# K centered at the pixel in a field of the value, and moving up by Pixels, as a
# number of points does.
#
#     map to_scene:
#         Shot -> Lasts<800, Rises<"end", 30, Caption<"Hit!">>>
cls<StringLiteral At, Int Pixels, Drawable K> Rises:
    K child

fun<StringLiteral At, Int Pixels, K> is_drawable(Rises<At, Pixels, K> kind):
    return

# K centered at the pixel that F returns for the value and the progress, from 0
# to 1000, which can follow any path. This one goes down faster and faster:
#
#     fun falls(Shot shot, Int progress) -> Pixel:
#         let place = shot.start
#         place.y = place.y + ((progress * progress) / 10000)
#         return place
#
#     map to_scene:
#         Shot -> Lasts<600, Follows<falls, Ring<Circle{radius: 6}>>>
cls<Function F, Drawable K> Follows:
    K child

fun<Function F, K> is_drawable(Follows<F, K> kind):
    return

# A circle around the pixel in a field of the value, which grows from nothing
# to the radius of C.
#
#     map to_scene:
#         Shot -> Lasts<250, Expands<"end", Circle{radius: 20, width: 3, color: orange}>>
cls<StringLiteral At, Circle C> Expands:
    Bool unused

fun<StringLiteral At, Circle C> is_drawable(Expands<At, C> kind):
    return

# ---- defaults

# the kind of a type no rule names: the name of the member for enums, the
# fields otherwise
fun default_scene(type T) -> type:
    if is_enumeration(T):
        return EnumLabel
    return Fields<to_scene(field_types(T))...>

# The kind that shows each type of the game. The most specific rule wins, so
# those that a program adds replace these.
map to_scene -> Drawable:
    for<T> T -> default_scene(T)
    for<T, Int N> T[N] -> Grid<N>
    for<T> Vector<T> -> List<>
    for<T, Int M> BoundedVector<T, M> -> List<>
    for<Int A, Int B> BInt<A, B> -> Field<"value">
    for<T> Hidden<T> -> Unseen
    for<T> HiddenInformation<T> -> OwnerOnly<Field<"value">>
    Int, Float, Bool, String -> Label<Text{}>

# What the elements of a list are. A game with a list type of its own, which has
# get and size, adds a rule for it.
map scene_element:
    for<T, Int N> T[N] -> T
    for<T, Int N> BoundedVector<T, N> -> T
    for<T> Vector<T> -> T
