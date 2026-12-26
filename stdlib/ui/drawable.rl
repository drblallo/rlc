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
cls<Text T> Label:
    Bool unused

fun<Text T> is_drawable(Label<T> kind):
    return

# the shown text, continuing on another line after Width pixels
cls<Int Width> Paragraph:
    Bool unused

fun<Int Width> is_drawable(Paragraph<Width> kind):
    return

# the name of the member of an enum
cls EnumLabel:
    Bool unused

fun is_drawable(EnumLabel kind):
    return

# what a cell shows for one value of what it shows
cls Face:
    StringLiteral text
    Color color

# A square showing one of the faces for each value of a bounded integer or an
# enum: the first face for the smallest value. Count is deduced from the
# faces, as in Cell<[Face{}, Face{text: "X"}]>.
cls<Int Count, Face[Count] Faces> Cell:
    Bool unused

fun<Int Count, Face[Count] Faces> is_drawable(Cell<Count, Faces> kind):
    return

fun<Int Count, Face[Count] Faces> is_clickable(Cell<Count, Faces> kind):
    return

# a fixed text
cls<StringLiteral Title> Caption:
    Bool unused

fun<StringLiteral Title> is_drawable(Caption<Title> kind):
    return

# nothing, which takes no space and leaves no gap in a Column or a Row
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

# a circle, as in Ring<Circle{radius: 20, width: 4, color: orange}>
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

# A rectangle filled with its color, as a table under the other Layers:
# Filled<Rectangle{width: 880, height: 600, color: green}>.
cls<Rectangle R> Filled:
    Bool unused

fun<Rectangle R> is_drawable(Filled<R> kind):
    return

fun<Rectangle R> is_clickable(Filled<R> kind):
    return

# The picture in File scaled to Width by Height pixels. The renderer is told
# in which directory the files are. A file that is missing is drawn as a box
# with its name.
cls<StringLiteral File, Int Width, Int Height> Picture:
    Bool unused

fun<StringLiteral File, Int Width, Int Height> is_drawable(Picture<File, Width, Height> kind):
    return

# The picture whose file has the shown value in place of {} in Pattern, as in
# PictureOf<"cards/{}.png", 120, 190>: a number, a text, or the name of the
# member of an enum.
cls<StringLiteral Pattern, Int Width, Int Height> PictureOf:
    Bool unused

fun<StringLiteral Pattern, Int Width, Int Height> is_drawable(PictureOf<Pattern, Width, Height> kind):
    return

fun<StringLiteral Pattern, Int Width, Int Height> is_clickable(PictureOf<Pattern, Width, Height> kind):
    return

# ---- parts of the value

# The field Name of the value, shown with the kind of its type, or with the
# kind given after the name, as in Field<"turn", Label<Text{prefix: "turn "}>>.
cls<StringLiteral Name, Drawable... Kinds> Field:
    Kinds children...

fun<StringLiteral Name, Kinds...> is_drawable(Field<Name, Kinds...> kind):
    return

# The fields Names of the value, in that order, each after its name and
# shown with the kind of its type, as in NamedFields<["turn", "score"]>.
cls<Int Count, StringLiteral[Count] Names> NamedFields:
    Bool unused

fun<Int Count, StringLiteral[Count] Names> is_drawable(NamedFields<Count, Names> kind):
    return

# every field of the value, each after its name and shown with the kind of
# its type: Kinds are those kinds, in the order of the fields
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

# K while F returns true, and otherwise the kind after it, or nothing, as in
# When<is_over, Label<Text{method: "winner"}>>.
cls<Function F, Drawable K, Drawable... Otherwise> When:
    K child
    Otherwise otherwise...

fun<Function F, K, Otherwise...> is_drawable(When<F, K, Otherwise...> kind):
    return

# K showing what F returns, as in Computed<cards_left, Label<Text{}>>. There
# is nothing while the precondition of F does not hold.
cls<Function F, Drawable K> Computed:
    K child

fun<Function F, K> is_drawable(Computed<F, K> kind):
    return

# K showing what F returns for the game and Args, which are arguments of a
# click, as Selected<Name>. F takes the game followed by Ints. There is
# nothing while nothing is selected, or while the precondition of F does not
# hold, so this is a card of the selected unit:
#
#     ComputedFor<unit_card, Card, Selected<"unit">>
cls<Function F, Drawable K, UIValue... Args> ComputedFor:
    K child
    Args args...

fun<Function F, K, Args...> is_drawable(ComputedFor<F, K, Args...> kind):
    return

# The circle C with K at its center. Its radius in pixels is what F returns
# instead of that of C, as in
#
#     Disc<base_radius, Circle{color: blue}, Label<Text{method: "wounds"}>>
#
# As a Computed, it is not shown while the precondition of F does not hold.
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

# The shape whose corners F returns, drawn as S says. F returns a Vector or an array of any
# class with Int or BInt fields x and y, in the order of the border. They are
# pixels from the top left corner of what holds the shape, which takes no
# space there, or from its place in a PlacedAt:
#
#     Layers<Table, Computed<lakes, PlacedAt<lake_at, Polygon<shore, Stroke{color: blue}>>>>
#
# As a Computed, it is not shown while the precondition of F does not hold.
cls<Function F, Stroke S> Polygon:
    Bool unused

fun<Function F, Stroke S> is_drawable(Polygon<F, S> kind):
    return

# K, only to the player in the field owner of the shown value, or to
# everyone when that is -1. The others see the kind after K, or nothing. This
# is how a HiddenInformation is shown.
cls<Drawable K, Drawable... Otherwise> OwnerOnly:
    K child
    Otherwise otherwise...

fun<K, Otherwise...> is_drawable(OwnerOnly<K, Otherwise...> kind):
    return

# ---- layout

# children stacked vertically, each showing the whole value
cls<Drawable... Kinds> Column:
    Kinds children...

fun<Kinds...> is_drawable(Column<Kinds...> kind):
    return

# children side by side, each showing the whole value
cls<Drawable... Kinds> Row:
    Kinds children...

fun<Kinds...> is_drawable(Row<Kinds...> kind):
    return

# Children side by side in lines of at most Width pixels, each showing the
# whole value. The elements of a List and the buttons of ActionButtons, of
# LegalButtons or of a Row of buttons continue on the next line, as in
# Wrap<300, LegalButtons<GameWait, GameSail>>. Other children stay whole.
cls<Int Width, Drawable... Kinds> Wrap:
    Kinds children...

fun<Int Width, Kinds...> is_drawable(Wrap<Width, Kinds...> kind):
    return

# children drawn over each other at the same place, the first at the bottom
cls<Drawable... Kinds> Layers:
    Kinds children...

fun<Kinds...> is_drawable(Layers<Kinds...> kind):
    return

# the elements of an array in rows of Columns elements, each shown with
# the kind of its type, or with the kind given after Columns, as in
# Grid<3, Mark>
cls<Int Columns, Drawable... Kinds> Grid:
    Kinds children...

fun<Int Columns, Kinds...> is_drawable(Grid<Columns, Kinds...> kind):
    return

# A matrix is an outer array of rows. Keep both simulation steps so
# row-level events and cell paths work just as in two explicit grids.
cls Grid2D:
    Bool unused

fun is_drawable(Grid2D kind):
    return

# Returns the grid that shows a matrix.
fun<T, Int Columns, Int Rows> matrix_layout(T[Columns][Rows] matrix) -> Grid<1, Grid<Columns>>:
    let layout : Grid<1, Grid<Columns>>
    return layout

# the elements of a vector or an array stacked vertically, each shown with
# the kind of its type, or with the kind given, as in List<Label<Text{}>>
cls<Drawable... Kinds> List:
    Kinds children...

fun<Kinds...> is_drawable(List<Kinds...> kind):
    return

# the elements of a vector or an array, each drawn on the square of a grid
# at the column and row its fields X and Y hold, so that over a Grid in
# Layers they appear on the squares of the grid. As in Grid, a kind given
# after Y replaces the kind of the type of the elements.
cls<StringLiteral X, StringLiteral Y, Drawable... Kinds> Scatter:
    Kinds children...

fun<StringLiteral X, StringLiteral Y, Kinds...> is_drawable(Scatter<X, Y, Kinds...> kind):
    return

# The elements of a vector or an array, each centered at the pixel that the
# functions X and Y give, from the game and the position of the element in
# the collection. As a Scatter it takes no space, so that it lies over a
# picture in Layers. Elements at the same pixel are put side by side, and an
# element is not shown while the precondition of X or Y does not hold.
cls<Function X, Function Y, Drawable... Kinds> Placed:
    Kinds children...

fun<Function X, Function Y, Kinds...> is_drawable(Placed<X, Y, Kinds...> kind):
    return

# Placed with a single function F, which returns any class with Int or BInt
# fields x and y.
cls<Function F, Drawable... Kinds> PlacedAt:
    Kinds children...

fun<Function F, Kinds...> is_drawable(PlacedAt<F, Kinds...> kind):
    return

# How a Placed or a PlacedAt puts its elements. When `stacked`, those at the
# same pixel are drawn over each other instead of side by side. With
# `every_index` its functions take the position of each enclosing collection
# too, outermost first.
cls CollectionOptions:
    Bool stacked
    Bool every_index

# A Placed or a PlacedAt with other options. On the models of the units of a
# game, model_at takes the game, the number of the unit and that of the model:
#
#     WithOptions<CollectionOptions{every_index: true}, PlacedAt<model_at, Token>>
cls<CollectionOptions O, Drawable K> WithOptions:
    K child

fun<CollectionOptions O, K> is_drawable(WithOptions<O, K> kind):
    return

# ---- decoration

# a text before the child, as in Titled<"turn ", Field<"turn">>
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

# a child in a rectangle, as in Boxed<Area{width: 300, padding: 8}, K>
cls<Area A, Drawable K> Boxed:
    K child

fun<Area A, K> is_drawable(Boxed<A, K> kind):
    return

# the child with other sizes
cls<Sizes S, Drawable K> Style:
    K child

fun<Sizes S, K> is_drawable(Style<S, K> kind):
    return

# The child on the background of a button, to click something else than a
# Button: WithEvents<Framed<Computed<weapon, Label<Text{}>>>, OnClick<GameUse>>.
cls<Drawable K> Framed:
    K child

fun<K> is_drawable(Framed<K> kind):
    return

fun<K> is_clickable(Framed<K> kind):
    return

# The child without the marks of what can be clicked now, for a scene where
# that is nearly everything. What is selected and what is under the mouse are
# still marked.
cls<Drawable K> Unmarked:
    K child

fun<K> is_drawable(Unmarked<K> kind):
    return

# The child beside the mouse and over everything else, while the mouse rests on
# a widget that has OnHover<Select<Name>, ...>. It takes no space and no clicks.
# A card of the unit under the mouse is:
#
#     Tooltip<"looked", ComputedFor<unit_card, Card, Selected<"looked">>>
cls<StringLiteral Name, Drawable K> Tooltip:
    K child

fun<StringLiteral Name, K> is_drawable(Tooltip<Name, K> kind):
    return

# ---- clicks

# A button with a title, and what it does.
cls<StringLiteral Title, Event... Handlers> Button:
    Handlers handlers...

fun<StringLiteral Title, Handlers...> is_drawable(Button<Title, Handlers...> kind):
    return

fun<StringLiteral Title, Handlers...> is_clickable(Button<Title, Handlers...> kind):
    return

# Inline handlers for a particular occurrence of a widget.
cls<Drawable K, Event... Handlers> WithEvents:
    K child
    Handlers handlers...

fun<K, Handlers...> is_drawable(WithEvents<K, Handlers...> kind):
    return

fun<Clickable K, Handlers...> is_clickable(WithEvents<K, Handlers...> kind):
    return

# ---- buttons made from actions

# A row of buttons for Actions, titled after them: ActionButtons<GameEndMove>
# is a button "End move". The rules of `argument` tell where the arguments of
# an action come from. One of them can have no rule, which makes a button for
# each of its values: with an enum argument, ActionButtons<GameTurn> makes the
# buttons "Turn left", "Turn right" and so on.
cls<Actions...> ActionButtons:
    Actions items...

fun<Actions...> is_drawable(ActionButtons<Actions...> kind):
    return

# the buttons of ActionButtons that are legal, without the others
cls<Actions...> LegalButtons:
    Actions items...

fun<Actions...> is_drawable(LegalButtons<Actions...> kind):
    return

# A target for each legal Action, with every value of the arguments that no
# rule of `argument` gives. Each is centered at the pixel that the
# functions X and Y give from the game and the arguments of the action, as
# Ints, and those at the same pixel are put side by side. K is what a target
# looks like, and what marks it under the mouse. It shows the action, as the
# kinds of button_face do:
#
#     ActionSpots<GameMove, spot_x, spot_y, Ring<Circle{radius: 20, width: 4}>>
cls<Action, Function X, Function Y, Drawable K> ActionSpots:
    Action action
    K child

fun<Action, Function X, Function Y, K> is_drawable(ActionSpots<Action, X, Y, K> kind):
    return

# ActionSpots with a single function F, which returns any class with Int or
# BInt fields x and y.
cls<Action, Function F, Drawable K> ActionSpotsAt:
    Action action
    K child

fun<Action, Function F, K> is_drawable(ActionSpotsAt<Action, F, K> kind):
    return

# The title of an action, as "End move" for GameEndMove. It shows an action, so
# it goes in the rules of `button_face` and in ActionSpots.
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
# nothing in it lasts any more, and what is not in a Lasts is not shown.
cls<Int Milliseconds, Drawable K> Lasts:
    K child

fun<Int Milliseconds, K> is_drawable(Lasts<Milliseconds, K> kind):
    return

# K that many milliseconds later
cls<Int Milliseconds, Drawable K> Delayed:
    K child

fun<Int Milliseconds, K> is_drawable(Delayed<Milliseconds, K> kind):
    return

# K centered on the straight line between the pixels in two fields of the
# value, of a class with Int fields x and y, and moving along it
cls<StringLiteral Start, StringLiteral End, Drawable K> Travels:
    K child

fun<StringLiteral Start, StringLiteral End, K> is_drawable(Travels<Start, End, K> kind):
    return

# K centered at the pixel in a field of the value, and moving up by Pixels, as a
# number of points does
cls<StringLiteral At, Int Pixels, Drawable K> Rises:
    K child

fun<StringLiteral At, Int Pixels, K> is_drawable(Rises<At, Pixels, K> kind):
    return

# K centered at the pixel that F returns for the value and the progress, from 0
# to 1000, which can follow any path
cls<Function F, Drawable K> Follows:
    K child

fun<Function F, K> is_drawable(Follows<F, K> kind):
    return

# a circle around the pixel in a field of the value, which grows from nothing
# to the radius of C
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
