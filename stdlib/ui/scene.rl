# Describes how the state of a game is shown, independently of the library
# that draws it.
#
# The scene of a game is a tree of kinds: types whose template arguments
# configure what is drawn. Each type of the game is shown by the kind the
# to_scene rules give it, so the scene of a game is itself a type, which
# static_print(to_scene(Game)) shows. That leaves out the rules for one place
# of the game, as Game.board -> Column<...>, which are printed one by one with
# static_print(type to_scene(Game.board)). A program changes how a type is
# shown by adding rules:
#
#     using Mark = Cell<[Face{}, Face{text: "X", color: red}, Face{text: "O", color: blue}]>
#     using Turn = Label<Text{prefix: "player ", method: "current_player"}>
#
#     map to_scene:
#         BInt<0, 3> -> Mark
#         BInt<0, 3>[9] -> Grid<3>
#         Board -> Column<Turn, Field<"slots">>
#
# The most specific rule wins, so these replace the defaults below for the
# types they name. A backend, ui.python_classes for pygame or
# ui.javascript_classes for a browser canvas, turns the scene into classes
# that draw it: each frame the root receives the game, and every container
# hands each child its part of it.

import string
import bounded_arg
import collections.vector
import hidden

# ---- colors

# The colors with a name.
enum Palette:
    none
    red
    green
    blue
    yellow
    orange
    purple
    black
    white
    gray

# A color by its red, green and blue, from 0 to 255.
cls Rgb:
    Int r
    Int g
    Int b

# A color, where `Palette::none` is that of the theme.
using Color = Palette | Rgb

# ---- sizes

# a size, or the size of the theme
enum Inherit:
    theme

# A size, or `Inherit::theme` for that of the theme.
using Size = Inherit | Int

# the thickness of a text, or that of the theme
enum Weight:
    theme
    regular
    bold

# Sizes and font for the widgets of a part of the scene. Backends that draw
# pictures read the sizes as pixels, backends that draw characters ignore
# them. What is left out is that of the theme, as in
# Sizes{cell: 22, gap: 0}. face is a font file, read from where the pictures
# are, as "fonts/map.ttf", or the names of fonts of the computer, as
# "Georgia, serif", of which the first there is taken. color is that of the
# texts.
cls Sizes:
    Size cell
    Size font
    Size gap
    StringLiteral face
    Weight weight
    Color color

# The colors of the whole interface: behind it, of its texts, of buttons and
# cells, and of the marks of a widget that a click can act on, that a right
# click can, under the mouse, and selected. What is left out is that of the
# theme.
cls Colors:
    Color background
    Color text
    Color button
    Color active
    Color secondary
    Color hover
    Color selected

# The colors of a game, as `to_theme` gives them.
cls<Colors C> Theme:
    Bool unused

# The theme of a game, by its type:
#
#     map to_theme:
#         Game -> Theme<Colors{background: black, text: white}>
map to_theme -> SceneTheme:
    for<T> T -> Theme<Colors{}>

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

# the shown text, continuing on another line after Width pixels
cls<Int Width> Paragraph:
    Bool unused

# the name of the member of an enum
cls EnumLabel:
    Bool unused

# what a cell shows for one value of what it shows
cls Face:
    StringLiteral text
    Color color

# A square showing one of the faces for each value of a bounded integer or an
# enum: the first face for the smallest value. Count is deduced from the
# faces, as in Cell<[Face{}, Face{text: "X"}]>.
cls<Int Count, Face[Count] Faces> Cell:
    Bool unused

# a fixed text
cls<StringLiteral Title> Caption:
    Bool unused

# nothing, which takes no space and leaves no gap in a Column or a Row
cls Unseen:
    Bool unused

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

# A size in pixels. Without a color it has that of the cells of the theme.
cls Rectangle:
    Int width
    Int height
    Color color

# A rectangle filled with its color, as a table under the other Layers:
# Filled<Rectangle{width: 880, height: 600, color: green}>.
cls<Rectangle R> Filled:
    Bool unused

# The picture in File scaled to Width by Height pixels. The renderer is told
# in which directory the files are. A file that is missing is drawn as a box
# with its name.
cls<StringLiteral File, Int Width, Int Height> Picture:
    Bool unused

# The picture whose file has the shown value in place of {} in Pattern, as in
# PictureOf<"cards/{}.png", 120, 190>: a number, a text, or the name of the
# member of an enum.
cls<StringLiteral Pattern, Int Width, Int Height> PictureOf:
    Bool unused

# ---- what can be put inside what
#
# The classes below say what they take: a `cls<Drawable... Kinds> Column` takes
# widgets, and anything else is an error where the column is written. The maps
# say what their rules give: those of `map to_scene -> Drawable` give widgets.

# What is drawn. A kind declared by a program needs this to go inside the
# others:
#
#     fun is_drawable(HealthBar kind):
#         return
trait<T> Drawable:
    fun is_drawable(T kind)

# What a `Grid`, a `List` and the others that show a collection take: the
# widget of the elements, and before it `StackAtPoint`, `EveryIndex` or an
# `Index`.
trait<T> CollectionItem:
    fun is_collection_item(T item)

# What the mouse does, as `OnClick`.
trait<T> EventHandler:
    fun is_event_handler(T handler)

# A number that the interface gives to an action or to a function: a
# `Constant`, the position of what is clicked, what is `Selected`.
trait<T> UIValue:
    fun is_ui_value(T value)

# What a rule of `input` gives: a `UIValue`, or `Values` or a `Choice` to have a
# button for each value.
trait<T> ActionInput:
    fun is_action_input(T input)

# The position of an element: the `I` that `for<I> Game.units[I]` captures, or
# an `Index`.
trait<T> CollectionIndex:
    fun is_collection_index(T index)

# What a rule of `button_face` gives: a widget, or an `ActionTitle`.
trait<T> ButtonFace:
    fun is_button_face(T face)

# Whether a widget takes the clicks on it: `ClickTarget` or `PassiveWidget`.
trait<T> Behaviour:
    fun is_behaviour(T behaviour)

# The colors and the sizes of a scene, which is a `Theme`.
trait<T> SceneTheme:
    fun is_scene_theme(T theme)

# What `OnHover` stores, which is a `Select`.
trait<T> Selection:
    fun selection_name(T select) -> StringLiteral

# ---- parts of the value

# The field Name of the value, shown with the kind of its type, or with the
# kind given after the name, as in Field<"turn", Label<Text{prefix: "turn "}>>.
cls<StringLiteral Name, Drawable... Kinds> Field:
    Kinds children...

# The fields Names of the value, in that order, each after its name and
# shown with the kind of its type, as in NamedFields<["turn", "score"]>.
cls<Int Count, StringLiteral[Count] Names> NamedFields:
    Bool unused

# every field of the value, each after its name and shown with the kind of
# its type: Kinds are those kinds, in the order of the fields
cls<Drawable... Kinds> Fields:
    Kinds children...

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

# K showing what F returns, as in Computed<cards_left, Label<Text{}>>. There
# is nothing while the precondition of F does not hold.
cls<Function F, Drawable K> Computed:
    K child

# K showing what F returns for the game and Args, which are arguments of a
# click, as Selected<Name>. F takes the game followed by Ints. There is
# nothing while nothing is selected, or while the precondition of F does not
# hold, so this is a card of the selected unit:
#
#     ComputedFor<unit_card, Card, Selected<"unit">>
cls<Function F, Drawable K, UIValue... Args> ComputedFor:
    K child
    Args args...

# The circle C with K at its center. Its radius in pixels is what F returns
# instead of that of C, as in
#
#     Disc<base_radius, Circle{color: blue}, Label<Text{method: "wounds"}>>
#
# As a Computed, it is not shown while the precondition of F does not hold.
cls<Function F, Circle C, Drawable K> Disc:
    K child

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

# K, only to the player in the field owner of the shown value, or to
# everyone when that is -1. The others see the kind after K, or nothing. This
# is how a HiddenInformation is shown.
cls<Drawable K, Drawable... Otherwise> OwnerOnly:
    K child
    Otherwise otherwise...

# ---- layout

# children stacked vertically, each showing the whole value
cls<Drawable... Kinds> Column:
    Kinds children...

# children side by side, each showing the whole value
cls<Drawable... Kinds> Row:
    Kinds children...

# Children side by side in lines of at most Width pixels, each showing the
# whole value. The elements of a List and the buttons of ActionButtons, of
# LegalButtons or of a Row of buttons continue on the next line, as in
# Wrap<300, LegalButtons<GameWait, GameSail>>. Other children stay whole.
cls<Int Width, Drawable... Kinds> Wrap:
    Kinds children...

# children drawn over each other at the same place, the first at the bottom
cls<Drawable... Kinds> Layers:
    Kinds children...

# the elements of an array in rows of Columns elements, each shown with
# the kind of its type, or with the kind given after Columns, as in
# Grid<3, Mark>
cls<Int Columns, CollectionItem... Kinds> Grid:
    Kinds children...

# the elements of a vector or an array stacked vertically, each shown with
# the kind of its type, or with the kind given, as in List<Label<Text{}>>
cls<CollectionItem... Kinds> List:
    Kinds children...

# the elements of a vector or an array, each drawn on the square of a grid
# at the column and row its fields X and Y hold, so that over a Grid in
# Layers they appear on the squares of the grid. As in Grid, a kind given
# after Y replaces the kind of the type of the elements.
cls<StringLiteral X, StringLiteral Y, CollectionItem... Kinds> Scatter:
    Kinds children...

# The elements of a vector or an array, each centered at the pixel that the
# functions X and Y give, from the game and the position of the element in
# the collection. As a Scatter it takes no space, so that it lies over a
# picture in Layers. Elements at the same pixel are put side by side, and an
# element is not shown while the precondition of X or Y does not hold.
cls<Function X, Function Y, CollectionItem... Kinds> Placed:
    Kinds children...

# Placed with a single function F, which returns any class with Int or BInt
# fields x and y.
cls<Function F, CollectionItem... Kinds> PlacedAt:
    Kinds children...

# Before the kind of a Placed or a PlacedAt, draws the elements at the same
# pixel over each other, as in Placed<x, y, StackAtPoint, Token>.
cls StackAtPoint:
    Bool unused

# Before the kind of a Placed or a PlacedAt, gives its functions the index
# of each enclosing collection too, outermost first. In
# PlacedAt<model_at, EveryIndex, Token> on the models of the units of a game,
# model_at takes the game, the number of the unit and that of the model.
cls EveryIndex:
    Bool unused

# ---- decoration

# a text before the child, as in Titled<"turn ", Field<"turn">>
cls<StringLiteral Title, Drawable K> Titled:
    K child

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

# the child with other sizes
cls<Sizes S, Drawable K> Style:
    K child

# The child on the background of a button, to click something else than a
# Button: WithEvents<Framed<Computed<weapon, Label<Text{}>>>, OnClick<GameUse>>.
cls<Drawable K> Framed:
    K child

# The child without the marks of what can be clicked now, for a scene where
# that is nearly everything. What is selected and what is under the mouse are
# still marked.
cls<Drawable K> Unmarked:
    K child

# The child beside the mouse and over everything else, while the mouse rests on
# a widget that has OnHover<Select<Name>, ...>. It takes no space and no clicks.
# A card of the unit under the mouse is:
#
#     Tooltip<"looked", ComputedFor<unit_card, Card, Selected<"looked">>>
cls<StringLiteral Name, Drawable K> Tooltip:
    K child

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

# K that many milliseconds later
cls<Int Milliseconds, Drawable K> Delayed:
    K child

# K centered on the straight line between the pixels in two fields of the
# value, of a class with Int fields x and y, and moving along it
cls<StringLiteral Start, StringLiteral End, Drawable K> Travels:
    K child

# K centered at the pixel in a field of the value, and moving up by Pixels, as a
# number of points does
cls<StringLiteral At, Int Pixels, Drawable K> Rises:
    K child

# K centered at the pixel that F returns for the value and the progress, from 0
# to 1000, which can follow any path
cls<Function F, Drawable K> Follows:
    K child

# a circle around the pixel in a field of the value, which grows from nothing
# to the radius of C
cls<StringLiteral At, Circle C> Expands:
    Bool unused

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

# ---- helpers for backends

# the frame of an action keeps where it resumes in a field the scene does
# not show, as to_observation_tensor does
fun is_internal(StringLiteral name) -> Bool:
    return s(name) == "resume_index"

# Whether a value has a field with a name.
fun<R> has_field(R value, StringLiteral wanted) -> Bool:
    for name, f of value:
        if s(name) == s(wanted):
            return true
    return false

# ---- input

# A collection supplies integer bindings to its descendants. One index is
# the flat position, two on a Grid are column and row respectively.
# A subscript captured in a path pattern is the flat simulation index.
# Its position counts enclosing collections, independently of UI bindings.
cls<T, Int N> PathIndex:
    Bool unused

# A field step of a path, as path_steps gives it.
cls<StringLiteral Name> PathField:
    Bool unused

# The position of the widget in the collection that names it `Name`, as an
# argument of an event.
cls<StringLiteral Name> Index:
    Bool unused

# Makes an action when the widget is clicked. The arguments of the action come
# from `Args`.
cls<Action, UIValue... Args> OnClick:
    Args args...

# Makes an action when the widget is clicked with the right button.
cls<Action, UIValue... Args> OnRightClick:
    Args args...

# A Select that is made as soon as the mouse is over the widget, and stays
# until it is over another one, as in OnHover<Select<"looked">, I>.
cls<Selection Action, UIValue... Args> OnHover:
    Args args...

# The events of a widget, as `OnClick` and `OnRightClick`.
cls<EventHandler... Handlers> Events:
    Handlers handlers...

# Clicks that share a button, of which the first that is legal is made. The
# order is that of the list:
#
#     FirstLegal<OnClick<GameMoveTo, X, Y>, OnClick<GameDeployAt, X, Y>>
cls<EventHandler... Handlers> FirstLegal:
    Handlers handlers...

# The action that a function returns, for a click that means a different action
# from time to time. The function takes the game followed by Int arguments, and
# returns an action of the game or an AnyGameAction. It is called to know
# whether the click is legal, so it must leave the game as it is: the interface
# applies the action.
cls<Function F> ActionFrom:
    Bool unused

# A button with a title, and what it does.
cls<StringLiteral Title, EventHandler... Handlers> Button:
    Handlers handlers...

# The events of each type of the game. A program adds rules to make what it
# shows clickable.
map events -> EventHandler:
    for<T> T -> Events<>

# Inline handlers for a particular occurrence of a widget.
cls<Drawable K, EventHandler... Handlers> WithEvents:
    K child
    Handlers handlers...

# Integer expressions in positional event arguments.
cls<Int N> Constant:
    Bool unused

# The sum of two arguments.
cls<UIValue L, UIValue R> Add:
    L left
    R right

# The collection element corresponding to I, even inside a child widget.
cls<CollectionIndex I, StringLiteral Name> Get:
    I index

# A click that selects instead of acting on the game: OnClick<Select<Name>,
# I> stores the value of I under Name in the state of the interface, and
# the widget is drawn as selected while it holds that value. Clicking it
# again clears the selection. Selected<Name> passes the value to an action,
# as in OnRightClick<GameShoot, Selected<"unit">, I>, which is not legal
# while nothing is selected.
cls<StringLiteral Name> Select:
    Bool unused

# The value that a click stored with `Select<Name>`, as an argument of an
# event.
cls<StringLiteral Name> Selected:
    Bool unused

# What the exported function F returns for the game and the arguments, as
# in OnClick<GamePlaceBlip, Call<spawn_index, X, Y>>. F takes the game
# followed by Int arguments and returns an Int. The click is not legal when
# the precondition of F does not hold, or when the action rejects the
# result, as a BInt does with a number out of its bounds.
cls<Function F, UIValue... Args> Call:
    Args args...

# ---- buttons made from actions

# A row of buttons for Actions, titled after them: ActionButtons<GameEndMove>
# is a button "End move". The rules of input tell where the arguments of an
# action come from. One of them can be a choice between values, which makes
# a button for each value: with an enum argument, ActionButtons<GameTurn>
# makes the buttons "Turn left", "Turn right" and so on.
cls<Actions...> ActionButtons:
    Actions items...

# the buttons of ActionButtons that are legal, without the others
cls<Actions...> LegalButtons:
    Actions items...

# What the button of an action shows instead of its title. The kind shows the
# action, so that Field<"card", ...> shows the argument the button stands
# for.
#
#     map button_face:
#         GameWait -> Caption<"Stay in the harbor">
#         GamePlay -> Field<"card", PictureOf<"cards/{}.png", 120, 190>>
cls ActionTitle:
    Bool unused

# What the buttons of each action show.
map button_face -> ButtonFace:
    for<T> T -> ActionTitle

# A target for each legal Action, with every value of the arguments that the
# rules of input do not give. Each is centered at the pixel that the
# functions X and Y give from the game and the arguments of the action, as
# Ints, and those at the same pixel are put side by side. K is what a target
# looks like, and what marks it under the mouse. It shows the action, as the
# kinds of button_face do:
#
#     ActionSpots<GameMove, spot_x, spot_y, Ring<Circle{radius: 20, width: 4}>>
cls<Action, Function X, Function Y, Drawable K> ActionSpots:
    Action action
    K child

# ActionSpots with a single function F, which returns any class with Int or
# BInt fields x and y.
cls<Action, Function F, Drawable K> ActionSpotsAt:
    Action action
    K child

# A button for each value of an argument, titled with the names of the
# members of an enum, "no" and "yes" for a Bool, or the numbers of a BInt.
cls Values:
    Bool unused

# As Values, titled with Names, one for each value from the smallest, as in
# Choice<["left", "right"]> for a BInt<0, 2>.
cls<Int Count, StringLiteral[Count] Names> Choice:
    Bool unused

# Where ActionButtons takes the argument of an action from, by its type or
# by its path in the action: a Values, a Choice, or what OnClick takes.
#
#     map input:
#         UnitId -> Selected<"unit">
#         GameHeal.amount -> Constant<1>
#
# An argument that is a class receives the numbers in its fields, in order. A
# rule for the class gives its only number, as UnitId above, and the fields of
# one without a rule have rules of their own, as GameMove.position.x.
map input -> ActionInput:
    for<T> T -> Values

# Simulation events propagate to the first compatible kind on each branch.
map simulation_events -> EventHandler:
    for<T> T -> Events<>

# What `behaviours` gives for the widgets that take a click.
cls ClickTarget:
    Bool unused

# What `behaviours` gives for the widgets that leave the click to those around
# them.
cls PassiveWidget:
    Bool unused

# Whether each kind takes the clicks on it.
map behaviours -> Behaviour:
    for<K, H...> WithEvents<K, H...> -> behaviours(K)
    for<T> T -> PassiveWidget
    for<StringLiteral Title, Handlers...> Button<Title, Handlers...> -> ClickTarget
    for<Int N, Face[N] Faces> Cell<N, Faces> -> ClickTarget
    for<Circle C> Ring<C> -> ClickTarget
    for<Rectangle R> Filled<R> -> ClickTarget
    for<Function F, Circle C, K> Disc<F, C, K> -> ClickTarget
    for<K> Framed<K> -> ClickTarget
    for<StringLiteral P, Int W, Int H> PictureOf<P, W, H> -> ClickTarget

# A matrix is an outer array of rows. Keep both simulation steps so
# row-level events and cell paths work just as in two explicit grids.
cls Grid2D:
    Bool unused

# Returns the grid that shows a matrix.
fun<T, Int Columns, Int Rows> matrix_layout(T[Columns][Rows] matrix) -> Grid<1, Grid<Columns>>:
    let layout : Grid<1, Grid<Columns>>
    return layout

# ---- the types of each trait

fun<Text T> is_drawable(Label<T> kind):
    return

fun<Int Width> is_drawable(Paragraph<Width> kind):
    return

fun is_drawable(EnumLabel kind):
    return

fun<Int Count, Face[Count] Faces> is_drawable(Cell<Count, Faces> kind):
    return

fun<StringLiteral Title> is_drawable(Caption<Title> kind):
    return

fun is_drawable(Unseen kind):
    return

fun<Circle C> is_drawable(Ring<C> kind):
    return

fun<Rectangle R> is_drawable(Filled<R> kind):
    return

fun<StringLiteral File, Int Width, Int Height> is_drawable(Picture<File, Width, Height> kind):
    return

fun<StringLiteral Pattern, Int Width, Int Height> is_drawable(PictureOf<Pattern, Width, Height> kind):
    return

fun<StringLiteral Name, Kinds...> is_drawable(Field<Name, Kinds...> kind):
    return

fun<Int Count, StringLiteral[Count] Names> is_drawable(NamedFields<Count, Names> kind):
    return

fun<Kinds...> is_drawable(Fields<Kinds...> kind):
    return

fun<Function F, K, Otherwise...> is_drawable(When<F, K, Otherwise...> kind):
    return

fun<Function F, K> is_drawable(Computed<F, K> kind):
    return

fun<Function F, K, Args...> is_drawable(ComputedFor<F, K, Args...> kind):
    return

fun<Function F, Circle C, K> is_drawable(Disc<F, C, K> kind):
    return

fun<Function F, Stroke S> is_drawable(Polygon<F, S> kind):
    return

fun<K, Otherwise...> is_drawable(OwnerOnly<K, Otherwise...> kind):
    return

fun<Kinds...> is_drawable(Column<Kinds...> kind):
    return

fun<Kinds...> is_drawable(Row<Kinds...> kind):
    return

fun<Int Width, Kinds...> is_drawable(Wrap<Width, Kinds...> kind):
    return

fun<Kinds...> is_drawable(Layers<Kinds...> kind):
    return

fun<Int Columns, Kinds...> is_drawable(Grid<Columns, Kinds...> kind):
    return

fun is_drawable(Grid2D kind):
    return

fun<Kinds...> is_drawable(List<Kinds...> kind):
    return

fun<StringLiteral X, StringLiteral Y, Kinds...> is_drawable(Scatter<X, Y, Kinds...> kind):
    return

fun<Function X, Function Y, Kinds...> is_drawable(Placed<X, Y, Kinds...> kind):
    return

fun<Function F, Kinds...> is_drawable(PlacedAt<F, Kinds...> kind):
    return

fun<StringLiteral Title, K> is_drawable(Titled<Title, K> kind):
    return

fun<Area A, K> is_drawable(Boxed<A, K> kind):
    return

fun<Sizes S, K> is_drawable(Style<S, K> kind):
    return

fun<K> is_drawable(Framed<K> kind):
    return

fun<K> is_drawable(Unmarked<K> kind):
    return

fun<StringLiteral Name, K> is_drawable(Tooltip<Name, K> kind):
    return

fun<Action, Function F> is_drawable(Animation<Action, F> kind):
    return

fun<Int Milliseconds, K> is_drawable(Lasts<Milliseconds, K> kind):
    return

fun<Int Milliseconds, K> is_drawable(Delayed<Milliseconds, K> kind):
    return

fun<StringLiteral Start, StringLiteral End, K> is_drawable(Travels<Start, End, K> kind):
    return

fun<StringLiteral At, Int Pixels, K> is_drawable(Rises<At, Pixels, K> kind):
    return

fun<Function F, K> is_drawable(Follows<F, K> kind):
    return

fun<StringLiteral At, Circle C> is_drawable(Expands<At, C> kind):
    return

fun<StringLiteral Title, Handlers...> is_drawable(Button<Title, Handlers...> kind):
    return

fun<K, Handlers...> is_drawable(WithEvents<K, Handlers...> kind):
    return

fun<Actions...> is_drawable(ActionButtons<Actions...> kind):
    return

fun<Actions...> is_drawable(LegalButtons<Actions...> kind):
    return

fun<Action, Function X, Function Y, K> is_drawable(ActionSpots<Action, X, Y, K> kind):
    return

fun<Action, Function F, K> is_drawable(ActionSpotsAt<Action, F, K> kind):
    return

fun<Drawable K> is_collection_item(K item):
    return

fun is_collection_item(StackAtPoint item):
    return

fun is_collection_item(EveryIndex item):
    return

fun<StringLiteral Name> is_collection_item(Index<Name> item):
    return

fun<Action, Args...> is_event_handler(OnClick<Action, Args...> handler):
    return

fun<Action, Args...> is_event_handler(OnRightClick<Action, Args...> handler):
    return

fun<Action, Args...> is_event_handler(OnHover<Action, Args...> handler):
    return

fun<Handlers...> is_event_handler(Events<Handlers...> handler):
    return

fun<Handlers...> is_event_handler(FirstLegal<Handlers...> handler):
    return

fun<Int N> is_ui_value(PathIndex<Int, N> value):
    return

fun<StringLiteral Name> is_ui_value(Index<Name> value):
    return

fun<Int N> is_ui_value(Constant<N> value):
    return

fun<L, R> is_ui_value(Add<L, R> value):
    return

fun<I, StringLiteral Name> is_ui_value(Get<I, Name> value):
    return

fun<StringLiteral Name> is_ui_value(Selected<Name> value):
    return

fun<Function F, Args...> is_ui_value(Call<F, Args...> value):
    return

fun<UIValue V> is_action_input(V input):
    return

fun is_action_input(Values input):
    return

fun<Int Count, StringLiteral[Count] Names> is_action_input(Choice<Count, Names> input):
    return

fun<Int N> is_collection_index(PathIndex<Int, N> index):
    return

fun<StringLiteral Name> is_collection_index(Index<Name> index):
    return

fun<Drawable K> is_button_face(K face):
    return

fun is_button_face(ActionTitle face):
    return

fun is_behaviour(ClickTarget behaviour):
    return

fun is_behaviour(PassiveWidget behaviour):
    return

fun<Colors C> is_scene_theme(Theme<C> theme):
    return

fun<StringLiteral Name> selection_name(Select<Name> select) -> StringLiteral:
    return Name
