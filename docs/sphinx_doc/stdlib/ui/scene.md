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

The most specific rule wins, so these replace the defaults below for the
types they name. A backend, ui.python_classes for pygame or
ui.javascript_classes for a browser canvas, turns the scene into classes
that draw it: each frame the root receives the game, and every container
hands each child its part of it.

```rlc
import ui.scene
```

It also imports [`string`](../string.md), [`bounded_arg`](../bounded_arg.md), [`collections.vector`](../collections/vector.md), [`hidden`](../hidden.md).

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/ui/scene.rl)

## Colors

### Palette

```rlc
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
```

The colors with a name.

**Satisfies:** [`ByteVectorParsable`](../serialization/to_byte_vector.md#bytevectorparsable), [`ByteVectorSerializable`](../serialization/to_byte_vector.md#bytevectorserializable), [`Enum`](../enum_utils.md#enum), [`EnumMembers`](../ui/values.md#enummembers), [`Enumerable`](../enumeration.md#enumerable), [`StringParsable`](../string.md#stringparsable), [`StringSerializable`](../string.md#stringserializable).

### Rgb

```rlc
cls Rgb:
    Int r
    Int g
    Int b
```

A color by its red, green and blue, from 0 to 255.

### Color

```rlc
using Color = Palette | Rgb
```

A color, where `Palette::none` is that of the theme.

## Sizes

### Inherit

```rlc
enum Inherit:
    theme
```

A size, or the size of the theme.

**Satisfies:** [`ByteVectorParsable`](../serialization/to_byte_vector.md#bytevectorparsable), [`ByteVectorSerializable`](../serialization/to_byte_vector.md#bytevectorserializable), [`Enum`](../enum_utils.md#enum), [`EnumMembers`](../ui/values.md#enummembers), [`Enumerable`](../enumeration.md#enumerable), [`StringParsable`](../string.md#stringparsable), [`StringSerializable`](../string.md#stringserializable).

### Size

```rlc
using Size = Inherit | Int
```

A size, or `Inherit::theme` for that of the theme.

### Weight

```rlc
enum Weight:
    theme
    regular
    bold
```

The thickness of a text, or that of the theme.

**Satisfies:** [`ByteVectorParsable`](../serialization/to_byte_vector.md#bytevectorparsable), [`ByteVectorSerializable`](../serialization/to_byte_vector.md#bytevectorserializable), [`Enum`](../enum_utils.md#enum), [`EnumMembers`](../ui/values.md#enummembers), [`Enumerable`](../enumeration.md#enumerable), [`StringParsable`](../string.md#stringparsable), [`StringSerializable`](../string.md#stringserializable).

### Sizes

```rlc
cls Sizes:
    Size cell
    Size font
    Size gap
    StringLiteral face
    Weight weight
    Color color
```

Sizes and font for the widgets of a part of the scene. Backends that draw
pictures read the sizes as pixels, backends that draw characters ignore
them. What is left out is that of the theme, as in
Sizes{cell: 22, gap: 0}. face is a font file, read from where the pictures
are, as "fonts/map.ttf", or the names of fonts of the computer, as
"Georgia, serif", of which the first there is taken. color is that of the
texts.

### Colors

```rlc
cls Colors:
    Color background
    Color text
    Color button
    Color active
    Color secondary
    Color hover
    Color selected
```

The colors of the whole interface: behind it, of its texts, of buttons and
cells, and of the marks of a widget that a click can act on, that a right
click can, under the mouse, and selected. What is left out is that of the
theme.

### Theme

```rlc
cls<Colors C> Theme
```

The colors of a game, as `to_theme` gives them.

**Satisfies:** [`SceneTheme`](#scenetheme).

### to_theme

```rlc
map to_theme -> SceneTheme:
    for<T> T -> Theme<Colors{}>
```

The theme of a game, by its type:

```rl
map to_theme:
    Game -> Theme<Colors{background: black, text: white}>
```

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

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

### Paragraph

```rlc
cls<Int Width> Paragraph
```

The shown text, continuing on another line after Width pixels.

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

### EnumLabel

```rlc
cls EnumLabel
```

The name of the member of an enum.

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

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
enum: the first face for the smallest value. Count is deduced from the
faces, as in Cell\<\[Face{}, Face{text: "X"}\]>.

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

### Caption

```rlc
cls<StringLiteral Title> Caption
```

A fixed text.

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

### Unseen

```rlc
cls Unseen
```

nothing, which takes no space and leaves no gap in a Column or a Row.

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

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

A circle, as in Ring\<Circle{radius: 20, width: 4, color: orange}>

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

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

A rectangle filled with its color, as a table under the other Layers:
Filled\<Rectangle{width: 880, height: 600, color: green}>.

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

### Picture

```rlc
cls<StringLiteral File, Int Width, Int Height> Picture
```

The picture in File scaled to Width by Height pixels. The renderer is told
in which directory the files are. A file that is missing is drawn as a box
with its name.

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

### PictureOf

```rlc
cls<StringLiteral Pattern, Int Width, Int Height> PictureOf
```

The picture whose file has the shown value in place of {} in Pattern, as in
PictureOf\<"cards/{}.png", 120, 190>: a number, a text, or the name of the
member of an enum.

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

## What can be put inside what

The classes below say what they take: a `cls<Drawable... Kinds> Column` takes
widgets, and anything else is an error where the column is written. The maps
say what their rules give: those of `map to_scene -> Drawable` give widgets.

### Drawable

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

**Satisfied by:** [`ActionButtons`](#actionbuttons), [`ActionSpots`](#actionspots), [`ActionSpotsAt`](#actionspotsat), [`Animation`](#animation), [`Boxed`](#boxed), [`Button`](#button), [`Caption`](#caption), [`Cell`](#cell), [`Column`](#column), [`Computed`](#computed), [`ComputedFor`](#computedfor), [`Delayed`](#delayed), [`Disc`](#disc), [`EnumLabel`](#enumlabel), [`Expands`](#expands), [`Field`](#field), [`Fields`](#fields), [`Filled`](#filled), [`Follows`](#follows), [`Framed`](#framed), [`Grid`](#grid), [`Grid2D`](#grid2d), [`Label`](#label), [`Lasts`](#lasts), [`Layers`](#layers), [`LegalButtons`](#legalbuttons), [`List`](#list), [`NamedFields`](#namedfields), [`OwnerOnly`](#owneronly), [`Paragraph`](#paragraph), [`Picture`](#picture), [`PictureOf`](#pictureof), [`Placed`](#placed), [`PlacedAt`](#placedat), [`Polygon`](#polygon), [`Ring`](#ring), [`Rises`](#rises), [`Row`](#row), [`Scatter`](#scatter), [`Style`](#style), [`Titled`](#titled), [`Tooltip`](#tooltip), [`Travels`](#travels), [`Unmarked`](#unmarked), [`Unseen`](#unseen), [`When`](#when), [`WithEvents`](#withevents), [`Wrap`](#wrap).

### CollectionItem

```rlc
trait<T> CollectionItem:
    fun is_collection_item(T item)
```

What a `Grid`, a `List` and the others that show a collection take: the
widget of the elements, and before it `StackAtPoint`, `EveryIndex` or an
`Index`.

**Satisfied by:** [`ActionButtons`](#actionbuttons), [`ActionSpots`](#actionspots), [`ActionSpotsAt`](#actionspotsat), [`Animation`](#animation), [`Boxed`](#boxed), [`Button`](#button), [`Caption`](#caption), [`Cell`](#cell), [`Column`](#column), [`Computed`](#computed), [`ComputedFor`](#computedfor), [`Delayed`](#delayed), [`Disc`](#disc), [`EnumLabel`](#enumlabel), [`EveryIndex`](#everyindex), [`Expands`](#expands), [`Field`](#field), [`Fields`](#fields), [`Filled`](#filled), [`Follows`](#follows), [`Framed`](#framed), [`Grid`](#grid), [`Grid2D`](#grid2d), [`Index`](#index), [`Label`](#label), [`Lasts`](#lasts), [`Layers`](#layers), [`LegalButtons`](#legalbuttons), [`List`](#list), [`NamedFields`](#namedfields), [`OwnerOnly`](#owneronly), [`Paragraph`](#paragraph), [`Picture`](#picture), [`PictureOf`](#pictureof), [`Placed`](#placed), [`PlacedAt`](#placedat), [`Polygon`](#polygon), [`Ring`](#ring), [`Rises`](#rises), [`Row`](#row), [`Scatter`](#scatter), [`StackAtPoint`](#stackatpoint), [`Style`](#style), [`Titled`](#titled), [`Tooltip`](#tooltip), [`Travels`](#travels), [`Unmarked`](#unmarked), [`Unseen`](#unseen), [`When`](#when), [`WithEvents`](#withevents), [`Wrap`](#wrap).

### EventHandler

```rlc
trait<T> EventHandler:
    fun is_event_handler(T handler)
```

What the mouse does, as `OnClick`.

**Satisfied by:** [`Events`](#events), [`FirstLegal`](#firstlegal), [`OnClick`](#onclick), [`OnHover`](#onhover), [`OnRightClick`](#onrightclick).

### UIValue

```rlc
trait<T> UIValue:
    fun is_ui_value(T value)
```

A number that the interface gives to an action or to a function: a
`Constant`, the position of what is clicked, what is `Selected`.

**Satisfied by:** [`Add`](#add), [`Call`](#call), [`Constant`](#constant), [`Get`](#get), [`Index`](#index), [`Selected`](#selected).

### ActionInput

```rlc
trait<T> ActionInput:
    fun is_action_input(T input)
```

What a rule of `input` gives: a `UIValue`, or `Values` or a `Choice` to have a
button for each value.

**Satisfied by:** [`Add`](#add), [`Call`](#call), [`Choice`](#choice), [`Constant`](#constant), [`Get`](#get), [`Index`](#index), [`Selected`](#selected), [`Values`](#values).

### CollectionIndex

```rlc
trait<T> CollectionIndex:
    fun is_collection_index(T index)
```

The position of an element: the `I` that `for<I> Game.units[I]` captures, or
an `Index`.

**Satisfied by:** [`Index`](#index).

### ButtonFace

```rlc
trait<T> ButtonFace:
    fun is_button_face(T face)
```

What a rule of `button_face` gives: a widget, or an `ActionTitle`.

**Satisfied by:** [`ActionButtons`](#actionbuttons), [`ActionSpots`](#actionspots), [`ActionSpotsAt`](#actionspotsat), [`ActionTitle`](#actiontitle), [`Animation`](#animation), [`Boxed`](#boxed), [`Button`](#button), [`Caption`](#caption), [`Cell`](#cell), [`Column`](#column), [`Computed`](#computed), [`ComputedFor`](#computedfor), [`Delayed`](#delayed), [`Disc`](#disc), [`EnumLabel`](#enumlabel), [`Expands`](#expands), [`Field`](#field), [`Fields`](#fields), [`Filled`](#filled), [`Follows`](#follows), [`Framed`](#framed), [`Grid`](#grid), [`Grid2D`](#grid2d), [`Label`](#label), [`Lasts`](#lasts), [`Layers`](#layers), [`LegalButtons`](#legalbuttons), [`List`](#list), [`NamedFields`](#namedfields), [`OwnerOnly`](#owneronly), [`Paragraph`](#paragraph), [`Picture`](#picture), [`PictureOf`](#pictureof), [`Placed`](#placed), [`PlacedAt`](#placedat), [`Polygon`](#polygon), [`Ring`](#ring), [`Rises`](#rises), [`Row`](#row), [`Scatter`](#scatter), [`Style`](#style), [`Titled`](#titled), [`Tooltip`](#tooltip), [`Travels`](#travels), [`Unmarked`](#unmarked), [`Unseen`](#unseen), [`When`](#when), [`WithEvents`](#withevents), [`Wrap`](#wrap).

### Behaviour

```rlc
trait<T> Behaviour:
    fun is_behaviour(T behaviour)
```

Whether a widget takes the clicks on it: `ClickTarget` or `PassiveWidget`.

**Satisfied by:** [`ClickTarget`](#clicktarget), [`PassiveWidget`](#passivewidget).

### SceneTheme

```rlc
trait<T> SceneTheme:
    fun is_scene_theme(T theme)
```

The colors and the sizes of a scene, which is a `Theme`.

**Satisfied by:** [`Theme`](#theme).

### Selection

```rlc
trait<T> Selection:
    fun selection_name(T select) -> StringLiteral
```

What `OnHover` stores, which is a `Select`.

**Satisfied by:** [`Select`](#select).

## Parts of the value

### Field

```rlc
cls<StringLiteral Name, Drawable... Kinds> Field:
    Kinds children...
```

The field Name of the value, shown with the kind of its type, or with the
kind given after the name, as in Field\<"turn", Label\<Text{prefix: "turn "}>>.

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

### NamedFields

```rlc
cls<Int Count, StringLiteral[Count] Names> NamedFields
```

The fields Names of the value, in that order, each after its name and
shown with the kind of its type, as in NamedFields\<\["turn", "score"\]>.

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

### Fields

```rlc
cls<Drawable... Kinds> Fields:
    Kinds children...
```

Every field of the value, each after its name and shown with the kind of
its type: Kinds are those kinds, in the order of the fields.

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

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

K while F returns true, and otherwise the kind after it, or nothing, as in
When\<is_over, Label\<Text{method: "winner"}>>.

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

### Computed

```rlc
cls<Function F, Drawable K> Computed:
    K child
```

K showing what F returns, as in Computed\<cards_left, Label\<Text{}>>. There
is nothing while the precondition of F does not hold.

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

### ComputedFor

```rlc
cls<Function F, Drawable K, UIValue... Args> ComputedFor:
    K child
    Args args...
```

K showing what F returns for the game and Args, which are arguments of a
click, as Selected\<Name>. F takes the game followed by Ints. There is
nothing while nothing is selected, or while the precondition of F does not
hold, so this is a card of the selected unit:

```rl
ComputedFor<unit_card, Card, Selected<"unit">>
```

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

### Disc

```rlc
cls<Function F, Circle C, Drawable K> Disc:
    K child
```

The circle C with K at its center. Its radius in pixels is what F returns
instead of that of C, as in.

```rl
Disc<base_radius, Circle{color: blue}, Label<Text{method: "wounds"}>>
```

As a Computed, it is not shown while the precondition of F does not hold.

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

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

The shape whose corners F returns, drawn as S says. F returns a Vector or an array of any
class with Int or BInt fields x and y, in the order of the border. They are
pixels from the top left corner of what holds the shape, which takes no
space there, or from its place in a PlacedAt:

```rl
Layers<Table, Computed<lakes, PlacedAt<lake_at, Polygon<shore, Stroke{color: blue}>>>>
```

As a Computed, it is not shown while the precondition of F does not hold.

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

### OwnerOnly

```rlc
cls<Drawable K, Drawable... Otherwise> OwnerOnly:
    K child
    Otherwise otherwise...
```

K, only to the player in the field owner of the shown value, or to
everyone when that is -1. The others see the kind after K, or nothing. This
is how a HiddenInformation is shown.

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

## Layout

### Column

```rlc
cls<Drawable... Kinds> Column:
    Kinds children...
```

Children stacked vertically, each showing the whole value.

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

### Row

```rlc
cls<Drawable... Kinds> Row:
    Kinds children...
```

Children side by side, each showing the whole value.

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

### Wrap

```rlc
cls<Int Width, Drawable... Kinds> Wrap:
    Kinds children...
```

Children side by side in lines of at most Width pixels, each showing the
whole value. The elements of a List and the buttons of ActionButtons, of
LegalButtons or of a Row of buttons continue on the next line, as in
Wrap\<300, LegalButtons\<GameWait, GameSail>>. Other children stay whole.

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

### Layers

```rlc
cls<Drawable... Kinds> Layers:
    Kinds children...
```

Children drawn over each other at the same place, the first at the bottom.

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

### Grid

```rlc
cls<Int Columns, CollectionItem... Kinds> Grid:
    Kinds children...
```

The elements of an array in rows of Columns elements, each shown with
the kind of its type, or with the kind given after Columns, as in
Grid\<3, Mark>

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

### List

```rlc
cls<CollectionItem... Kinds> List:
    Kinds children...
```

The elements of a vector or an array stacked vertically, each shown with
the kind of its type, or with the kind given, as in List\<Label\<Text{}>>

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

### Scatter

```rlc
cls<StringLiteral X, StringLiteral Y, CollectionItem... Kinds> Scatter:
    Kinds children...
```

The elements of a vector or an array, each drawn on the square of a grid
at the column and row its fields X and Y hold, so that over a Grid in
Layers they appear on the squares of the grid. As in Grid, a kind given
after Y replaces the kind of the type of the elements.

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

### Placed

```rlc
cls<Function X, Function Y, CollectionItem... Kinds> Placed:
    Kinds children...
```

The elements of a vector or an array, each centered at the pixel that the
functions X and Y give, from the game and the position of the element in
the collection. As a Scatter it takes no space, so that it lies over a
picture in Layers. Elements at the same pixel are put side by side, and an
element is not shown while the precondition of X or Y does not hold.

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

### PlacedAt

```rlc
cls<Function F, CollectionItem... Kinds> PlacedAt:
    Kinds children...
```

Placed with a single function F, which returns any class with Int or BInt
fields x and y.

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

### StackAtPoint

```rlc
cls StackAtPoint
```

Before the kind of a Placed or a PlacedAt, draws the elements at the same
pixel over each other, as in Placed\<x, y, StackAtPoint, Token>.

**Satisfies:** [`CollectionItem`](#collectionitem).

### EveryIndex

```rlc
cls EveryIndex
```

Before the kind of a Placed or a PlacedAt, gives its functions the index
of each enclosing collection too, outermost first. In
PlacedAt\<model_at, EveryIndex, Token> on the models of the units of a game,
model_at takes the game, the number of the unit and that of the model.

**Satisfies:** [`CollectionItem`](#collectionitem).

## Decoration

### Titled

```rlc
cls<StringLiteral Title, Drawable K> Titled:
    K child
```

A text before the child, as in Titled\<"turn ", Field\<"turn">>

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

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

A child in a rectangle, as in Boxed\<Area{width: 300, padding: 8}, K>

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

### Style

```rlc
cls<Sizes S, Drawable K> Style:
    K child
```

The child with other sizes.

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

### Framed

```rlc
cls<Drawable K> Framed:
    K child
```

The child on the background of a button, to click something else than a
Button: WithEvents\<Framed\<Computed\<weapon, Label\<Text{}>>>, OnClick\<GameUse>>.

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

### Unmarked

```rlc
cls<Drawable K> Unmarked:
    K child
```

The child without the marks of what can be clicked now, for a scene where
that is nearly everything. What is selected and what is under the mouse are
still marked.

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

### Tooltip

```rlc
cls<StringLiteral Name, Drawable K> Tooltip:
    K child
```

The child beside the mouse and over everything else, while the mouse rests on
a widget that has OnHover\<Select\<Name>, ...>. It takes no space and no clicks.
A card of the unit under the mouse is:

```rl
Tooltip<"looked", ComputedFor<unit_card, Card, Selected<"looked">>>
```

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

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

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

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
nothing in it lasts any more, and what is not in a Lasts is not shown.

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

### Delayed

```rlc
cls<Int Milliseconds, Drawable K> Delayed:
    K child
```

K that many milliseconds later.

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

### Travels

```rlc
cls<StringLiteral Start, StringLiteral End, Drawable K> Travels:
    K child
```

K centered on the straight line between the pixels in two fields of the
value, of a class with Int fields x and y, and moving along it.

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

### Rises

```rlc
cls<StringLiteral At, Int Pixels, Drawable K> Rises:
    K child
```

K centered at the pixel in a field of the value, and moving up by Pixels, as a
number of points does.

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

### Follows

```rlc
cls<Function F, Drawable K> Follows:
    K child
```

K centered at the pixel that F returns for the value and the progress, from 0
to 1000, which can follow any path.

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

### Expands

```rlc
cls<StringLiteral At, Circle C> Expands
```

A circle around the pixel in a field of the value, which grows from nothing
to the radius of C.

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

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

## Helpers for backends

```rlc
fun is_internal(StringLiteral name) -> Bool
```

The frame of an action keeps where it resumes in a field the scene does
not show, as to_observation_tensor does.

```rlc
fun<R> has_field(R value, StringLiteral wanted) -> Bool
```

Whether a value has a field with a name.

## Input

### PathIndex

```rlc
cls<T, Int N> PathIndex
```

A collection supplies integer bindings to its descendants. One index is
the flat position, two on a Grid are column and row respectively.
A subscript captured in a path pattern is the flat simulation index.
Its position counts enclosing collections, independently of UI bindings.

### PathField

```rlc
cls<StringLiteral Name> PathField
```

A field step of a path, as path_steps gives it.

**Satisfies:** [`FieldStep`](../ui/widget_classes.md#fieldstep).

### Index

```rlc
cls<StringLiteral Name> Index
```

The position of the widget in the collection that names it `Name`, as an
argument of an event.

**Satisfies:** [`ActionInput`](#actioninput), [`CollectionIndex`](#collectionindex), [`CollectionItem`](#collectionitem), [`UIIndex`](../ui/bindings.md#uiindex), [`UIValue`](#uivalue).

### OnClick

```rlc
cls<Action, UIValue... Args> OnClick:
    Args args...
```

Makes an action when the widget is clicked. The arguments of the action come
from `Args`.

**Satisfies:** [`EventHandler`](#eventhandler).

### OnRightClick

```rlc
cls<Action, UIValue... Args> OnRightClick:
    Args args...
```

Makes an action when the widget is clicked with the right button.

**Satisfies:** [`EventHandler`](#eventhandler).

### OnHover

```rlc
cls<Selection Action, UIValue... Args> OnHover:
    Args args...
```

A Select that is made as soon as the mouse is over the widget, and stays
until it is over another one, as in OnHover\<Select\<"looked">, I>.

**Satisfies:** [`EventHandler`](#eventhandler).

### Events

```rlc
cls<EventHandler... Handlers> Events:
    Handlers handlers...
```

The events of a widget, as `OnClick` and `OnRightClick`.

**Satisfies:** [`EventHandler`](#eventhandler).

### FirstLegal

```rlc
cls<EventHandler... Handlers> FirstLegal:
    Handlers handlers...
```

Clicks that share a button, of which the first that is legal is made. The
order is that of the list:

```rl
FirstLegal<OnClick<GameMoveTo, X, Y>, OnClick<GameDeployAt, X, Y>>
```

**Satisfies:** [`EventHandler`](#eventhandler).

### ActionFrom

```rlc
cls<Function F> ActionFrom
```

The action that a function returns, for a click that means a different action
from time to time. The function takes the game followed by Int arguments, and
returns an action of the game or an AnyGameAction. It is called to know
whether the click is legal, so it must leave the game as it is: the interface
applies the action.

### Button

```rlc
cls<StringLiteral Title, EventHandler... Handlers> Button:
    Handlers handlers...
```

A button with a title, and what it does.

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

### events

```rlc
map events -> EventHandler:
    for<T> T -> Events<>
```

The events of each type of the game. A program adds rules to make what it
shows clickable.

### WithEvents

```rlc
cls<Drawable K, EventHandler... Handlers> WithEvents:
    K child
    Handlers handlers...
```

Inline handlers for a particular occurrence of a widget.

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

### Constant

```rlc
cls<Int N> Constant
```

Integer expressions in positional event arguments.

**Satisfies:** [`ActionInput`](#actioninput), [`UIValue`](#uivalue).

### Add

```rlc
cls<UIValue L, UIValue R> Add:
    L left
    R right
```

The sum of two arguments.

**Satisfies:** [`ActionInput`](#actioninput), [`UIValue`](#uivalue).

### Get

```rlc
cls<CollectionIndex I, StringLiteral Name> Get:
    I index
```

The collection element corresponding to I, even inside a child widget.

**Satisfies:** [`ActionInput`](#actioninput), [`UIValue`](#uivalue).

### Select

```rlc
cls<StringLiteral Name> Select
```

A click that selects instead of acting on the game: OnClick\<Select\<Name>,
I> stores the value of I under Name in the state of the interface, and
the widget is drawn as selected while it holds that value. Clicking it
again clears the selection. Selected\<Name> passes the value to an action,
as in OnRightClick\<GameShoot, Selected\<"unit">, I>, which is not legal
while nothing is selected.

**Satisfies:** [`Selection`](#selection).

#### Functions on Select

```rlc
fun<StringLiteral Name> selection_name(Select<Name> select) -> StringLiteral
```

### Selected

```rlc
cls<StringLiteral Name> Selected
```

The value that a click stored with `Select<Name>`, as an argument of an
event.

**Satisfies:** [`ActionInput`](#actioninput), [`UIValue`](#uivalue).

### Call

```rlc
cls<Function F, UIValue... Args> Call:
    Args args...
```

What the exported function F returns for the game and the arguments, as
in OnClick\<GamePlaceBlip, Call\<spawn_index, X, Y>>. F takes the game
followed by Int arguments and returns an Int. The click is not legal when
the precondition of F does not hold, or when the action rejects the
result, as a BInt does with a number out of its bounds.

**Satisfies:** [`ActionInput`](#actioninput), [`UIValue`](#uivalue).

## Buttons made from actions

### ActionButtons

```rlc
cls<Actions...> ActionButtons:
    Actions items...
```

A row of buttons for Actions, titled after them: ActionButtons\<GameEndMove>
is a button "End move". The rules of input tell where the arguments of an
action come from. One of them can be a choice between values, which makes
a button for each value: with an enum argument, ActionButtons\<GameTurn>
makes the buttons "Turn left", "Turn right" and so on.

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

### LegalButtons

```rlc
cls<Actions...> LegalButtons:
    Actions items...
```

The buttons of ActionButtons that are legal, without the others.

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

### ActionTitle

```rlc
cls ActionTitle
```

What the button of an action shows instead of its title. The kind shows the
action, so that Field\<"card", ...> shows the argument the button stands
for.

```rl
map button_face:
    GameWait -> Caption<"Stay in the harbor">
    GamePlay -> Field<"card", PictureOf<"cards/{}.png", 120, 190>>
```

**Satisfies:** [`ButtonFace`](#buttonface).

### button_face

```rlc
map button_face -> ButtonFace:
    for<T> T -> ActionTitle
```

What the buttons of each action show.

### ActionSpots

```rlc
cls<Action, Function X, Function Y, Drawable K> ActionSpots:
    Action action
    K child
```

A target for each legal Action, with every value of the arguments that the
rules of input do not give. Each is centered at the pixel that the
functions X and Y give from the game and the arguments of the action, as
Ints, and those at the same pixel are put side by side. K is what a target
looks like, and what marks it under the mouse. It shows the action, as the
kinds of button_face do:

```rl
ActionSpots<GameMove, spot_x, spot_y, Ring<Circle{radius: 20, width: 4}>>
```

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

### ActionSpotsAt

```rlc
cls<Action, Function F, Drawable K> ActionSpotsAt:
    Action action
    K child
```

ActionSpots with a single function F, which returns any class with Int or
BInt fields x and y.

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

### Values

```rlc
cls Values
```

A button for each value of an argument, titled with the names of the
members of an enum, "no" and "yes" for a Bool, or the numbers of a BInt.

**Satisfies:** [`ActionInput`](#actioninput), [`UIChoice`](../ui/bindings.md#uichoice).

### Choice

```rlc
cls<Int Count, StringLiteral[Count] Names> Choice
```

As Values, titled with Names, one for each value from the smallest, as in
Choice\<\["left", "right"\]> for a BInt\<0, 2>.

**Satisfies:** [`ActionInput`](#actioninput), [`UIChoice`](../ui/bindings.md#uichoice).

### input

```rlc
map input -> ActionInput:
    for<T> T -> Values
```

Where ActionButtons takes the argument of an action from, by its type or
by its path in the action: a Values, a Choice, or what OnClick takes.

```rl
map input:
    UnitId -> Selected<"unit">
    GameHeal.amount -> Constant<1>
```

An argument that is a class receives the numbers in its fields, in order. A
rule for the class gives its only number, as UnitId above, and the fields of
one without a rule have rules of their own, as GameMove.position.x.

### simulation_events

```rlc
map simulation_events -> EventHandler:
    for<T> T -> Events<>
```

Simulation events propagate to the first compatible kind on each branch.

### ClickTarget

```rlc
cls ClickTarget
```

What `behaviours` gives for the widgets that take a click.

**Satisfies:** [`Behaviour`](#behaviour).

### PassiveWidget

```rlc
cls PassiveWidget
```

What `behaviours` gives for the widgets that leave the click to those around
them.

**Satisfies:** [`Behaviour`](#behaviour).

### behaviours

```rlc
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
```

Whether each kind takes the clicks on it.

### Grid2D

```rlc
cls Grid2D
```

A matrix is an outer array of rows. Keep both simulation steps so
row-level events and cell paths work just as in two explicit grids.

**Satisfies:** [`ButtonFace`](#buttonface), [`CollectionItem`](#collectionitem), [`Drawable`](#drawable).

### Functions

```rlc
fun<T, Int Columns, Int Rows> matrix_layout(
    T[Columns][Rows] matrix
) -> Grid<1, Grid<Columns>>
```

Returns the grid that shows a matrix.
