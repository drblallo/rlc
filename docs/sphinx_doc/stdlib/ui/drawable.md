# ui.drawable

What an interface can draw: texts, pictures, buttons, and the widgets that
arrange others. `ui.scene` imports this.

```rlc
import ui.drawable
```

It also imports [`string`](../string.md), [`bounded_arg`](../bounded_arg.md), [`collections.vector`](../collections/vector.md), [`hidden`](../hidden.md), [`ui.scene_theme`](../ui/scene_theme.md), [`ui.collection_item`](../ui/collection_item.md), [`ui.event_handler`](../ui/event_handler.md), [`ui.ui_value`](../ui/ui_value.md).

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

**Satisfied by:** [`ActionButtons`](#actionbuttons), [`ActionSpots`](#actionspots), [`ActionSpotsAt`](#actionspotsat), [`Animation`](#animation), [`Boxed`](#boxed), [`Button`](#button), [`Caption`](#caption), [`Cell`](#cell), [`Column`](#column), [`Computed`](#computed), [`ComputedFor`](#computedfor), [`Delayed`](#delayed), [`Disc`](#disc), [`EnumLabel`](#enumlabel), [`Expands`](#expands), [`Field`](#field), [`Fields`](#fields), [`Filled`](#filled), [`Follows`](#follows), [`Framed`](#framed), [`Grid`](#grid), [`Grid2D`](#grid2d), [`Label`](#label), [`Lasts`](#lasts), [`Layers`](#layers), [`LegalButtons`](#legalbuttons), [`List`](#list), [`NamedFields`](#namedfields), [`OwnerOnly`](#owneronly), [`Paragraph`](#paragraph), [`Picture`](#picture), [`PictureOf`](#pictureof), [`Placed`](#placed), [`PlacedAt`](#placedat), [`Polygon`](#polygon), [`Ring`](#ring), [`Rises`](#rises), [`Row`](#row), [`Scatter`](#scatter), [`Style`](#style), [`Titled`](#titled), [`Tooltip`](#tooltip), [`Travels`](#travels), [`Unmarked`](#unmarked), [`Unseen`](#unseen), [`When`](#when), [`WithEvents`](#withevents), [`Wrap`](#wrap).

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

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

### Paragraph

```rlc
cls<Int Width> Paragraph
```

The shown text, continuing on another line after Width pixels.

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

### EnumLabel

```rlc
cls EnumLabel
```

The name of the member of an enum.

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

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

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

### Caption

```rlc
cls<StringLiteral Title> Caption
```

A fixed text.

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

### Unseen

```rlc
cls Unseen
```

nothing, which takes no space and leaves no gap in a Column or a Row.

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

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

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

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

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

### Picture

```rlc
cls<StringLiteral File, Int Width, Int Height> Picture
```

The picture in File scaled to Width by Height pixels. The renderer is told
in which directory the files are. A file that is missing is drawn as a box
with its name.

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

### PictureOf

```rlc
cls<StringLiteral Pattern, Int Width, Int Height> PictureOf
```

The picture whose file has the shown value in place of {} in Pattern, as in
PictureOf\<"cards/{}.png", 120, 190>: a number, a text, or the name of the
member of an enum.

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

## Parts of the value

### Field

```rlc
cls<StringLiteral Name, Drawable... Kinds> Field:
    Kinds children...
```

The field Name of the value, shown with the kind of its type, or with the
kind given after the name, as in Field\<"turn", Label\<Text{prefix: "turn "}>>.

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

### NamedFields

```rlc
cls<Int Count, StringLiteral[Count] Names> NamedFields
```

The fields Names of the value, in that order, each after its name and
shown with the kind of its type, as in NamedFields\<\["turn", "score"\]>.

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

### Fields

```rlc
cls<Drawable... Kinds> Fields:
    Kinds children...
```

Every field of the value, each after its name and shown with the kind of
its type: Kinds are those kinds, in the order of the fields.

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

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

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

### Computed

```rlc
cls<Function F, Drawable K> Computed:
    K child
```

K showing what F returns, as in Computed\<cards_left, Label\<Text{}>>. There
is nothing while the precondition of F does not hold.

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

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

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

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

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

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

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

### OwnerOnly

```rlc
cls<Drawable K, Drawable... Otherwise> OwnerOnly:
    K child
    Otherwise otherwise...
```

K, only to the player in the field owner of the shown value, or to
everyone when that is -1. The others see the kind after K, or nothing. This
is how a HiddenInformation is shown.

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

## Layout

### Column

```rlc
cls<Drawable... Kinds> Column:
    Kinds children...
```

Children stacked vertically, each showing the whole value.

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

### Row

```rlc
cls<Drawable... Kinds> Row:
    Kinds children...
```

Children side by side, each showing the whole value.

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

### Wrap

```rlc
cls<Int Width, Drawable... Kinds> Wrap:
    Kinds children...
```

Children side by side in lines of at most Width pixels, each showing the
whole value. The elements of a List and the buttons of ActionButtons, of
LegalButtons or of a Row of buttons continue on the next line, as in
Wrap\<300, LegalButtons\<GameWait, GameSail>>. Other children stay whole.

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

### Layers

```rlc
cls<Drawable... Kinds> Layers:
    Kinds children...
```

Children drawn over each other at the same place, the first at the bottom.

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

### Grid

```rlc
cls<Int Columns, CollectionItem... Kinds> Grid:
    Kinds children...
```

The elements of an array in rows of Columns elements, each shown with
the kind of its type, or with the kind given after Columns, as in
Grid\<3, Mark>

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

### Grid2D

```rlc
cls Grid2D
```

A matrix is an outer array of rows. Keep both simulation steps so
row-level events and cell paths work just as in two explicit grids.

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

### List

```rlc
cls<CollectionItem... Kinds> List:
    Kinds children...
```

The elements of a vector or an array stacked vertically, each shown with
the kind of its type, or with the kind given, as in List\<Label\<Text{}>>

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

### Scatter

```rlc
cls<StringLiteral X, StringLiteral Y, CollectionItem... Kinds> Scatter:
    Kinds children...
```

The elements of a vector or an array, each drawn on the square of a grid
at the column and row its fields X and Y hold, so that over a Grid in
Layers they appear on the squares of the grid. As in Grid, a kind given
after Y replaces the kind of the type of the elements.

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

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

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

### PlacedAt

```rlc
cls<Function F, CollectionItem... Kinds> PlacedAt:
    Kinds children...
```

Placed with a single function F, which returns any class with Int or BInt
fields x and y.

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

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

A text before the child, as in Titled\<"turn ", Field\<"turn">>

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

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

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

### Style

```rlc
cls<Sizes S, Drawable K> Style:
    K child
```

The child with other sizes.

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

### Framed

```rlc
cls<Drawable K> Framed:
    K child
```

The child on the background of a button, to click something else than a
Button: WithEvents\<Framed\<Computed\<weapon, Label\<Text{}>>>, OnClick\<GameUse>>.

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

### Unmarked

```rlc
cls<Drawable K> Unmarked:
    K child
```

The child without the marks of what can be clicked now, for a scene where
that is nearly everything. What is selected and what is under the mouse are
still marked.

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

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

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

## Clicks

### Button

```rlc
cls<StringLiteral Title, EventHandler... Handlers> Button:
    Handlers handlers...
```

A button with a title, and what it does.

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

### WithEvents

```rlc
cls<Drawable K, EventHandler... Handlers> WithEvents:
    K child
    Handlers handlers...
```

Inline handlers for a particular occurrence of a widget.

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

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

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

### LegalButtons

```rlc
cls<Actions...> LegalButtons:
    Actions items...
```

The buttons of ActionButtons that are legal, without the others.

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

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

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

### ActionSpotsAt

```rlc
cls<Action, Function F, Drawable K> ActionSpotsAt:
    Action action
    K child
```

ActionSpots with a single function F, which returns any class with Int or
BInt fields x and y.

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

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

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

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

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

### Delayed

```rlc
cls<Int Milliseconds, Drawable K> Delayed:
    K child
```

K that many milliseconds later.

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

### Travels

```rlc
cls<StringLiteral Start, StringLiteral End, Drawable K> Travels:
    K child
```

K centered on the straight line between the pixels in two fields of the
value, of a class with Int fields x and y, and moving along it.

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

### Rises

```rlc
cls<StringLiteral At, Int Pixels, Drawable K> Rises:
    K child
```

K centered at the pixel in a field of the value, and moving up by Pixels, as a
number of points does.

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

### Follows

```rlc
cls<Function F, Drawable K> Follows:
    K child
```

K centered at the pixel that F returns for the value and the progress, from 0
to 1000, which can follow any path.

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

### Expands

```rlc
cls<StringLiteral At, Circle C> Expands
```

A circle around the pixel in a field of the value, which grows from nothing
to the radius of C.

**Satisfies:** [`ButtonFace`](../ui/button_face.md#buttonface), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`Drawable`](#drawable).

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
