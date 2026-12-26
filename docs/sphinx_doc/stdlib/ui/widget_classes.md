# ui.widget_classes

Writes the interface of a game as classes, one for each distinct widget,
in the language L of a backend: ui/python_classes.rl for pygame and
ui/javascript_classes.rl for a browser canvas.

Each kind of the scene (see ui/drawable.rl) decides here what its widget
shows: its children and the fields each child receives, the faces of a
cell, the text of a label, and what a click does. The backend writes that
as a class of its language, with one template for each kind.

A class is declared once for each distinct body. Two places of the scene
that produce the same body share it, so the cells of a board are one
class, while a cell that is clickable differs from one that is not.

A widget is built with indices, the positions of the elements of the
enclosing collections, outermost first. The PathIndex\<Int, N> that a
simulation_events rule captures is the index N.

```rlc
import ui.widget_classes
```

It also imports [`string`](../string.md), [`range`](../range.md), [`ui.bindings`](../ui/bindings.md), [`ui.scene`](../ui/scene.md), [`ui.values`](../ui/values.md), [`collections.vector`](../collections/vector.md), [`bounded_arg`](../bounded_arg.md), [`action`](../action.md).

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/ui/widget_classes.rl)

## Child

```rlc
cls Child:
    String attribute
    String name
    String access
```

A child as its parent holds it: the attribute that holds it, its class,
and the fields that lead from the value of the parent to its own, as
"turn_count.value", or "" for the same value.

## Emitted

```rlc
cls Emitted:
    Child child
    Bool pending
    String base
    String body
    # a text that names the class better than its path, as "End move"
    String caption
```

A widget: its class, declared, or still to declare with base and body.

## Emitter

```rlc
cls<G, L> Emitter:
    L language
    UIScope<G> scope
    # the declared classes, children first
    String module
    Vector<String> keys
    Vector<String> names
    # what each name was made from, to number the next one
    Vector<String> suggestions
    # the element of each enclosing collection, as the language reads it
    # from the root, and its Int and BInt fields, which Get reads
    Vector<String> elements
    Vector<Vector<String>> element_fields
```

### Functions on Emitter

```rlc
fun<G, Language L> named(Emitter<G, L> out, String name) -> Bool
```

```rlc
fun<G, Language L> declare(
    Emitter<G, L> out,
    Emitted widget,
    String suggested,
    String doc
) -> Emitted
```

The class of widget: an existing class with the same base and body, or a
new one named suggested.

```rlc
fun<G, Language L> argument(
    Emitter<G, L> out,
    StringLiteral location,
    BindingExpression expr
) -> String
```

The code of an argument of a click, whose event errors point at.

```rlc
fun<G, Language L> terms_code(
    Emitter<G, L> out,
    StringLiteral location,
    BindingExpression expr,
    Int begin,
    Int end
) -> String
```

The sum of the terms of expr from begin to end: constants, indices a path
captured, fields of the elements it captured, the value of a selection or
what a function returns.

```rlc
fun<G, Language L> clicks_of(Emitter<G, L> out, Vector<ResolvedClick> clicks) -> String
```

The buttons of a widget and the method that builds what a click does,
followed by the method that tells whether it is selected when a click
selects it.

```rlc
fun<G, Language L> button_class(
    Emitter<G, L> out,
    String title,
    Vector<ResolvedClick> clicks,
    String doc
) -> Emitted
```

A button showing title that makes clicks, declared under a name made of
the title.

```rlc
fun<G, Language L, A> append_buttons(
    Emitter<G, L> out,
    A action,
    Vector<Emitted> widgets
)
fun<G, Language L, A, C> append_buttons(
    Emitter<G, L> out,
    A action,
    C path,
    String doc,
    Vector<Emitted> widgets
)
```

```rlc
fun<G, Language L, Function X, Function Y> position_code(
    Emitter<G, L> out,
    Call<X> x,
    Call<Y> y,
    Vector<String> arguments
) -> String
```

The pixel that X and Y give from the game and arguments.

```rlc
fun<G, Language L, Function F> position_code(
    Emitter<G, L> out,
    Call<F> position,
    Vector<String> arguments
) -> String
```

The pixel that F gives from the game and arguments.

```rlc
fun<G, Language L> click_arguments(
    Emitter<G, L> out,
    ResolvedClick click
) -> Vector<String>
fun<G, Language L, A, K> spots_widget(
    Emitter<G, L> out,
    A action,
    K kind,
    ActionValues values,
    String position
) -> Emitted
fun<G, Language L> titled(Emitter<G, L> out, String title, Child child) -> Emitted
```

```rlc
fun<G, Language L, V, Function F> asks_game(
    Emitter<G, L> out,
    V value,
    Call<F> asked
) -> Bool
```

Whether F takes the whole game instead of the shown value.

```rlc
fun<G, Language L> one_or_other(
    Emitter<G, L> out,
    StringLiteral name,
    Vector<Child> children
) -> Vector<Child>
```

The children of a kind that shows the first or the second.

```rlc
fun<G, Language L, V> check_pixel_field(
    Emitter<G, L> out,
    V value,
    StringLiteral wanted
)
```

Reports a field named wanted that is missing from value or is not a pixel.

## Functions

```rlc
fun widget_class(String base, String body, String attribute) -> Emitted
```

## Names

### PathSteps

```rlc
cls<Steps...> PathSteps:
    Steps steps...
```

### FieldStep

```rlc
trait<T> FieldStep:
    fun step_name(T step) -> StringLiteral
```

**Satisfied by:** [`PathField`](../ui/collection_index.md#pathfield).

### Functions

```rlc
fun upper(Byte c) -> Byte
fun lower(Byte c) -> Byte
```

```rlc
fun camel_case(String text) -> String
```

EndMove for "End move" or "end_move"

```rlc
fun snake_case(String text) -> String
```

end_move for "End move"

```rlc
fun short_name(StringLiteral name) -> String
```

The name of a type up to its template arguments: Cell for Cell\<3, \[...\]>

```rlc
fun steps_type(type P) -> type
fun<StringLiteral Name> step_name(PathField<Name> step) -> StringLiteral
```

```rlc
fun<P> path_name(P path) -> String
```

BoardSlots for Game.board.slots\[i0\]\[i1\], the root type without fields.

```rlc
fun<P> path_text(P path) -> String
```

Game.board.slots\[i0\]\[i1\]

```rlc
fun joined(String first, String second) -> String
```

"turn_count.value" for the field turn_count followed by value.

## The language of a backend

### Language

```rlc
trait<L> Language:
    fun root_value(L language) -> String
    fun index_value(L language, Int position) -> String
    fun array_element(L language, String array, String index) -> String
    fun vector_element(L language, String vector, String index) -> String
    fun read_number(L language, String value) -> String
    fun class_text(L language, String name, String base, String doc, String body) -> String
    fun class_separator(L language) -> String
    fun module_text(L language, String declared, Child root, String theme) -> String
    fun theme_body(L language, Colors colors) -> String
    fun label_body(L language, String source, StringLiteral prefix, StringLiteral method, StringLiteral suffix) -> String
    fun paragraph_body(L language, Int width) -> String
    fun cell_body(L language, Vector<Face> faces, Int first) -> String
    fun button_body(L language, String title) -> String
    fun enum_body(L language, Vector<String> names) -> String
    fun container_body(L language, Vector<Child> children) -> String
    fun titled_body(L language, String title, Child child) -> String
    fun tooltip_body(L language, String name, Vector<Child> children) -> String
    fun styled_body(L language, Sizes sizes, Vector<Child> children) -> String
    fun boxed_body(L language, Area area, Vector<Child> children) -> String
    fun result_body(L language, String name, Vector<String> arguments, Vector<Child> children) -> String
    fun grid_body(L language, Int columns, Int count, Child item) -> String
    fun list_body(L language, Child item) -> String
    fun scatter_body(L language, String x, String y, Child item) -> String
    fun click_body(L language, ResolvedClick click, Vector<String> arguments, Vector<Bool> optional) -> String
    fun clicks_body(L language, Vector<Int> buttons, Vector<String> clicks) -> String
    fun first_legal_body(L language, Vector<Int> buttons, Vector<String> clicks) -> String
    fun selection_method(L language, String name, String value) -> String
    fun selection_value(L language, String name) -> String
    fun function_call(L language, String name, Vector<String> arguments) -> String
    fun pixel_call(L language, String name, Vector<String> arguments) -> String
    fun pair(L language, String x, String y) -> String
    fun viewer_value(L language) -> String
    fun choice_value(L language, Int position) -> String
    fun ring_body(L language, Circle circle) -> String
    fun filled_body(L language, Rectangle rectangle) -> String
    fun picture_body(L language, StringLiteral file, Int width, Int height, Vector<String> names) -> String
    fun wrap_body(L language, Int width, Vector<Child> children) -> String
    fun asking_body(L language, StringLiteral function, Bool whole_game, Bool viewer, Vector<Child> children) -> String
    fun disc_body(L language, Circle circle, StringLiteral function, Bool whole_game, Bool viewer, Vector<Child> children) -> String
    fun polygon_body(L language, Stroke stroke, StringLiteral function, Bool whole_game, Bool viewer, Vector<Child> children) -> String
    fun placed_body(L language, Bool stack, String position, Child item) -> String
    fun animation_body(L language, String action, StringLiteral function, Bool many, Child item) -> String
    fun timed_body(L language, Int milliseconds, Vector<Child> children) -> String
    fun travels_body(L language, StringLiteral start, StringLiteral end, Vector<Child> children) -> String
    fun rises_body(L language, StringLiteral at, Int pixels, Vector<Child> children) -> String
    fun follows_body(L language, StringLiteral function, Vector<Child> children) -> String
    fun expands_body(L language, StringLiteral at, Circle circle) -> String
    fun spots_body(L language, String action, Vector<Int> lows, Vector<Int> highs, Child item) -> String
    fun spot_body(L language, String position, Child content) -> String
    fun face_body(L language, Child content, StringLiteral action, String field, ArgumentBounds bounds, Int value) -> String
```

What a backend writes for each kind, and how it reads the game. In
click_body, optional tells which arguments can be missing, as a selection
is while nothing is selected. function_call calls a function of the game
with the game and arguments, and is missing when it cannot be called or
one of them is missing. selection_method is the method of a
widget a Select click selects, which tells whether the selection name
holds value, and selection_value the value selected under name.
choice_value is the value of a free argument that a target of ActionSpots
stands for. asking_body is a widget that shows its children by what a
function returns for the value, or for the whole game. face_body is a
button showing content, a widget that receives action, whose argument field
has the value of the button when field is not empty.

**Satisfied by:** [`JavaScript`](../ui/javascript_classes.md#javascript), [`Python`](../ui/python_classes.md#python).

## Traversal

### ClassKind

```rlc
trait<G, L, V, P, K> ClassKind:
    fun widget_of(K kind, V value, Emitter<G, L> out, String expr, P pending) -> Emitted
```

### ThemeKind

```rlc
trait<L, K> ThemeKind:
    fun theme_text(K theme, L language) -> String
```

### Functions

```rlc
fun<T, Language L> widget_classes(T game, L language) -> String
```

The module of the classes of the interface of game.

```rlc
fun<Language L, K> theme_of(L language, K theme) -> String
fun<Language L, Colors C> theme_text(Theme<C> theme, L language) -> String
```

```rlc
fun<T, G, Language L, C, P> class_widget(
    T value,
    Emitter<G, L> out,
    String expr,
    Cursor<C, P> pending
) -> Emitted
```

Expr is the value as the language reads it from the root, which the
arguments of clicks that read fields of elements need.

```rlc
fun<K, V, G, Language L, C, P> class_simulation(
    K kind,
    V value,
    Emitter<G, L> out,
    String expr,
    Cursor<C, P> pending
) -> Emitted
```

Enter a new simulation value even when an explicit child overrides to_scene.

```rlc
fun<V, K, G, Language L, C, P> class_kind(
    K kind,
    V value,
    Emitter<G, L> out,
    String expr,
    Cursor<C, P> pending
) -> Emitted
```

The widget of kind with the clicks on it, declared under a name made of
its caption or the path it shows, and its kind.

```rlc
fun<Ctx, V, K, G, Language L, P> class_child(
    K kind,
    V value,
    Emitter<G, L> out,
    String expr,
    Cursor<Ctx, P> pending
) -> Emitted
```

## Clicks

```rlc
fun can_be_missing(BindingExpression expr) -> Bool
```

Whether the argument has no value at times, as a selection.

```rlc
fun named_call(String helper, String name, Vector<String> arguments) -> String
```

A call of the helper of the runtimes with the function name of the game,
which a string literal of the language gives.

## For the generators of games

A game can show a kind of its own by declaring it and an overload of
widget_of for it, which returns the widget of a class built with these
functions and the templates of the language, as that of ActionButtons
does.

```rlc
fun contains(Vector<String> names, String name) -> Bool
fun trimmed(String text) -> String
```

## Leaves

```rlc
fun<Text T, V, G, Language L, P> widget_of(
    Label<T> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    P pending
) -> Emitted
fun<Int Width, V, G, Language L, P> widget_of(
    Paragraph<Width> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    P pending
) -> Emitted
fun<Int Count, Face[Count] Faces, V, G, Language L, P> widget_of(
    Cell<Count, Faces> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    P pending
) -> Emitted
fun<V, G, Language L, P, StringLiteral Title, Handlers...> widget_of(
    Button<Title, Handlers...> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    P pending
) -> Emitted
```

```rlc
fun<K, A, G, Language L> action_widget(
    K kind,
    A action,
    Emitter<G, L> out,
    StringLiteral location
) -> Child
```

The widget of kind showing action. Errors in it point at location.

```rlc
fun<V, G, Language L, P, Actions...> widget_of(
    ActionButtons<Actions...> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    P pending
) -> Emitted
fun<V, G, Language L, P, Actions...> widget_of(
    LegalButtons<Actions...> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    P pending
) -> Emitted
```

## Pixels that functions of the game give

```rlc
fun<Language L> with_viewer(
    L language,
    Vector<String> arguments,
    Bool viewer
) -> Vector<String>
```

The arguments of a function, with the viewer after them when it takes it.

```rlc
fun<K, G, Language L> element_arguments(K kind, Emitter<G, L> out) -> Vector<String>
```

What the functions of a Placed take after the game: the index of the
element, after those of the enclosing collections when kind has EveryIndex.

```rlc
fun<V, G, Language L, P, A, Function X, Function Y, K> widget_of(
    ActionSpots<A, X, Y, K> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    P pending
) -> Emitted
fun<V, G, Language L, P, A, Function F, K> widget_of(
    ActionSpotsAt<A, F, K> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    P pending
) -> Emitted
fun<StringLiteral Title, V, G, Language L, P> widget_of(
    Caption<Title> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    P pending
) -> Emitted
fun<V, G, Language L, P> widget_of(
    Unseen kind,
    V value,
    Emitter<G, L> out,
    String expr,
    P pending
) -> Emitted
fun<Circle C, V, G, Language L, P> widget_of(
    Ring<C> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    P pending
) -> Emitted
fun<Rectangle R, V, G, Language L, P> widget_of(
    Filled<R> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    P pending
) -> Emitted
fun<StringLiteral File, Int Width, Int Height, V, G, Language L, P> widget_of(
    Picture<File, Width, Height> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    P pending
) -> Emitted
fun<StringLiteral Pattern, Int Width, Int Height, V, G, Language L, P> widget_of(
    PictureOf<Pattern, Width, Height> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    P pending
) -> Emitted
fun<V, G, Language L, P> widget_of(
    EnumLabel kind,
    V value,
    Emitter<G, L> out,
    String expr,
    P pending
) -> Emitted
```

## Containers of children that show the value or a field of it

```rlc
fun children_of(Vector<Emitted> widgets) -> Vector<Child>
```

The children, with attributes made distinct.

```rlc
fun<Ctx, V, G, Language L, P, K> kinds_of(
    K kind,
    V value,
    Emitter<G, L> out,
    String expr,
    Cursor<Ctx, P> pending
) -> Vector<Child>
fun<Ctx, V, G, Language L, P, Kinds...> widget_of(
    Column<Kinds...> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    Cursor<Ctx, P> pending
) -> Emitted
fun<Ctx, V, G, Language L, P, Kinds...> widget_of(
    Row<Kinds...> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    Cursor<Ctx, P> pending
) -> Emitted
fun<Ctx, V, G, Language L, P, Int Width, Kinds...> widget_of(
    Wrap<Width, Kinds...> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    Cursor<Ctx, P> pending
) -> Emitted
fun<Ctx, V, G, Language L, P, Kinds...> widget_of(
    Layers<Kinds...> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    Cursor<Ctx, P> pending
) -> Emitted
fun<Ctx, V, G, Language L, P, StringLiteral Title, K> widget_of(
    Titled<Title, K> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    Cursor<Ctx, P> pending
) -> Emitted
fun<Ctx, V, G, Language L, P, Sizes S, K> widget_of(
    Style<S, K> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    Cursor<Ctx, P> pending
) -> Emitted
fun<Ctx, V, G, Language L, P, Area A, K> widget_of(
    Boxed<A, K> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    Cursor<Ctx, P> pending
) -> Emitted
fun<Ctx, V, G, Language L, P, K> widget_of(
    Framed<K> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    Cursor<Ctx, P> pending
) -> Emitted
fun<Ctx, V, G, Language L, P, K> widget_of(
    Unmarked<K> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    Cursor<Ctx, P> pending
) -> Emitted
fun<Ctx, V, G, Language L, P, StringLiteral Name, K> widget_of(
    Tooltip<Name, K> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    Cursor<Ctx, P> pending
) -> Emitted
fun<Ctx, V, G, Language L, P, K, Handlers...> widget_of(
    WithEvents<K, Handlers...> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    Cursor<Ctx, P> pending
) -> Emitted
```

## Children shown by what a function returns, and to one player

```rlc
fun<Ctx, V, G, Language L, P, Function F, K, Otherwise...> widget_of(
    When<F, K, Otherwise...> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    Cursor<Ctx, P> pending
) -> Emitted
fun<Ctx, V, G, Language L, P, K, Otherwise...> widget_of(
    OwnerOnly<K, Otherwise...> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    Cursor<Ctx, P> pending
) -> Emitted
fun<Ctx, V, G, Language L, P, Function F, K> widget_of(
    Computed<F, K> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    Cursor<Ctx, P> pending
) -> Emitted
fun<Ctx, V, G, Language L, P, Function F, K, Args...> widget_of(
    ComputedFor<F, K, Args...> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    Cursor<Ctx, P> pending
) -> Emitted
fun<Ctx, V, G, Language L, P, Function F, Circle C, K> widget_of(
    Disc<F, C, K> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    Cursor<Ctx, P> pending
) -> Emitted
fun<Ctx, V, G, Language L, P, Function F, Stroke S> widget_of(
    Polygon<F, S> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    Cursor<Ctx, P> pending
) -> Emitted
```

```rlc
fun<Ctx, V, G, Language L, P, StringLiteral Name, Kinds...> widget_of(
    Field<Name, Kinds...> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    Cursor<Ctx, P> pending
) -> Emitted
```

A field is not a widget: its parent passes the field to the widget of
the field.

```rlc
fun<Ctx, V, G, Language L, P, Kinds...> widget_of(
    Fields<Kinds...> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    Cursor<Ctx, P> pending
) -> Emitted
```

Each field but the frame's resume index after its name, in a column.

```rlc
fun<Ctx, V, G, Language L, P, Int Count, StringLiteral[Count] Names> widget_of(
    NamedFields<Count, Names> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    Cursor<Ctx, P> pending
) -> Emitted
```

The fields Names, as Fields shows them.

```rlc
fun<F, G, Language L, C, P> titled_field(
    F field,
    Emitter<G, L> out,
    String expr,
    String name,
    Cursor<C, P> pending
) -> Emitted
```

## Collections

```rlc
fun<Ctx, G, Language L, P, K, T> class_element(
    K kind,
    T element,
    Emitter<G, L> out,
    String expr,
    Cursor<Ctx, P> pending
) -> Emitted
```

The element of a collection at the next depth, with the kind given in
kind if there is one, otherwise with the kind of its type.

```rlc
fun<Ctx, G, Language L, P, K, T> item_of(
    K kind,
    T element,
    Emitter<G, L> out,
    String expr,
    Cursor<Ctx, P> pending
) -> Child
fun<Ctx, G, Language L, P, T, Int N, Int C, Kinds...> widget_of(
    Grid<C, Kinds...> kind,
    T[N] value,
    Emitter<G, L> out,
    String expr,
    Cursor<Ctx, P> pending
) -> Emitted
fun<Ctx, G, Language L, P, T, Int Columns, Int Rows> widget_of(
    Grid2D kind,
    T[Columns][Rows] value,
    Emitter<G, L> out,
    String expr,
    Cursor<Ctx, P> pending
) -> Emitted
fun<Ctx, G, Language L, P, T, K> list_widget(
    K kind,
    T element,
    Emitter<G, L> out,
    String expr,
    Cursor<Ctx, P> pending
) -> Emitted
fun<Ctx, G, Language L, P, V, Kinds...> widget_of(
    List<Kinds...> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    Cursor<Ctx, P> pending
) -> Emitted
fun<Ctx, G, Language L, P, T, StringLiteral X, StringLiteral Y, Kinds...> scatter_widget(
    Scatter<X, Y, Kinds...> kind,
    T element,
    Emitter<G, L> out,
    String expr,
    Cursor<Ctx, P> pending
) -> Emitted
fun<Ctx, G, Language L, P, V, StringLiteral X, StringLiteral Y, Kinds...> widget_of(
    Scatter<X, Y, Kinds...> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    Cursor<Ctx, P> pending
) -> Emitted
fun<Ctx, G, Language L, P, T, Function X, Function Y, Kinds...> placed_widget(
    Placed<X, Y, Kinds...> kind,
    T element,
    Emitter<G, L> out,
    String expr,
    Cursor<Ctx, P> pending
) -> Emitted
fun<Ctx, G, Language L, P, T, Function F, Kinds...> placed_widget(
    PlacedAt<F, Kinds...> kind,
    T element,
    Emitter<G, L> out,
    String expr,
    Cursor<Ctx, P> pending
) -> Emitted
fun<Ctx, G, Language L, P, K, T> elements_at(
    K kind,
    T element,
    String position,
    Emitter<G, L> out,
    String expr,
    Cursor<Ctx, P> pending
) -> Emitted
fun<Ctx, G, Language L, P, V, Function X, Function Y, Kinds...> widget_of(
    Placed<X, Y, Kinds...> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    Cursor<Ctx, P> pending
) -> Emitted
fun<Ctx, G, Language L, P, V, Function F, Kinds...> widget_of(
    PlacedAt<F, Kinds...> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    Cursor<Ctx, P> pending
) -> Emitted
```

## Animations

```rlc
fun animates(type F, type G, type A) -> Bool
```

Whether F takes the game G and then the action A.

```rlc
fun<T> is_pixel(T value) -> Bool
```

Whether value has Int fields x and y.

```rlc
fun<Ctx, V, G, Language L, P, A, Function F> widget_of(
    Animation<A, F> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    Cursor<Ctx, P> pending
) -> Emitted
fun<Ctx, V, G, Language L, P, Int Milliseconds, K> widget_of(
    Lasts<Milliseconds, K> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    Cursor<Ctx, P> pending
) -> Emitted
fun<Ctx, V, G, Language L, P, Int Milliseconds, K> widget_of(
    Delayed<Milliseconds, K> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    Cursor<Ctx, P> pending
) -> Emitted
fun<Ctx, V, G, Language L, P, StringLiteral Start, StringLiteral End, K> widget_of(
    Travels<Start, End, K> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    Cursor<Ctx, P> pending
) -> Emitted
fun<Ctx, V, G, Language L, P, StringLiteral At, Int Pixels, K> widget_of(
    Rises<At, Pixels, K> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    Cursor<Ctx, P> pending
) -> Emitted
fun<Ctx, V, G, Language L, P, Function F, K> widget_of(
    Follows<F, K> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    Cursor<Ctx, P> pending
) -> Emitted
fun<Ctx, V, G, Language L, P, StringLiteral At, Circle C> widget_of(
    Expands<At, C> kind,
    V value,
    Emitter<G, L> out,
    String expr,
    Cursor<Ctx, P> pending
) -> Emitted
```
