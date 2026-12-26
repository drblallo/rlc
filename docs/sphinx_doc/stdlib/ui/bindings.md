# ui.bindings

Resolve a scene branch to checked, backend-independent click descriptions.

```rlc
import ui.bindings
```

It also imports [`ui.scene`](../ui/scene.md), [`ui.values`](../ui/values.md), [`action`](../action.md), [`diagnostics`](../diagnostics.md), [`collections.vector`](../collections/vector.md), [`bounded_arg`](../bounded_arg.md), [`string`](../string.md).

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/ui/bindings.rl)

## ArgumentBounds

```rlc
cls ArgumentBounds:
    Bool bounded
    Int low
    Int high
    # a Bool field, which receives whether the argument is not 0
    Bool boolean
```

## BindingTerm

```rlc
cls BindingTerm:
    Bool path_index
    Int position
    Int constant
    StringLiteral field
    # the name of the selection that Selected<Name> reads, with position -2
    StringLiteral selection
    # the function a call calls, with position -4
    StringLiteral function
    Vector<Int> argument_sizes
```

Addition is flattened to a sum of constants, indices and field reads.

A term that is not an index has a negative position: -1 for a constant, -2
for a selection, -3 for the value a button of ActionButtons stands for,
-4 for a call, and -5 for the value a target of ActionSpots stands for,
whose number among them is constant. The terms of the arguments of a call
follow it, with their number for each argument in argument_sizes.

## BindingExpression

```rlc
cls BindingExpression:
    Vector<BindingTerm> terms
```

### Functions on BindingExpression

```rlc
fun append_choice(BindingExpression expr)
```

The value a button stands for, which action_buttons fills in.

## ResolvedClick

```rlc
cls ResolvedClick:
    Int button
    StringLiteral name
    # a click whose action is what the function called name returns
    Bool returned
    # a Select click, which stores its argument under name
    Bool select
    Vector<BindingExpression> arguments
    Vector<ArgumentBounds> bounds
    # the numbers the action receives, in order: the path of each from the
    # action, as position.x, and a name for it that can be a variable
    Vector<String> paths
    Vector<String> fields
    # another click with the same button comes first, and this one is made
    # only when that one is not legal, as FirstLegal says
    Bool alternative
    # the event, where errors about the click point
    StringLiteral location
```

### Functions on ResolvedClick

```rlc
fun append_number(ResolvedClick click, String path, ArgumentBounds bounds)
```

## EventMatch

```rlc
cls EventMatch:
    StringLiteral location
    StringLiteral simulation
    Bool found
    StringLiteral first
```

## UIScope

```rlc
cls<G> UIScope:
    Vector<EventMatch> matches
    Vector<String> names
    Vector<Vector<String>> fields
    Bool interactive
    StringLiteral scene_location
    StringLiteral event_location
```

### Functions on UIScope

```rlc
fun<G> lookup_index(UIScope<G> scope, StringLiteral name) -> Int
fun<G> unbind_indices(UIScope<G> scope, Int start)
fun<G> signature_error(
    UIScope<G> scope,
    StringLiteral function,
    StringLiteral result,
    Int count
)
fun<G, A> returns_action(UIScope<G> scope, Returned<A> result) -> Bool
fun<G, Function F> check_action_source(
    UIScope<G> scope,
    ActionFrom<F> source,
    Int count
)
fun<G> require_index(UIScope<G> scope, StringLiteral name, StringLiteral action) -> Int
fun<G, T> resolve_argument(
    UIScope<G> scope,
    StringLiteral action,
    T arg,
    BindingExpression expr
)
fun<G, StringLiteral Name> append_term(
    UIScope<G> scope,
    StringLiteral action,
    Index<Name> arg,
    BindingExpression expr
)
fun<G, Int N> append_term(
    UIScope<G> scope,
    StringLiteral action,
    PathIndex<Int, N> arg,
    BindingExpression expr
)
fun<G, Int N> append_term(
    UIScope<G> scope,
    StringLiteral action,
    Constant<N> arg,
    BindingExpression expr
)
fun<G, L, R> append_term(
    UIScope<G> scope,
    StringLiteral action,
    Add<L, R> arg,
    BindingExpression expr
)
fun<G, StringLiteral Name> append_term(
    UIScope<G> scope,
    StringLiteral action,
    Selected<Name> arg,
    BindingExpression expr
)
fun<G, Function F, Args...> append_term(
    UIScope<G> scope,
    StringLiteral action,
    Call<F, Args...> arg,
    BindingExpression expr
)
fun<G> append_term(
    UIScope<G> scope,
    StringLiteral action,
    Values arg,
    BindingExpression expr
)
fun<G, Int Count, StringLiteral[Count] Names> append_term(
    UIScope<G> scope,
    StringLiteral action,
    Choice<Count, Names> arg,
    BindingExpression expr
)
fun<G, I, StringLiteral Name> append_term(
    UIScope<G> scope,
    StringLiteral action,
    Get<I, Name> arg,
    BindingExpression expr
)
```

```rlc
fun<G, T> append_numbers(UIScope<G> scope, T argument, String path, ResolvedClick click)
```

The numbers inside an argument of an action, which is one itself or a
class made of them: position.x and position.y for a position.

```rlc
fun<G, A, E> resolve_click(
    UIScope<G> scope,
    A action,
    E event,
    Int button
) -> ResolvedClick
```

```rlc
fun<G, A> click_with(
    UIScope<G> scope,
    A action,
    Vector<BindingExpression> arguments,
    Int button
) -> ResolvedClick
```

The click that gives arguments to action.

```rlc
fun<G, T, C, S> input_numbers(
    UIScope<G> scope,
    StringLiteral action,
    T argument,
    C path,
    S source,
    Vector<InputNumber> out
)
```

The numbers inside argument, found at path in the action. A rule for the
argument gives its only number. Without one, each field has its own rule.

```rlc
fun<G, T, C> input_field(
    UIScope<G> scope,
    StringLiteral action,
    T argument,
    C path,
    Vector<InputNumber> out
)
fun<G, A> action_inputs(UIScope<G> scope, A action) -> Vector<InputNumber>
```

```rlc
fun<G, A> input_click(
    UIScope<G> scope,
    A action,
    Vector<InputNumber> numbers
) -> ResolvedClick
```

The click of action with the values its input rules give.

```rlc
fun<G, A> action_buttons(UIScope<G> scope, A action) -> Vector<ActionButton>
```

The buttons of action: one, or one for each value of the argument that
the input rules make a choice.

```rlc
fun<G, A> action_values(UIScope<G> scope, A action) -> ActionValues
```

```rlc
fun<G, Function F> check_position(UIScope<G> scope, Call<F> position, Int count) -> Bool
```

Checks that F gives a coordinate from the game and count Ints. Returns
whether it takes the viewer after them.

```rlc
fun<G, Function F> check_pixel(UIScope<G> scope, Call<F> position, Int count) -> Bool
```

The same for a function that gives both coordinates of a pixel.

```rlc
fun<G, E> collect_events(UIScope<G> scope, E handler, Vector<ResolvedClick> out)
fun<G, A, Args...> resolve_event(
    UIScope<G> scope,
    OnClick<A, Args...> handler,
    Vector<ResolvedClick> out
)
fun<G, A, Args...> resolve_event(
    UIScope<G> scope,
    OnRightClick<A, Args...> handler,
    Vector<ResolvedClick> out
)
```

```rlc
fun<G, A, Args...> resolve_event(
    UIScope<G> scope,
    OnHover<A, Args...> handler,
    Vector<ResolvedClick> out
)
fun<G, Handlers...> resolve_event(
    UIScope<G> scope,
    Events<Handlers...> group,
    Vector<ResolvedClick> out
)
fun<G, Handlers...> resolve_event(
    UIScope<G> scope,
    FirstLegal<Handlers...> group,
    Vector<ResolvedClick> out
)
```

Button 0 is the mouse without a button.

```rlc
fun<G, K> check_widget(UIScope<G> scope, K kind)
```

Reports a rule that shows something with a kind that is not a Widget. The
traits of the kinds only check their arguments.

```rlc
fun<G, V, T> enter_simulation(UIScope<G> scope, V path, T value)
fun<G, V> leave_simulation(UIScope<G> scope, V value)
fun<G, E> append_events(UIScope<G> scope, E handlers, Vector<ResolvedClick> clicks)
fun<G, E> resolve_events(UIScope<G> scope, E handlers) -> Vector<ResolvedClick>
fun<G, StringLiteral Title, H...> append_inline(
    UIScope<G> scope,
    Button<Title, H...> kind,
    Vector<ResolvedClick> clicks
)
fun<G, K, H...> append_inline(
    UIScope<G> scope,
    WithEvents<K, H...> kind,
    Vector<ResolvedClick> clicks
)
fun<G, K, P> kind_events(UIScope<G> scope, K kind, P pending) -> Vector<ResolvedClick>
fun<G, K> kind_events(UIScope<G> scope, K kind) -> Vector<ResolvedClick>
```

## UIIndex

```rlc
trait<T> UIIndex:
    fun index_name(T index) -> StringLiteral
```

**Satisfied by:** [`Index`](../ui/scene.md#index).

## UIBounded

```rlc
trait<T> UIBounded:
    fun ui_bounds(T value) -> ArgumentBounds
```

**Satisfied by:** [`BInt`](../bounded_arg.md#bint), [`LinearlyDistributedInt`](../bounded_arg.md#linearlydistributedint).

## UIActionSource

```rlc
trait<G, T> UIActionSource:
    fun check_action_source(UIScope<G> scope, T source, Int count)
    fun action_source_name(T source) -> StringLiteral
```

## Returned

```rlc
cls<A> Returned
```

Names what a function returns, since that can only be written where a type is.

## UIExpression

```rlc
trait<G, T> UIExpression:
    fun append_term(UIScope<G> scope, StringLiteral action, T term, BindingExpression expr)
```

## PathPosition

```rlc
trait<T> PathPosition:
    fun path_position(T index) -> Int
```

The position of a PathIndex a simulation_events rule captured.

## Functions

```rlc
fun<StringLiteral Name> index_name(Index<Name> index) -> StringLiteral
```

```rlc
fun<T> number_fields(T element) -> Vector<String>
```

The Int and BInt fields of element, which Get can read.

```rlc
fun<K, G, T> bind_indices(K kind, UIScope<G> scope, Int limit, T element)
fun<Int Lo, Int Hi> ui_bounds(BInt<Lo, Hi> value) -> ArgumentBounds
fun<Int Lo, Int Hi> ui_bounds(LinearlyDistributedInt<Lo, Hi> value) -> ArgumentBounds
fun<Function F> action_source_name(ActionFrom<F> source) -> StringLiteral
```

```rlc
fun arity_after_game(type F, type G) -> Int
```

The number of Int arguments F takes after the game, or -1 when it takes
something else.

```rlc
fun call_arity(type F, type G) -> Int
fun returns_bool(type F) -> Bool
fun returns_int(type F) -> Bool
```

```rlc
fun asks_about(type F, type V) -> Bool
```

Whether F takes a V, and maybe the viewer after it.

```rlc
fun asks_viewer(type F) -> Bool
```

Whether a function that asks_about something also takes the viewer.

```rlc
fun is_action_of(type A, type G) -> Bool
```

Whether A is an action of G, or one of several.

```rlc
fun<Int N> path_position(PathIndex<Int, N> index) -> Int
```

```rlc
fun<T> enum_bounds(T value) -> ArgumentBounds
```

The values of an enum argument, which is given by its index.

```rlc
fun is_open(type T) -> Bool
```

Whether a click can give T by giving each of its fields. Classes that hold
arrays, alternatives or pointers, as String and Vector do, are not opened.

```rlc
fun variable_name(String path, Vector<String> taken) -> String
```

position_x for position.x, unless another number has that name already.

```rlc
fun constant_argument(Int value) -> BindingExpression
```

An argument that is the constant value.

## Buttons made from actions

### ActionButton

```rlc
cls ActionButton:
    String title
    ResolvedClick click
    # the number of the argument that has a button for each value, or -1
    Int chosen
```

A button of ActionButtons.

### UIChoice

```rlc
trait<T> UIChoice:
    fun choose_names(T choice, Vector<String> names)
```

A choice between the values of an argument. The names of the choice
replace those of the values.

**Satisfied by:** [`Choice`](../ui/scene.md#choice), [`Values`](../ui/scene.md#values).

### InputNumber

```rlc
cls InputNumber:
    BindingExpression value
    Bool choice
    Int count
    Vector<String> names
```

Where a number inside an argument of an action comes from, by the rules of
input. names are the names of its values, which a choice replaces.

### Functions

```rlc
fun action_title(StringLiteral action, StringLiteral game) -> String
```

"Begin move" for GameBeginMove, an action of Game.

```rlc
fun<T> value_names(T argument) -> Vector<String>
```

The names of the values of an argument, from the smallest, or none when
its type has no list of values.

```rlc
fun<Int Count, StringLiteral[Count] Names> choose_names(
    Choice<Count, Names> choice,
    Vector<String> names
)
```

```rlc
fun<T> append_value_names(T argument, Vector<Vector<String>> names)
```

The names of the values of each number inside argument.

## Targets for the values of an action

### ActionValues

```rlc
cls ActionValues:
    ResolvedClick click
    Vector<Int> lows
    Vector<Int> highs
```

The click of an action whose free arguments are terms with position -5,
and the values of each: from low, to high excluded.

### UIEvent

```rlc
trait<G, E> UIEvent:
    fun resolve_event(UIScope<G> scope, E handler, Vector<ResolvedClick> out)
```

### Cursor

```rlc
cls<C, P> Cursor:
    C path
    P handlers
```

Layout nodes forward the cursor unchanged. Simulation fields and
collection elements advance the path independently of pending handlers.

#### Functions on Cursor

```rlc
fun<C, P, F> at_field(Cursor<C, P> cursor, F path) -> Cursor<F, P>
```

### FieldPaths

```rlc
cls<Paths...> FieldPaths:
    Paths paths...
```

### PendingEvents

```rlc
cls<E, Older...> PendingEvents:
    E newest
    Older previous...
```

The first field is the newest simulation rule. Older rules follow it in
reverse stack order. Only the matching metadata needs runtime storage.

### InlineEvents

```rlc
trait<G, K> InlineEvents:
    fun append_inline(UIScope<G> scope, K kind, Vector<ResolvedClick> clicks)
```

### Functions

```rlc
fun paths_type(type C) -> type
fun pending_events(type V, type P) -> type
fun child_events(type K, type P) -> type
```

```rlc
fun<E> check_handler(E handler, StringLiteral location)
```

Reports a rule of events or simulation_events that gives something else.
