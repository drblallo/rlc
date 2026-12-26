# ui.inspect

Enumerate a scene's interactive nodes in tree order, once per collection
element type. This works even when the game starts with empty vectors.

```rlc
import ui.inspect
```

It also imports [`ui.bindings`](../ui/bindings.md).

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/ui/inspect.rl)

## SceneTarget

```rlc
cls SceneTarget:
    StringLiteral widget
    Vector<String> indices
    Vector<ResolvedClick> clicks
```

## SceneInspector

```rlc
cls<G> SceneInspector:
    UIScope<G> scope
    Vector<SceneTarget> targets
```

### Functions on SceneInspector

```rlc
fun<G, K> record_target(
    SceneInspector<G> inspector,
    K kind,
    Vector<ResolvedClick> clicks
)
fun<G, K, V> inspect_kind(SceneInspector<G> inspector, K kind, V value)
fun<G, K, V, C, P> inspect_kind(
    SceneInspector<G> inspector,
    K kind,
    V value,
    Cursor<C, P> pending
)
fun<Ctx, G, K, V, P> inspect_branch(
    SceneInspector<G> inspector,
    K kind,
    V value,
    Cursor<Ctx, P> pending
)
fun<G, K, V, C, P> inspect_simulation(
    SceneInspector<G> inspector,
    K kind,
    V value,
    Cursor<C, P> pending
)
fun<G, V> inspect_value(SceneInspector<G> inspector, V value)
fun<G, V, C, P> inspect_value(
    SceneInspector<G> inspector,
    V value,
    Cursor<C, P> pending
)
fun<Ctx, G, P, K, V> inspect_element(
    SceneInspector<G> inspector,
    K kind,
    V value,
    Cursor<Ctx, P> pending
)
fun<Ctx, G, P, K, V> inspect_collection(
    SceneInspector<G> inspector,
    K kind,
    V value,
    Int limit,
    Cursor<Ctx, P> pending
)
fun<Ctx, G, P, V, Int C, Kinds...> inspect_children(
    SceneInspector<G> inspector,
    Grid<C, Kinds...> kind,
    V value,
    Cursor<Ctx, P> pending
)
fun<Ctx, G, P, V, Kinds...> inspect_children(
    SceneInspector<G> inspector,
    List<Kinds...> kind,
    V value,
    Cursor<Ctx, P> pending
)
fun<Ctx, G, P, V, StringLiteral X, StringLiteral Y, Kinds...> inspect_children(
    SceneInspector<G> inspector,
    Scatter<X, Y, Kinds...> kind,
    V value,
    Cursor<Ctx, P> pending
)
fun<Ctx, G, P, V, Kinds...> inspect_children(
    SceneInspector<G> inspector,
    Fields<Kinds...> kind,
    V value,
    Cursor<Ctx, P> pending
)
fun<Ctx, G, P, V, Int Count, StringLiteral[Count] Names> inspect_children(
    SceneInspector<G> inspector,
    NamedFields<Count, Names> kind,
    V value,
    Cursor<Ctx, P> pending
)
```

```rlc
fun<Ctx, G, P, V, Actions...> inspect_children(
    SceneInspector<G> inspector,
    ActionButtons<Actions...> kind,
    V value,
    Cursor<Ctx, P> pending
)
fun<Ctx, G, P, V, Actions...> inspect_children(
    SceneInspector<G> inspector,
    LegalButtons<Actions...> kind,
    V value,
    Cursor<Ctx, P> pending
)
```

A target for each button.

```rlc
fun<Ctx, G, P, V, A, Function X, Function Y, K> inspect_children(
    SceneInspector<G> inspector,
    ActionSpots<A, X, Y, K> kind,
    V value,
    Cursor<Ctx, P> pending
)
fun<Ctx, G, P, V, A, Function F, K> inspect_children(
    SceneInspector<G> inspector,
    ActionSpotsAt<A, F, K> kind,
    V value,
    Cursor<Ctx, P> pending
)
fun<Ctx, G, P, V, Function F, K, Otherwise...> inspect_children(
    SceneInspector<G> inspector,
    When<F, K, Otherwise...> kind,
    V value,
    Cursor<Ctx, P> pending
)
fun<Ctx, G, P, V, K, Otherwise...> inspect_children(
    SceneInspector<G> inspector,
    OwnerOnly<K, Otherwise...> kind,
    V value,
    Cursor<Ctx, P> pending
)
fun<Ctx, G, P, V, Function F, K> inspect_children(
    SceneInspector<G> inspector,
    Computed<F, K> kind,
    V value,
    Cursor<Ctx, P> pending
)
fun<Ctx, G, P, V, Function X, Function Y, Kinds...> inspect_children(
    SceneInspector<G> inspector,
    Placed<X, Y, Kinds...> kind,
    V value,
    Cursor<Ctx, P> pending
)
fun<Ctx, G, P, V, Function F, Kinds...> inspect_children(
    SceneInspector<G> inspector,
    PlacedAt<F, Kinds...> kind,
    V value,
    Cursor<Ctx, P> pending
)
fun<Ctx, G, P, V, StringLiteral Name, Kinds...> inspect_children(
    SceneInspector<G> inspector,
    Field<Name, Kinds...> kind,
    V value,
    Cursor<Ctx, P> pending
)
fun<Ctx, G, P, V, Kinds...> inspect_children(
    SceneInspector<G> inspector,
    Column<Kinds...> kind,
    V value,
    Cursor<Ctx, P> pending
)
fun<Ctx, G, P, V, Kinds...> inspect_children(
    SceneInspector<G> inspector,
    Row<Kinds...> kind,
    V value,
    Cursor<Ctx, P> pending
)
fun<Ctx, G, P, V, Int Width, Kinds...> inspect_children(
    SceneInspector<G> inspector,
    Wrap<Width, Kinds...> kind,
    V value,
    Cursor<Ctx, P> pending
)
fun<Ctx, G, P, V, Kinds...> inspect_children(
    SceneInspector<G> inspector,
    Layers<Kinds...> kind,
    V value,
    Cursor<Ctx, P> pending
)
fun<Ctx, G, P, V, Sizes S, K> inspect_children(
    SceneInspector<G> inspector,
    Style<S, K> kind,
    V value,
    Cursor<Ctx, P> pending
)
fun<Ctx, G, P, V, Function F, Circle C, K> inspect_children(
    SceneInspector<G> inspector,
    Disc<F, C, K> kind,
    V value,
    Cursor<Ctx, P> pending
)
fun<Ctx, G, P, V, K> inspect_children(
    SceneInspector<G> inspector,
    Framed<K> kind,
    V value,
    Cursor<Ctx, P> pending
)
fun<Ctx, G, P, V, K> inspect_children(
    SceneInspector<G> inspector,
    Unmarked<K> kind,
    V value,
    Cursor<Ctx, P> pending
)
fun<Ctx, G, P, V, StringLiteral Name, K> inspect_children(
    SceneInspector<G> inspector,
    Tooltip<Name, K> kind,
    V value,
    Cursor<Ctx, P> pending
)
fun<Ctx, G, P, V, Area A, K> inspect_children(
    SceneInspector<G> inspector,
    Boxed<A, K> kind,
    V value,
    Cursor<Ctx, P> pending
)
fun<Ctx, G, P, V, Function F, K, Args...> inspect_children(
    SceneInspector<G> inspector,
    ComputedFor<F, K, Args...> kind,
    V value,
    Cursor<Ctx, P> pending
)
fun<Ctx, G, P, V, StringLiteral Title, K> inspect_children(
    SceneInspector<G> inspector,
    Titled<Title, K> kind,
    V value,
    Cursor<Ctx, P> pending
)
fun<Ctx, G, P, V, K, Handlers...> inspect_children(
    SceneInspector<G> inspector,
    WithEvents<K, Handlers...> kind,
    V value,
    Cursor<Ctx, P> pending
)
fun<Ctx, G, P, T, Int Columns, Int Rows> inspect_children(
    SceneInspector<G> inspector,
    Grid2D kind,
    T[Columns][Rows] value,
    Cursor<Ctx, P> pending
)
```

One target for all the values.

## SceneContainer

```rlc
trait<G, V, K> SceneContainer:
    fun inspect_children(SceneInspector<G> inspector, K kind, V value)
```

## TraversalContainer

```rlc
trait<G, V, P, K> TraversalContainer:
    fun inspect_children(SceneInspector<G> inspector, K kind, V value, P pending)
```

## Functions

```rlc
fun<G> resolve_scene(G game) -> Vector<SceneTarget>
```
