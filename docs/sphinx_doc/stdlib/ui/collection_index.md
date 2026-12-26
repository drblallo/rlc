# ui.collection_index

The positions of the elements of collections. `ui.scene` imports this.

```rlc
import ui.collection_index
```

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/ui/collection_index.rl)

## CollectionIndex

```rlc
trait<T> CollectionIndex:
    fun is_collection_index(T index)
    fun is_ui_value(T value)
```

The position of an element: the `I` that `for<I> Game.units[I]` captures, or
an `Index`. It is a number too, so it must also have the function of
`UIValue`.

**Satisfied by:** [`Index`](#index).

## PathIndex

```rlc
cls<T, Int N> PathIndex
```

A collection supplies integer bindings to its descendants. One index is
the flat position, two on a Grid are column and row respectively.
A subscript captured in a path pattern is the flat simulation index.
Its position counts enclosing collections, independently of UI bindings.

## Index

```rlc
cls<StringLiteral Name> Index
```

The position of the widget in the collection that names it `Name`, as an
argument of an event.

**Satisfies:** [`ActionInput`](../ui/action_input.md#actioninput), [`CollectionIndex`](#collectionindex), [`CollectionItem`](../ui/collection_item.md#collectionitem), [`UIIndex`](../ui/bindings.md#uiindex), [`UIValue`](../ui/ui_value.md#uivalue).

## PathField

```rlc
cls<StringLiteral Name> PathField
```

A field step of a path, as path_steps gives it.

**Satisfies:** [`FieldStep`](../ui/widget_classes.md#fieldstep).
