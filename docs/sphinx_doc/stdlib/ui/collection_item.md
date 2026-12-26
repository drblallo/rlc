# ui.collection_item

What goes in a collection besides the widget of its elements. `ui.scene`
imports this.

```rlc
import ui.collection_item
```

It also imports [`ui.collection_index`](../ui/collection_index.md).

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/ui/collection_item.rl)

## CollectionItem

```rlc
trait<T> CollectionItem:
    fun is_collection_item(T item)
```

What a `Grid`, a `List` and the others that show a collection take: the
widget of the elements, and before it `StackAtPoint`, `EveryIndex` or an
`Index`.

**Satisfied by:** [`ActionButtons`](../ui/drawable.md#actionbuttons), [`ActionSpots`](../ui/drawable.md#actionspots), [`ActionSpotsAt`](../ui/drawable.md#actionspotsat), [`Animation`](../ui/drawable.md#animation), [`Boxed`](../ui/drawable.md#boxed), [`Button`](../ui/drawable.md#button), [`Caption`](../ui/drawable.md#caption), [`Cell`](../ui/drawable.md#cell), [`Column`](../ui/drawable.md#column), [`Computed`](../ui/drawable.md#computed), [`ComputedFor`](../ui/drawable.md#computedfor), [`Delayed`](../ui/drawable.md#delayed), [`Disc`](../ui/drawable.md#disc), [`EnumLabel`](../ui/drawable.md#enumlabel), [`EveryIndex`](#everyindex), [`Expands`](../ui/drawable.md#expands), [`Field`](../ui/drawable.md#field), [`Fields`](../ui/drawable.md#fields), [`Filled`](../ui/drawable.md#filled), [`Follows`](../ui/drawable.md#follows), [`Framed`](../ui/drawable.md#framed), [`Grid`](../ui/drawable.md#grid), [`Grid2D`](../ui/drawable.md#grid2d), [`Index`](../ui/collection_index.md#index), [`Label`](../ui/drawable.md#label), [`Lasts`](../ui/drawable.md#lasts), [`Layers`](../ui/drawable.md#layers), [`LegalButtons`](../ui/drawable.md#legalbuttons), [`List`](../ui/drawable.md#list), [`NamedFields`](../ui/drawable.md#namedfields), [`OwnerOnly`](../ui/drawable.md#owneronly), [`Paragraph`](../ui/drawable.md#paragraph), [`Picture`](../ui/drawable.md#picture), [`PictureOf`](../ui/drawable.md#pictureof), [`Placed`](../ui/drawable.md#placed), [`PlacedAt`](../ui/drawable.md#placedat), [`Polygon`](../ui/drawable.md#polygon), [`Ring`](../ui/drawable.md#ring), [`Rises`](../ui/drawable.md#rises), [`Row`](../ui/drawable.md#row), [`Scatter`](../ui/drawable.md#scatter), [`StackAtPoint`](#stackatpoint), [`Style`](../ui/drawable.md#style), [`Titled`](../ui/drawable.md#titled), [`Tooltip`](../ui/drawable.md#tooltip), [`Travels`](../ui/drawable.md#travels), [`Unmarked`](../ui/drawable.md#unmarked), [`Unseen`](../ui/drawable.md#unseen), [`When`](../ui/drawable.md#when), [`WithEvents`](../ui/drawable.md#withevents), [`Wrap`](../ui/drawable.md#wrap).

## StackAtPoint

```rlc
cls StackAtPoint
```

Before the kind of a Placed or a PlacedAt, draws the elements at the same
pixel over each other, as in Placed\<x, y, StackAtPoint, Token>.

**Satisfies:** [`CollectionItem`](#collectionitem).

## EveryIndex

```rlc
cls EveryIndex
```

Before the kind of a Placed or a PlacedAt, gives its functions the index
of each enclosing collection too, outermost first. In
PlacedAt\<model_at, EveryIndex, Token> on the models of the units of a game,
model_at takes the game, the number of the unit and that of the model.

**Satisfies:** [`CollectionItem`](#collectionitem).
