# What goes in a collection besides the widget of its elements. `ui.scene`
# imports this.

import ui.collection_index

# What a `Grid`, a `List` and the others that show a collection take: the
# widget of the elements, and before it `StackAtPoint`, `EveryIndex` or an
# `Index`.
trait<T> CollectionItem:
    fun is_collection_item(T item)

# Before the kind of a Placed or a PlacedAt, draws the elements at the same
# pixel over each other, as in Placed<x, y, StackAtPoint, Token>.
cls StackAtPoint:
    Bool unused

fun is_collection_item(StackAtPoint item):
    return

# Before the kind of a Placed or a PlacedAt, gives its functions the index
# of each enclosing collection too, outermost first. In
# PlacedAt<model_at, EveryIndex, Token> on the models of the units of a game,
# model_at takes the game, the number of the unit and that of the model.
cls EveryIndex:
    Bool unused

fun is_collection_item(EveryIndex item):
    return
