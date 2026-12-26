# The positions of the elements of collections. `ui.scene` imports this.

# The position of an element: the `I` that `for<I> Game.units[I]` captures, or
# an `Index`. It is a number too, so it must also have the function of
# `UIValue`.
trait<T> CollectionIndex:
    fun is_collection_index(T index)
    fun is_ui_value(T value)

# A collection supplies integer bindings to its descendants. One index is
# the flat position, two on a Grid are column and row respectively.
# A subscript captured in a path pattern is the flat simulation index.
# Its position counts enclosing collections, independently of UI bindings.
cls<T, Int N> PathIndex:
    Bool unused

fun<Int N> is_ui_value(PathIndex<Int, N> value):
    return

fun<Int N> is_collection_index(PathIndex<Int, N> index):
    return

# The position of the widget in the collection that names it `Name`, as an
# argument of an event.
cls<StringLiteral Name> Index:
    Bool unused

fun<StringLiteral Name> is_collection_item(Index<Name> item):
    return

fun<StringLiteral Name> is_ui_value(Index<Name> value):
    return

fun<StringLiteral Name> is_collection_index(Index<Name> index):
    return

# A field step of a path, as path_steps gives it.
cls<StringLiteral Name> PathField:
    Bool unused
