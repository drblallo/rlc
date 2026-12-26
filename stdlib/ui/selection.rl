# What a player selects. `ui.scene` imports this.

# What `OnHover` stores, which is a `Select`.
trait<T> Selection:
    fun selection_name(T select) -> StringLiteral

# A click that selects instead of acting on the game: OnClick<Select<Name>,
# I> stores the value of I under Name in the state of the interface, and
# the widget is drawn as selected while it holds that value. Clicking it
# again clears the selection. Selected<Name> passes the value to an action,
# as in OnRightClick<GameShoot, Selected<"unit">, I>, which is not legal
# while nothing is selected.
cls<StringLiteral Name> Select:
    Bool unused

fun<StringLiteral Name> selection_name(Select<Name> select) -> StringLiteral:
    return Name
