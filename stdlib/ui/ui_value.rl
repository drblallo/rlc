# The numbers that an interface gives to the actions and to the functions of a
# game. `ui.scene` imports this.

import ui.collection_index

# A number that the interface gives to an action or to a function: a
# `Constant`, the position of what is clicked, what is `Selected`.
trait<T> UIValue:
    fun is_ui_value(T value)

# Integer expressions in positional event arguments.
cls<Int N> Constant:
    Bool unused

fun<Int N> is_ui_value(Constant<N> value):
    return

# The sum of two arguments.
cls<UIValue L, UIValue R> Add:
    L left
    R right

fun<L, R> is_ui_value(Add<L, R> value):
    return

# The collection element corresponding to I, even inside a child widget.
cls<CollectionIndex I, StringLiteral Name> Get:
    I index

fun<I, StringLiteral Name> is_ui_value(Get<I, Name> value):
    return

# The value that a click stored with `Select<Name>`, as an argument of an
# event.
cls<StringLiteral Name> Selected:
    Bool unused

fun<StringLiteral Name> is_ui_value(Selected<Name> value):
    return

# What the exported function F returns for the game and the arguments, as
# in OnClick<GamePlaceBlip, Call<spawn_index, X, Y>>. F takes the game
# followed by Int arguments and returns an Int. The click is not legal when
# the precondition of F does not hold, or when the action rejects the
# result, as a BInt does with a number out of its bounds.
cls<Function F, UIValue... Args> Call:
    Args args...

fun<Function F, Args...> is_ui_value(Call<F, Args...> value):
    return
