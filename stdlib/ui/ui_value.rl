# The numbers that an interface gives to the actions and to the functions of a
# game. `ui.scene` imports this.

import ui.emitter
import ui.signatures

# A number that the interface gives to an action or to a function: a
# `Constant`, the position of what is clicked, what is `Selected`. `value_code`
# returns how the interface computes it.
trait<T> UIValue:
    fun<G, Language L> value_code(Emitter<G, L> out, T value) -> ValueCode

# Returns a number that always has a value.
fun<G, Language L> known_code(Emitter<G, L> out, String code) -> ValueCode:
    let result : ValueCode
    result.code = code
    return result

# Returns a number that has no value at times.
fun<G, Language L> optional_code(Emitter<G, L> out, String code) -> ValueCode:
    let result : ValueCode
    result.code = code
    result.optional = true
    return result

# Returns how the interface computes a value, whose type is a `UIValue`.
fun<G, Language L, V> any_code(Emitter<G, L> out, V value) -> ValueCode:
    let result : ValueCode
    if value is UIValue:
        result = value_code(out, value)
    return result

# As `any_code`, for a value that is not that of a button.
fun<G, Language L, V> given_code(Emitter<G, L> out, V value) -> ValueCode:
    let result = any_code(out, value)
    if result.own:
        error_at(out.event_location, "OwnValue is the value of a button, so it must be alone in a rule of argument"s)
    return result

# Always the same number.
cls<Int N> Constant:
    Bool unused

fun<G, Language L, Int N> value_code(Emitter<G, L> out, Constant<N> value) -> ValueCode:
    return known_code(out, to_string(N))

# The position of an element in its collection: the `I` that
# `for<I> Game.units[I]` captures. N counts the collections around the element,
# from the outermost.
cls<T, Int N> PathIndex:
    Bool unused

fun<G, Language L, Int N> value_code(Emitter<G, L> out, PathIndex<Int, N> value) -> ValueCode:
    return known_code(out, index_code(out, N))

# The field Name of the element at the position I, also inside of a child
# widget: `Get<I, "id">` for the I of `for<I> Game.units[I]`.
cls<Exactly<PathIndex> I, StringLiteral Name> Get:
    I index

fun<G, Language L, Int N, StringLiteral Name> value_code(Emitter<G, L> out, Get<PathIndex<Int, N>, Name> value) -> ValueCode:
    if N >= out.elements.size():
        error_at(out.event_location, "Get reads an element of a collection that is not around the widget"s)
    if !contains(out, out.element_fields.get(N), s(Name)):
        error_at(out.event_location, "expected an Int or BInt field named "s + s(Name) + " on the element of the path"s)
    return known_code(out, "as_number("s + out.elements.get(N) + "."s + s(Name) + ")"s)

# The sum of two numbers.
cls<UIValue A, UIValue B> Add:
    A left
    B right

fun<G, Language L, A, B> value_code(Emitter<G, L> out, Add<A, B> value) -> ValueCode:
    let left = given_code(out, value.left)
    let right = given_code(out, value.right)
    if left.optional or right.optional:
        error_at(out.event_location, "Selected and Call cannot be added to other arguments"s)
    return known_code(out, left.code + " + "s + right.code)

# The value that a click stored with `Select<Name>`. The action is not legal
# while nothing is selected.
cls<StringLiteral Name> Selected:
    Bool unused

fun<G, Language L, StringLiteral Name> value_code(Emitter<G, L> out, Selected<Name> value) -> ValueCode:
    return optional_code(out, "selected(state, "s + quoted(out, Name) + ")"s)

# What the function F of the game returns for the game and the arguments, as
# in OnClick<GamePlaceBlip, Call<spawn_index, X, Y>>. F takes the game
# followed by Int arguments and returns an Int. The click is not legal when
# the precondition of F does not hold, or when the action rejects the
# result, as a BInt does with a number out of its bounds.
cls<Function F, UIValue... Args> Call:
    Args args...

fun<G, Language L, Function F, Args...> value_code(Emitter<G, L> out, Call<F, Args...> value) -> ValueCode:
    let arguments : Vector<String>
    for name, given of value:
        arguments.append(given_code(out, given).code)
    if call_arity(F, G) != arguments.size():
        signature_error(out, out.event_location, function_name(F), type_name(G), "Int", arguments.size())
    return optional_code(out, call_code(out, function_name(F), arguments))

# ---- the arguments of buttons

# The value that a button stands for. An argument with this has a button for
# each of its values.
cls OwnValue:
    Bool unused

fun<G, Language L> value_code(Emitter<G, L> out, OwnValue value) -> ValueCode:
    let result : ValueCode
    result.own = true
    return result

# Where the buttons of ActionButtons, and the targets of ActionSpots, take the
# arguments of an action from: by the type of the argument, or by its path in
# the action. An argument without a rule has a button for each value.
#
#     map argument:
#         UnitId -> Selected<"unit">
#         GameHeal.amount -> Constant<1>
#
# An argument that is a class receives the numbers in its fields, in order. A
# rule for the class gives its only number, as UnitId above, and the fields of
# one without a rule have rules of their own, as GameMove.position.x.
map argument -> UIValue:
    for<T> T -> OwnValue

# Names for the values of an argument, from the smallest.
cls<Int Count, StringLiteral[Count] Names> Titles:
    Vector<String> names

    fun init():
        self.names.init()
        let i = 0
        while i < Count:
            self.names.append(s(Names[i]))
            i = i + 1

# How the buttons call the values of an argument, by its type or by its path in
# the action. Those without a rule are called as the members of an enum, "no"
# and "yes" for a Bool, or the numbers of a BInt.
#
#     map value_titles:
#         GameTurn.side -> Titles<["left", "right"]>
map value_titles -> Exactly<Titles>:
    for<T> T -> Titles<[]>
