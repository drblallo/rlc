# Where the buttons made from actions get the arguments. `ui.scene` imports
# this.

import ui.ui_value

# What a rule of `input` gives: a `UIValue`, or `Values` or a `Choice` to have a
# button for each value.
trait<T> ActionInput:
    fun is_action_input(T input)

fun<UIValue V> is_action_input(V input):
    return

# A button for each value of an argument, titled with the names of the
# members of an enum, "no" and "yes" for a Bool, or the numbers of a BInt.
cls Values:
    Bool unused

fun is_action_input(Values input):
    return

# As Values, titled with Names, one for each value from the smallest, as in
# Choice<["left", "right"]> for a BInt<0, 2>.
cls<Int Count, StringLiteral[Count] Names> Choice:
    Bool unused

fun<Int Count, StringLiteral[Count] Names> is_action_input(Choice<Count, Names> input):
    return

# Where ActionButtons takes the argument of an action from, by its type or
# by its path in the action: a Values, a Choice, or what OnClick takes.
#
#     map input:
#         UnitId -> Selected<"unit">
#         GameHeal.amount -> Constant<1>
#
# An argument that is a class receives the numbers in its fields, in order. A
# rule for the class gives its only number, as UnitId above, and the fields of
# one without a rule have rules of their own, as GameMove.position.x.
map input -> ActionInput:
    for<T> T -> Values
