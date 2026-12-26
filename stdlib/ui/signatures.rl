# What the functions that a scene names take and return. They are checked when
# the interface is generated.

import action
import string
import diagnostics
import ui.emitter

# Returns how many `Int` arguments F takes after the game G, or -1 when it
# takes something else.
fun arity_after_game(type F, type G) -> Int:
    let count = -1
    for A in function_inputs(F):
        if count == -1:
            if !(A is G):
                return -1
        else:
            if !(A is Int):
                return -1
        count = count + 1
    return count

# As `arity_after_game`, but -1 also when F does not return an `Int`.
fun call_arity(type F, type G) -> Int:
    if !(function_result(F) is Int):
        return -1
    return arity_after_game(F, G)

# Whether F returns a `Bool`.
fun returns_bool(type F) -> Bool:
    return function_result(F) is Bool

# Whether F returns an `Int`.
fun returns_int(type F) -> Bool:
    return function_result(F) is Int

# Whether F returns an action of the game G, or one of several.
fun returns_action(type F, type G) -> Bool:
    return function_result(F) is ApplicableTo<G>

# Whether F takes a V, and maybe the viewer after it.
fun asks_about(type F, type V) -> Bool:
    let count = 0
    for A in function_inputs(F):
        if count == 0:
            if !(A is V):
                return false
        else:
            if !(A is Int):
                return false
        count = count + 1
    return count == 1 or count == 2

# Whether a function that `asks_about` something also takes the viewer.
fun asks_viewer(type F) -> Bool:
    let count = 0
    for A in function_inputs(F):
        count = count + 1
    return count == 2

# Whether F takes the game G and then the action A.
fun animates(type F, type G, type A) -> Bool:
    let count = 0
    for T in function_inputs(F):
        if count == 0:
            if !(T is G):
                return false
        else:
            if !(T is A):
                return false
        count = count + 1
    return count == 2

# Stops with an error that says what a function must return and take: the game,
# and `count` numbers.
fun<G, Language L> signature_error(Emitter<G, L> out, StringLiteral location, StringLiteral function, StringLiteral game, StringLiteral result, Int count):
    let message = s(function) + " must return "s + s(result) + " and take "s + s(game)
    let i = 0
    while i < count:
        message.append(", Int")
        i = i + 1
    error_at(location, message)
