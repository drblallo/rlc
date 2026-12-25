# RUN: rlc %s -o %t -i %stdlib
# RUN: %t%exeext
# RUN: rlc %s -i %stdlib --format > %t.rl
# RUN: rlc %t.rl -i %stdlib --format | diff %t.rl -

# A template calls the function given to a Function parameter.

import string

cls Point:
    Int x
    Int y

cls<Function F> Ref:
    Bool unused

fun half(Int a) -> Int {a > 2}:
    return a / 2

fun point(Int a, Bool swap) -> Point:
    let result : Point
    result.x = a
    if swap:
        result.x = 0 - a
    return result

fun takes_swap(type F) -> Bool:
    let count = 0
    for A in function_inputs(F):
        count = count + 1
    return count == 2

fun x_of(Int value) -> Int:
    return value

fun x_of(Point value) -> Int:
    return value.x

trait<T> HasX:
    fun x_of(T value) -> Int

fun<T> any_x(T value) -> Int:
    if value is HasX:
        return x_of(value)
    return 0

# only the call that F can take is there for each F
fun<Function F> call(Ref<F> function, Int value) -> Int:
    if takes_swap(F):
        return any_x(F(value, true))
    else:
        if can F(value):
            let result = F(value)
            return any_x(result)
    return -1

fun main() -> Int:
    let first : Ref<half>
    let second : Ref<point>
    if call(first, 8) != 4:
        return 1
    if call(first, 1) != -1:
        return 2
    if call(second, 5) != -5:
        return 3
    return 0
