# RUN: rlc %s -i %stdlib -o %t
# RUN: %t%exeext
# RUN: rlc %s -i %stdlib --interpret
# RUN: rlc %s -i %stdlib --format > %t.rl
# RUN: rlc %t.rl -i %stdlib --format | diff %t.rl -

import collections.vector
import string

cls<Function F> Ask:
    Bool unused

cls<Fields...> Questions:
    Fields fields...

trait<T> Answer:
    fun write(T answer, String out)

fun write(Int answer, String out):
    append_to_string(answer, out)

fun write(String answer, String out):
    out.append(answer)

fun rounds(Int game) -> Int:
    game = game + 1
    return game

fun names(Int game) -> String:
    let result = "names of "s
    append_to_string(game, result)
    return result

fun<T> size_of(T item, Vector<T> items) -> Int:
    return items.size()

fun nothing(Int game):
    game = game + 10

fun no_arguments() -> Int:
    return 3

fun<Function F> answer(Ask<F> ask, Int game) -> Int:
    let result = F(game)
    if result is Int:
        return result
    return -1

fun<Function F> run(Ask<F> ask, Int game, String out):
    out.append(function_name(F))
    out.append(" ")
    let result = F(game)
    if result is Answer:
        write(result, out)
    out.append(";")

# ignores what F returns, which can be nothing
fun<Function F> only_call(Ask<F> ask, Int game):
    F(game)

fun<Function F> constant(Ask<F> ask) -> Bool:
    let result : function_result(F)
    result = F()
    if result is Int:
        return result == 3
    return false

fun<Function F, Function G> both(Ask<F> first, Ask<G> second, Int game) -> Int:
    F(game)
    let result = G(game)
    if result is Int:
        return result
    return -1

fun half(Int x) -> Int { x % 2 == 0 }:
    return x / 2

fun<Function F> allowed(Ask<F> ask, Int x) -> Bool:
    return can F(x)

trait<T> Question:
    fun run(T ask, Int game, String out)

fun<T> run_all(T questions, Int game, String out):
    for field of questions:
        if field is Question:
            run(field, game, out)

fun main() -> Int:
    let a : Ask<rounds>
    let game = 5
    if answer(a, game) != 6 or game != 6:
        return 1
    let b : Ask<nothing>
    only_call(b, game)
    if game != 16:
        return 2
    only_call(a, game)
    if game != 17:
        return 3
    let c : Ask<no_arguments>
    if !constant(c):
        return 4
    if both(b, a, game) != 28:
        return 5
    let d : Ask<half>
    if !allowed(d, 4) or allowed(d, 5):
        return 7
    let all : Questions<Ask<names>, Ask<rounds>>
    let out : String
    run_all(all, game, out)
    if !(out == "names names of 28;rounds 29;"s):
        return 6
    return 0
