# RUN: rlc %s -i %stdlib -o %t
# RUN: %t%exeext
# RUN: rlc %s -i %stdlib --interpret

fun twice(Int x) -> Int:
    return x * 2

fun apply_to((Int -> Int) f, Int x) -> Int:
    return f(x)

fun<R> apply_any((Int -> R) f, Int x) -> R:
    return f(x)

fun _hidden((Int -> Int) _f, Int x) -> Int:
    return _f(x)

fun is_two(Int x) -> Bool:
    return x == 2

fun main() -> Int:
    if apply_to(twice, 3) != 6:
        return 1
    if apply_any(twice, 4) != 8 or !apply_any(is_two, 2):
        return 2
    return _hidden(twice, 0)
