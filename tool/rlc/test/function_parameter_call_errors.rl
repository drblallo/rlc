# RUN: split-file %s %t
# RUN: not rlc %t/arguments.rl -i %stdlib -o %t/out 2>&1 | FileCheck %s --check-prefix=ARGUMENTS
# RUN: not rlc %t/nothing.rl -i %stdlib -o %t/out 2>&1 | FileCheck %s --check-prefix=NOTHING
# RUN: not rlc %t/argument.rl -i %stdlib -o %t/out 2>&1 | FileCheck %s --check-prefix=VALUE

#--- arguments.rl
cls<Function F> Ask:
    Bool unused
fun wants_float(Float x) -> Int:
    return 1
fun<Function F> run(Ask<F> ask):
    F(3)
fun main() -> Int:
    let a : Ask<wants_float>
    run(a)
    return 0
# ARGUMENTS: arguments.rl:6:{{.*}} error: The template argument wants_float has type (Float) -> Int, it cannot be called with (Int)

#--- nothing.rl
cls<Function F> Ask:
    Bool unused
fun nothing():
    return
fun<Function F> run(Ask<F> ask):
    let x = F()
fun main() -> Int:
    let a : Ask<nothing>
    run(a)
    return 0
# NOTHING: nothing.rl:6:{{.*}} error: Call of void returning function cannot be used as expression

#--- argument.rl
fun wrong((Int -> Int) f) -> Int:
    return f(true)
fun twice(Int x) -> Int:
    return x * 2
fun main() -> Int:
    return wrong(twice)
# VALUE: argument.rl:2:12: error: Could not find matching function f(Bool)
