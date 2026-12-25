# RUN: not rlc %s -o %t -i %stdlib 2>&1 | FileCheck %s

cls<Function F> Ref:
    Bool unused

fun half(Int a) -> Int:
    return a / 2

fun<Function F> call(Ref<F> function) -> Int:
    # CHECK: function_reference_call_error.rl:[[@LINE+1]]:{{.*}}error: half, given as F, cannot be called with (Bool)
    let result = F(true)
    return 0

fun main() -> Int:
    let function : Ref<half>
    return call(function)
