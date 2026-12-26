# RUN: split-file %s %t
# RUN: rlc %t/good.rl -o %t/good%exeext -i %stdlib && %t/good%exeext
# RUN: rlc %t/good.rl -i %stdlib --interpret
# RUN: rlc %t/good.rl -i %stdlib --format -o - | FileCheck %s --check-prefix=FORMAT
# RUN: rlc %t/good.rl -i %stdlib --format -o %t/again.rl && rlc %t/again.rl -o %t/again%exeext -i %stdlib && %t/again%exeext
# RUN: not rlc %t/type.rl -i %stdlib -o %t/bad 2>&1 | FileCheck %s --check-prefix=TYPE
# RUN: not rlc %t/last.rl -i %stdlib -o %t/bad 2>&1 | FileCheck %s --check-prefix=LAST
# RUN: not rlc %t/constrained.rl -i %stdlib -o %t/bad 2>&1 | FileCheck %s --check-prefix=CONSTRAINED

# The parameters of a trait can receive values, as those of classes do.

# FORMAT: trait<Language L, K> Emittable:
# FORMAT-NEXT: fun<G> emit(Emitter<G, L> out, K widget) -> Int
# FORMAT: if widget is Emittable<Language::python>:
# FORMAT: if widget is Emittable<L>:

# TYPE: error: the parameter L of Emittable expects a value of type Language, not the type Int
# LAST: last.rl:1:1: error: the last parameter of a trait is the type that has it, so N cannot be a value
# CONSTRAINED: constrained.rl:4:1: error: the parameter K of a trait can be a type or a value, as in trait<Int N, T>

#--- good.rl
enum Language:
    python
    javascript

cls<G, Language L> Emitter:
    Int unused

trait<Language L, K> Emittable:
    fun<G> emit(Emitter<G, L> out, K widget) -> Int

trait<Int N, K> Sized:
    fun first(K widget, Int[N] values) -> Int

cls Label:
    Int text

cls Picture:
    Int file

fun<G> emit(Emitter<G, Language::python> out, Label widget) -> Int:
    return 1

fun<G, Language L> emit(Emitter<G, L> out, Picture widget) -> Int:
    return 2

fun first(Label widget, Int[2] values) -> Int:
    return values[1]

fun<K> in_python(K widget) -> Bool:
    if widget is Emittable<Language::python>:
        return true
    return false

fun<G, Language L, K> write(Emitter<G, L> out, K widget) -> Int:
    if widget is Emittable<L>:
        return emit(out, widget)
    return 0

fun main() -> Int:
    let python : Emitter<Bool, Language::python>
    let javascript : Emitter<Bool, Language::javascript>
    let label : Label
    let picture : Picture
    if write(python, label) != 1 or write(javascript, label) != 0:
        return 1
    if write(python, picture) != 2 or write(javascript, picture) != 2:
        return 2
    if !in_python(label) or in_python(3):
        return 3
    if !(label is Sized<2>) or label is Sized<3>:
        return 4
    return 0

#--- type.rl
enum Language:
    python

trait<Language L, K> Emittable:
    fun emit(K widget) -> Int

fun<K> ask(K widget) -> Bool:
    return widget is Emittable<Int>

fun main() -> Int:
    return int(ask(3))

#--- last.rl
trait<K, Int N> Sized:
    fun first(K widget) -> Int

#--- constrained.rl
trait<T> Widget:
    fun is_widget(T kind)

trait<Widget K, T> Shown:
    fun shown(K kind, T value)
