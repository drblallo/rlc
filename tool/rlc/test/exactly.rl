# RUN: split-file %s %t
# RUN: rlc %t/good.rl -o %t/good%exeext -i %stdlib && %t/good%exeext
# RUN: rlc %t/good.rl -i %stdlib --interpret
# RUN: rlc %t/kinds.rl -i %stdlib --format -o - | FileCheck %s --check-prefix=FORMAT
# RUN: rlc %t/kinds.rl -i %stdlib --format -o %t/again.rl && rlc %t/again.rl -i %stdlib --format -o - | diff - %t/again.rl
# RUN: not rlc %t/argument.rl -i %stdlib -o %t/bad 2>&1 | FileCheck %s --check-prefix=ARGUMENT
# RUN: not rlc %t/pack.rl -i %stdlib -o %t/bad 2>&1 | FileCheck %s --check-prefix=PACK
# RUN: not rlc %t/generic.rl -i %stdlib -o %t/bad 2>&1 | FileCheck %s --check-prefix=GENERIC
# RUN: not rlc %t/generic.rl -i %stdlib --interpret 2>&1 | FileCheck %s --check-prefix=GENERIC
# RUN: not rlc %t/map.rl -i %stdlib -o %t/bad 2>&1 | FileCheck %s --check-prefix=MAP
# RUN: not rlc %t/unknown.rl -i %stdlib -o %t/bad 2>&1 | FileCheck %s --check-prefix=UNKNOWN
# RUN: not rlc %t/unknown_map.rl -i %stdlib -o %t/bad 2>&1 | FileCheck %s --check-prefix=UNKNOWNMAP
# RUN: not rlc %t/function.rl -i %stdlib -o %t/bad 2>&1 | FileCheck %s --check-prefix=FUNCTION

# Exactly<Name> is written where a trait goes, and accepts only the class Name.

# FORMAT: cls<Exactly<Circle> K, StringLiteral Name> Named:
# FORMAT: cls<Exactly<Circle>... Ks> Group:
# FORMAT: map shape_of -> Exactly<Circle>:

# ARGUMENT: argument.rl:3:1: error: Square is not a Circle, so it cannot be an argument of Named
# ARGUMENT: kinds.rl:7:1: remark: Declared here
# PACK: error: Square is not a Circle, so it cannot be an argument of Group
# GENERIC: error: Int is not a Circle, so it cannot be an argument of Named
# MAP: map.rl:3:13: error: Square is not a Circle, so shape_of cannot give it
# UNKNOWN: unknown.rl:1:1: error: No known class named Circl
# UNKNOWNMAP: unknown_map.rl:1:17: error: No known class named Circl
# FUNCTION: error: Exactly<Circle> can only constrain the parameters of a class

#--- kinds.rl
cls<Int Radius> Circle:
    Bool unused

cls Square:
    Int side

cls<Exactly<Circle> K, StringLiteral Name> Named:
    K kind

cls<Exactly<Circle>... Ks> Group:
    Ks kinds...

map shape_of -> Exactly<Circle>:
    for<T> T -> Circle<1>

#--- good.rl
import kinds

using Big = Circle<9>

fun<Int N, StringLiteral Name> radius(Named<Circle<N>, Name> x) -> Int:
    return N

# whether K is a Circle is checked once it is known
fun<K> wrap(K kind) -> Int:
    let named : Named<K, "a">
    return 1

fun main() -> Int:
    let big : Big
    let group : Group<Circle<1>, Big>
    let shape : shape_of(Int)
    let named : Named<Big, "a">
    return wrap(big) + wrap(shape) + radius(named) - 11

#--- argument.rl
import kinds

fun wrong(Bool x) -> Named<Square, "a">:
    let result : Named<Square, "a">
    return result

#--- pack.rl
import kinds

fun wrong() -> Bool:
    let x : Group<Circle<1>, Square>
    return true

#--- generic.rl
import kinds

fun<K> wrap(K kind) -> Bool:
    let named : Named<K, "a">
    return true

fun main() -> Int:
    wrap(3)
    return 0

#--- map.rl
import kinds
map shape_of:
    Bool -> Square

#--- unknown.rl
cls<Exactly<Circl> K> Named:
    K kind

#--- unknown_map.rl
map shape_of -> Exactly<Circl>:
    Int -> Int

#--- function.rl
import kinds

fun<Exactly<Circle> K> wrong(K kind) -> Bool:
    return true
