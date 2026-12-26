# RUN: split-file %s %t
# RUN: rlc %t/good.rl -o %t/good%exeext -i %stdlib && %t/good%exeext
# RUN: rlc %t/good.rl -i %stdlib --interpret
# RUN: rlc %t/kinds.rl -i %stdlib --format -o - | FileCheck %s --check-prefix=FORMAT
# RUN: not rlc %t/unused.rl -i %stdlib -o %t/bad 2>&1 | FileCheck %s --check-prefix=UNUSED
# RUN: not rlc %t/generic.rl -i %stdlib -o %t/bad 2>&1 | FileCheck %s --check-prefix=GENERIC
# RUN: not rlc %t/generic.rl -i %stdlib --interpret 2>&1 | FileCheck %s --check-prefix=GENERIC
# RUN: not rlc %t/computed.rl -i %stdlib -o %t/bad 2>&1 | FileCheck %s --check-prefix=COMPUTED
# RUN: not rlc %t/function.rl -i %stdlib -o %t/bad 2>&1 | FileCheck %s --check-prefix=FUNCTION
# RUN: not rlc %t/generated.rl -i %stdlib -o %t/bad 2>&1 | FileCheck %s --check-prefix=GENERATED
# RUN: not rlc %t/unknown.rl -i %stdlib -o %t/bad 2>&1 | FileCheck %s --check-prefix=UNKNOWN
# RUN: not rlc %t/two.rl -i %stdlib -o %t/bad 2>&1 | FileCheck %s --check-prefix=TWO
# RUN: not rlc %t/different.rl -i %stdlib -o %t/bad 2>&1 | FileCheck %s --check-prefix=DIFFERENT

# A map says with a trait what its rules give, also those in other files.

# FORMAT: map kind_of -> Widget: # what shows each type
# FORMAT-NEXT: for<T> T -> Label

# UNUSED: unused.rl:3:12: error: Circle is not a Widget, so kind_of cannot give it
# GENERIC: generic.rl:3:20: error: Circle is not a Widget, so kind_of cannot give it
# GENERIC-NOT: error:
# COMPUTED: computed.rl:8:15: error: Circle is not a Widget, so kind_of cannot give it
# FUNCTION: function.rl:3:12: error: Circle is not a Widget, so kind_of cannot give it
# GENERATED: generated.rl:6:12: error: GameMove is not a Widget, so kind_of cannot give it
# UNKNOWN: unknown.rl:1:16: error: No known trait named Gadget
# TWO: two.rl:3:16: error: the trait of a map must have one parameter, but Shows has 2
# DIFFERENT: different.rl:4:16: error: map kind_of already gives a Widget
# DIFFERENT: kinds.rl:19:16: remark: Declared here

#--- kinds.rl
trait<T> Widget:
    fun is_widget(T kind)

cls Label:
    Int text

cls Circle:
    Int radius

cls<T> Framed:
    T child

fun is_widget(Label kind):
    return

fun<T> is_widget(Framed<T> kind):
    return

map kind_of -> Widget: # what shows each type
    for<T> T -> Label

#--- good.rl
import kinds

fun chosen(type T) -> type:
    if T is Bool:
        return Label
    return Framed<T>

map kind_of:
    Int -> Framed<kind_of(Bool)>
    Bool, Float -> chosen(Bool)
    for<T> T[2] -> chosen(T)
    GameMove -> GameMove

@classes
act play() -> Game:
    act move(Int amount)

fun is_widget(GameMove kind):
    return

fun main() -> Int:
    let number : kind_of(Int)
    let pair : kind_of(Int[2])
    let move : kind_of(GameMove)
    let other : kind_of(Game)
    if number is Framed<Label> and pair is Framed<Int> and move is GameMove and other is Label:
        return 0
    return 1

#--- unused.rl
import kinds
map kind_of:
    Int -> Circle
fun main() -> Int:
    return 0

#--- generic.rl
import kinds
map kind_of:
    for<T> T[2] -> T
fun main() -> Int:
    let label : kind_of(Label[2])
    let circle : kind_of(Circle[2])
    return 0

#--- computed.rl
import kinds
fun chosen(type T) -> type:
    if T is Int:
        return Circle
    return Label
map kind_of:
    Float -> Label
    Int[2] -> chosen(Int)
fun main() -> Int:
    let kind : kind_of(Int[2])
    return 0

#--- function.rl
import kinds
fun kind_of(type<Int> T) -> type:
    return Circle
fun main() -> Int:
    return 0

#--- generated.rl
import kinds
@classes
act play() -> Game:
    act move(Int amount)
map kind_of:
    Int -> GameMove
fun main() -> Int:
    return 0

#--- unknown.rl
map kind_of -> Gadget:
    Int -> Int
fun main() -> Int:
    return 0

#--- two.rl
trait<A, B> Shows:
    fun shows(A a, B b)
map kind_of -> Shows:
    Int -> Int
fun main() -> Int:
    return 0

#--- different.rl
import kinds
trait<T> Other:
    fun is_other(T kind)
map kind_of -> Other:
    Int -> Label
fun main() -> Int:
    return 0
