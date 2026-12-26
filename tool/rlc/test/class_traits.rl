# RUN: split-file %s %t
# RUN: rlc %t/good.rl -o %t/good%exeext -i %stdlib && %t/good%exeext
# RUN: rlc %t/good.rl -i %stdlib --interpret
# RUN: rlc %t/shapes.rl -i %stdlib --format -o - | FileCheck %s --check-prefix=SHAPES
# RUN: rlc %t/good.rl -i %stdlib --format -o - | FileCheck %s --check-prefix=FORMAT
# RUN: not rlc %t/variable.rl -i %stdlib -o %t/bad 2>&1 | FileCheck %s --check-prefix=VARIABLE
# RUN: not rlc %t/pack.rl -i %stdlib -o %t/bad 2>&1 | FileCheck %s --check-prefix=PACK
# RUN: not rlc %t/field.rl -i %stdlib -o %t/bad 2>&1 | FileCheck %s --check-prefix=FIELD
# RUN: not rlc %t/rule.rl -i %stdlib -o %t/bad 2>&1 | FileCheck %s --check-prefix=RULE
# RUN: not rlc %t/template.rl -i %stdlib -o %t/bad 2>&1 | FileCheck %s --check-prefix=TEMPLATE
# RUN: not rlc %t/template.rl -i %stdlib --interpret 2>&1 | FileCheck %s --check-prefix=TEMPLATE
# RUN: not rlc %t/unknown.rl -i %stdlib -o %t/bad 2>&1 | FileCheck %s --check-prefix=UNKNOWN

# Traits on the template parameters of a class.

# SHAPES: cls<Widget K> Framed:
# SHAPES: cls<Widget... Kinds> Column:
# SHAPES: cls<Widget First, Widget... Rest> Several:
# FORMAT: fun<Widget... Kinds> count(Column<Kinds...> kind) -> Int:

# VARIABLE: variable.rl:3:13: error: Circle is not a Widget, so it cannot be an argument of Framed
# VARIABLE: shapes.rl:{{.*}}: remark: Declared here
# PACK: pack.rl:3:13: error: Circle is not a Widget, so it cannot be an argument of Column
# FIELD: field.rl:3:13: error: Circle is not a Widget, so it cannot be an argument of Framed
# RULE: rule.rl:3:5: error: Circle is not a Widget, so it cannot be an argument of Framed
# TEMPLATE: template.rl:3:13: error: Circle is not a Widget, so it cannot be an argument of Framed
# TEMPLATE-NOT: error:
# UNKNOWN: error: No known trait named Gadget

#--- shapes.rl
trait<T> Widget:
    fun is_widget(T kind)

cls Label:
    Int text

cls Circle:
    Int radius

cls<Widget K> Framed:
    K child
    Int padding

    fun init():
        self.padding = 3

    fun get() -> Int:
        return self.padding

cls<Widget... Kinds> Column:
    Kinds children...

cls<Widget First, Widget... Rest> Several:
    First first
    Rest rest...

# inherits what Framed asks
cls<T> Holder:
    Framed<T> held

fun is_widget(Label kind):
    return

fun<Widget K> is_widget(Framed<K> kind):
    return

fun<Kinds...> is_widget(Column<Kinds...> kind):
    return

#--- good.rl
import shapes

fun<Widget... Kinds> count(Column<Kinds...> kind) -> Int:
    let total = 0
    for name, child of kind:
        total = total + 1
    return total

# K is not known to be a Widget here, only once wrap is called
fun<K> wrap(K child) -> Int:
    let framed : Framed<K>
    return framed.get()

fun<K> wrap_if_possible(K child) -> Int:
    if child is Widget:
        let framed : Framed<K>
        return framed.get()
    return 0

map kind_of:
    for<T> T[2] -> Framed<T>
    Int -> Column<Label, Framed<Label>>

# a type an action makes, which is not known before it is checked
using Late = Framed<GameMove>

@classes
act play(frm Framed<Label> start) -> Game:
    frm nested : Framed<Framed<Label>>
    frm several : Several<Label, Label, Framed<Label>>
    act move(Int amount)
    nested.padding = amount

fun is_widget(GameMove kind):
    return

fun main() -> Int:
    let label : Label
    let circle : Circle
    let holder : Holder<Label>
    let column : kind_of(Int)
    let pair : kind_of(Label[2])
    let late : Late
    let game = play(pair)
    game.move(4)
    if game.nested.get() != 4 or late.get() != 3:
        return 1
    if count(column) != 2 or holder.held.get() != 3:
        return 2
    if wrap(label) != 3 or wrap_if_possible(label) != 3 or wrap_if_possible(circle) != 0:
        return 3
    return 0

#--- variable.rl
import shapes
fun main() -> Int:
    let f : Framed<Circle>
    return 0

#--- pack.rl
import shapes
fun main() -> Int:
    let f : Column<Label, Circle>
    return 0

#--- field.rl
import shapes
fun main() -> Int:
    let f : Holder<Circle>
    return 0

#--- rule.rl
import shapes
map kind_of:
    Int -> Framed<Circle>
fun main() -> Int:
    let f : kind_of(Int)
    return 0

#--- template.rl
import shapes
fun<K> wrap(K child) -> Int:
    let f : Framed<K>
    return f.get()
fun main() -> Int:
    let circle : Circle
    return wrap(circle)

#--- unknown.rl
cls<Gadget K> Framed:
    K child
fun main() -> Int:
    return 0
