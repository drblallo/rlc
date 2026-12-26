# Which widgets take the clicks on them. `ui.scene` imports this.

import ui.drawable

# Whether a widget takes the clicks on it: `ClickTarget` or `PassiveWidget`.
trait<T> Behaviour:
    fun is_behaviour(T behaviour)

# What `behaviours` gives for the widgets that take a click.
cls ClickTarget:
    Bool unused

fun is_behaviour(ClickTarget behaviour):
    return

# What `behaviours` gives for the widgets that leave the click to those around
# them.
cls PassiveWidget:
    Bool unused

fun is_behaviour(PassiveWidget behaviour):
    return

# Whether each kind takes the clicks on it.
map behaviours -> Behaviour:
    for<K, H...> WithEvents<K, H...> -> behaviours(K)
    for<T> T -> PassiveWidget
    for<StringLiteral Title, Handlers...> Button<Title, Handlers...> -> ClickTarget
    for<Int N, Face[N] Faces> Cell<N, Faces> -> ClickTarget
    for<Circle C> Ring<C> -> ClickTarget
    for<Rectangle R> Filled<R> -> ClickTarget
    for<Function F, Circle C, K> Disc<F, C, K> -> ClickTarget
    for<K> Framed<K> -> ClickTarget
    for<StringLiteral P, Int W, Int H> PictureOf<P, W, H> -> ClickTarget
