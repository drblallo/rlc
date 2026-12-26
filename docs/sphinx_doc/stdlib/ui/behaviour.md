# ui.behaviour

Which widgets take the clicks on them. `ui.scene` imports this.

```rlc
import ui.behaviour
```

It also imports [`ui.drawable`](../ui/drawable.md).

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/ui/behaviour.rl)

## Behaviour

```rlc
trait<T> Behaviour:
    fun is_behaviour(T behaviour)
```

Whether a widget takes the clicks on it: `ClickTarget` or `PassiveWidget`.

**Satisfied by:** [`ClickTarget`](#clicktarget), [`PassiveWidget`](#passivewidget).

## ClickTarget

```rlc
cls ClickTarget
```

What `behaviours` gives for the widgets that take a click.

**Satisfies:** [`Behaviour`](#behaviour).

## PassiveWidget

```rlc
cls PassiveWidget
```

What `behaviours` gives for the widgets that leave the click to those around
them.

**Satisfies:** [`Behaviour`](#behaviour).

## behaviours

```rlc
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
```

Whether each kind takes the clicks on it.
