# ui.action_input

Where the buttons made from actions get the arguments. `ui.scene` imports
this.

```rlc
import ui.action_input
```

It also imports [`ui.ui_value`](../ui/ui_value.md).

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/ui/action_input.rl)

## ActionInput

```rlc
trait<T> ActionInput:
    fun is_action_input(T input)
```

What a rule of `input` gives: a `UIValue`, or `Values` or a `Choice` to have a
button for each value.

**Satisfied by:** [`Add`](../ui/ui_value.md#add), [`Call`](../ui/ui_value.md#call), [`Choice`](#choice), [`Constant`](../ui/ui_value.md#constant), [`Get`](../ui/ui_value.md#get), [`Index`](../ui/collection_index.md#index), [`Selected`](../ui/ui_value.md#selected), [`Values`](#values).

## Values

```rlc
cls Values
```

A button for each value of an argument, titled with the names of the
members of an enum, "no" and "yes" for a Bool, or the numbers of a BInt.

**Satisfies:** [`ActionInput`](#actioninput), [`UIChoice`](../ui/bindings.md#uichoice).

## Choice

```rlc
cls<Int Count, StringLiteral[Count] Names> Choice
```

As Values, titled with Names, one for each value from the smallest, as in
Choice\<\["left", "right"\]> for a BInt\<0, 2>.

**Satisfies:** [`ActionInput`](#actioninput), [`UIChoice`](../ui/bindings.md#uichoice).

## input

```rlc
map input -> ActionInput:
    for<T> T -> Values
```

Where ActionButtons takes the argument of an action from, by its type or
by its path in the action: a Values, a Choice, or what OnClick takes.

```rl
map input:
    UnitId -> Selected<"unit">
    GameHeal.amount -> Constant<1>
```

An argument that is a class receives the numbers in its fields, in order. A
rule for the class gives its only number, as UnitId above, and the fields of
one without a rule have rules of their own, as GameMove.position.x.
