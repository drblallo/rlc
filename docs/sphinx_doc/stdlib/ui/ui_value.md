# ui.ui_value

The numbers that an interface gives to the actions and to the functions of a
game. `ui.scene` imports this.

```rlc
import ui.ui_value
```

It also imports [`ui.collection_index`](../ui/collection_index.md).

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/ui/ui_value.rl)

## UIValue

```rlc
trait<T> UIValue:
    fun is_ui_value(T value)
```

A number that the interface gives to an action or to a function: a
`Constant`, the position of what is clicked, what is `Selected`.

**Satisfied by:** [`Add`](#add), [`Call`](#call), [`Constant`](#constant), [`Get`](#get), [`Index`](../ui/collection_index.md#index), [`Selected`](#selected).

## Constant

```rlc
cls<Int N> Constant
```

Integer expressions in positional event arguments.

**Satisfies:** [`ActionInput`](../ui/action_input.md#actioninput), [`UIValue`](#uivalue).

## Add

```rlc
cls<UIValue L, UIValue R> Add:
    L left
    R right
```

The sum of two arguments.

**Satisfies:** [`ActionInput`](../ui/action_input.md#actioninput), [`UIValue`](#uivalue).

## Get

```rlc
cls<CollectionIndex I, StringLiteral Name> Get:
    I index
```

The collection element corresponding to I, even inside a child widget.

**Satisfies:** [`ActionInput`](../ui/action_input.md#actioninput), [`UIValue`](#uivalue).

## Selected

```rlc
cls<StringLiteral Name> Selected
```

The value that a click stored with `Select<Name>`, as an argument of an
event.

**Satisfies:** [`ActionInput`](../ui/action_input.md#actioninput), [`UIValue`](#uivalue).

## Call

```rlc
cls<Function F, UIValue... Args> Call:
    Args args...
```

What the exported function F returns for the game and the arguments, as
in OnClick\<GamePlaceBlip, Call\<spawn_index, X, Y>>. F takes the game
followed by Int arguments and returns an Int. The click is not legal when
the precondition of F does not hold, or when the action rejects the
result, as a BInt does with a number out of its bounds.

**Satisfies:** [`ActionInput`](../ui/action_input.md#actioninput), [`UIValue`](#uivalue).
