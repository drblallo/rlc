# ui.ui_value

The numbers that an interface gives to the actions and to the functions of a
game. `ui.scene` imports this.

```rlc
import ui.ui_value
```

It also imports [`ui.emitter`](../ui/emitter.md), [`ui.signatures`](../ui/signatures.md).

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/ui/ui_value.rl)

## UIValue

```rlc
trait<T> UIValue:
    fun<G, Language L> value_code(Emitter<G, L> out, T value) -> ValueCode
```

A number that the interface gives to an action or to a function: a
`Constant`, the position of what is clicked, what is `Selected`. `value_code`
returns how the interface computes it.

**Satisfied by:** [`Add`](#add), [`Call`](#call), [`Constant`](#constant), [`OwnValue`](#ownvalue), [`Selected`](#selected).

## Constant

```rlc
cls<Int N> Constant
```

Always the same number.

```rl
map simulation_events:
    for<I> Game.units[I] -> OnClick<GameHeal, I, Constant<1>>
```

**Satisfies:** [`UIValue`](#uivalue).

## PathIndex

```rlc
cls<T, Int N> PathIndex
```

The position of an element in its collection. It is not written: it is what
the I of `for<I>` stands for. N counts the collections around the element, from
the outermost, so Y is PathIndex\<Int, 0> here, and X is PathIndex\<Int, 1>:

```rl
map simulation_events:
    for<X, Y> Game.board[Y][X] -> OnClick<GameMark, X, Y>
```

## Get

```rlc
cls<Exactly<PathIndex> I, StringLiteral Name> Get:
    I index
```

The field Name of the element at the position I, also inside of a child
widget. Here the action takes the id of the unit instead of its position:

```rl
map simulation_events:
    for<I> Game.units[I] -> OnClick<GamePick, Get<I, "id">>
```

## Add

```rlc
cls<UIValue A, UIValue B> Add:
    A left
    B right
```

The sum of two numbers. Here the first unit has the number 1:

```rl
map simulation_events:
    for<I> Game.units[I] -> OnClick<GamePick, Add<I, Constant<1>>>
```

**Satisfies:** [`UIValue`](#uivalue).

## Selected

```rlc
cls<StringLiteral Name> Selected
```

The value that a click stored with `Select`. The action is not legal
while nothing is selected.

```rl
map argument:
    GameHeal.unit -> Selected<"unit">

map simulation_events:
    for<I> Game.units[I] -> OnClick<Select<"unit">, I>
```

**Satisfies:** [`UIValue`](#uivalue).

## Call

```rlc
cls<Function F, UIValue... Args> Call:
    Args args...
```

What the function F of the game returns for the game and the arguments. F
takes the game followed by Int arguments and returns an Int. The click is not
legal when the precondition of F does not hold, or when the action rejects the
result, as a BInt does with a number out of its bounds.

```rl
fun missing_health(Game game, Int unit) -> Int:
    return 10 - game.units[unit].health

map simulation_events:
    for<I> Game.units[I] -> OnClick<GameHeal, I, Call<missing_health, I>>
```

**Satisfies:** [`UIValue`](#uivalue).

## Functions

```rlc
fun<G, Language L> known_code(Emitter<G, L> out, String code) -> ValueCode
```

Returns a number that always has a value.

```rlc
fun<G, Language L> optional_code(Emitter<G, L> out, String code) -> ValueCode
```

Returns a number that has no value at times.

```rlc
fun<G, Language L, V> any_code(Emitter<G, L> out, V value) -> ValueCode
```

Returns how the interface computes a value, whose type is a `UIValue`.

```rlc
fun<G, Language L, V> given_code(Emitter<G, L> out, V value) -> ValueCode
```

As `any_code`, for a value that is not that of a button.

```rlc
fun<G, Language L, Int N> value_code(Emitter<G, L> out, Constant<N> value) -> ValueCode
fun<G, Language L, Int N> value_code(
    Emitter<G, L> out,
    PathIndex<Int, N> value
) -> ValueCode
fun<G, Language L, Int N, StringLiteral Name> value_code(
    Emitter<G, L> out,
    Get<PathIndex<Int, N>, Name> value
) -> ValueCode
fun<G, Language L, A, B> value_code(Emitter<G, L> out, Add<A, B> value) -> ValueCode
fun<G, Language L, StringLiteral Name> value_code(
    Emitter<G, L> out,
    Selected<Name> value
) -> ValueCode
fun<G, Language L, Function F, Args...> value_code(
    Emitter<G, L> out,
    Call<F, Args...> value
) -> ValueCode
```

## The arguments of buttons

### OwnValue

```rlc
cls OwnValue
```

The value that a button stands for. An argument with this has a button for
each of its values. It is what an argument without a rule has, so it is only
needed to undo a rule for the type of the argument, here the enum Paint:

```rl
map argument:
    Paint -> Constant<0>
    GamePaint.color -> OwnValue
```

**Satisfies:** [`UIValue`](#uivalue).

### argument

```rlc
map argument -> UIValue:
    for<T> T -> OwnValue
```

Where the buttons of ActionButtons, and the targets of ActionSpots, take the
arguments of an action from: by the type of the argument, or by its path in
the action. An argument without a rule has a button for each value.

```rl
map argument:
    UnitId -> Selected<"unit">
    GameHeal.amount -> Constant<1>
```

An argument that is a class receives the numbers in its fields, in order. A
rule for the class gives its only number, as UnitId above, and the fields of
one without a rule have rules of their own, as GameMove.position.x.

### Titles

```rlc
cls<Int Count, StringLiteral[Count] Names> Titles:
    Vector<String> names
```

Names for the values of an argument, from the smallest.

#### Methods of Titles

```rlc
fun init()
```

### value_titles

```rlc
map value_titles -> Exactly<Titles>:
    for<T> T -> Titles<[]>
```

How the buttons call the values of an argument, by its type or by its path in
the action. Those without a rule are called as the members of an enum, "no"
and "yes" for a Bool, or the numbers of a BInt.

```rl
map value_titles:
    GameTurn.side -> Titles<["left", "right"]>
```

### Functions

```rlc
fun<G, Language L> value_code(Emitter<G, L> out, OwnValue value) -> ValueCode
```
