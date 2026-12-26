# ui.event

What the mouse does. `ui.scene` imports this.

```rlc
import ui.event
```

It also imports [`ui.ui_value`](../ui/ui_value.md), [`ui.clicks`](../ui/clicks.md).

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/ui/event.rl)

## Event

```rlc
trait<T> Event:
    fun<G, Language L> add_clicks(Emitter<G, L> out, T event, Vector<ResolvedClick> clicks)
```

What the mouse does on a widget, as `OnClick`. `add_clicks` appends the clicks
that it makes.

**Satisfied by:** [`Events`](#events), [`FirstLegal`](#firstlegal), [`OnClick`](#onclick), [`OnHover`](#onhover), [`OnRightClick`](#onrightclick).

## OnClick

```rlc
cls<Action, UIValue... Args> OnClick:
    Args args...
```

Makes an action when the widget is clicked. The arguments of the action come
from `Args`, in the same order.

```rl
map simulation_events:
    for<X, Y> Game.board[Y][X] -> OnClick<GameMark, X, Y>
```

**Satisfies:** [`Event`](#event).

## OnRightClick

```rlc
cls<Action, UIValue... Args> OnRightClick:
    Args args...
```

Makes an action when the widget is clicked with the right button. Here the
selected unit shoots at the one that is clicked:

```rl
map simulation_events:
    for<I> Game.units[I] -> Events<
        OnClick<Select<"unit">, I>,
        OnRightClick<GameShoot, Selected<"unit">, I>
    >
```

**Satisfies:** [`Event`](#event).

## Select

```rlc
cls<StringLiteral Name> Select
```

A click that selects instead of acting on the game. It stores a value under
Name in the state of the interface, and the widget is drawn as selected while
it holds that value. Clicking it again clears the selection. `Selected` passes
the value to an action, which is not legal while nothing is selected.

```rl
map simulation_events:
    for<I> Game.units[I] -> OnClick<Select<"unit">, I>

map argument:
    GameHeal.unit -> Selected<"unit">
```

**Satisfies:** [`SelectsValue`](../ui/clicks.md#selectsvalue).

### Functions on Select

```rlc
fun<StringLiteral Name> selection_name(Select<Name> select) -> StringLiteral
```

## OnHover

```rlc
cls<Exactly<Select> S, UIValue... Args> OnHover:
    Args args...
```

A `Select` that is made as soon as the mouse is over the widget, and stays
until it is over another one. A `Tooltip` shows what it selects.

```rl
map simulation_events:
    for<I> Game.units[I] -> OnHover<Select<"looked">, I>
```

**Satisfies:** [`Event`](#event).

## ActionFrom

```rlc
cls<Function F> ActionFrom
```

The action that a function returns, for a click that means a different action
from time to time. The function takes the game followed by Int arguments, and
returns an action of the game or an AnyGameAction. It is called to know
whether the click is legal, so it must leave the game as it is: the interface
applies the action. Here a click heals a unit by as much as it lacks:

```rl
fun heal_fully(Game game, Int unit) -> GameHeal:
    let action : GameHeal
    action.unit = unit
    action.amount = 10 - game.units[unit].health
    return action

map simulation_events:
    for<I> Game.units[I] -> OnClick<ActionFrom<heal_fully>, I>
```

**Satisfies:** [`FunctionAction`](../ui/clicks.md#functionaction).

### Functions on ActionFrom

```rlc
fun<Function F> action_function(ActionFrom<F> action) -> StringLiteral
```

## Events

```rlc
cls<Event... Handlers> Events:
    Handlers handlers...
```

More than one event on the same widget.

```rl
map simulation_events:
    for<I> Game.units[I] -> Events<
        OnClick<Select<"unit">, I>,
        OnRightClick<GameHeal, I, Constant<1>>
    >
```

**Satisfies:** [`Event`](#event).

## FirstLegal

```rlc
cls<Event... Handlers> FirstLegal:
    Handlers handlers...
```

Clicks that share a button, of which the first that is legal is made. The
order is that of the list. Here a click on a unit shoots at it with the
selected one, or heals it when that is not legal:

```rl
map simulation_events:
    for<I> Game.units[I] -> FirstLegal<
        OnClick<GameShoot, Selected<"unit">, I>,
        OnClick<GameHeal, I, Constant<1>>
    >
```

**Satisfies:** [`Event`](#event).

## events

```rlc
map events -> Event:
    for<T> T -> Events<>
```

The events of each widget. A program adds rules to make what it shows
clickable.

## simulation_events

```rlc
map simulation_events -> Event:
    for<T> T -> Events<>
```

The events of each type or place of the game, which the first widget that
takes clicks receives.

## Functions

```rlc
fun<G, Language L, Action, Args...> add_clicks(
    Emitter<G, L> out,
    OnClick<Action, Args...> event,
    Vector<ResolvedClick> clicks
)
fun<G, Language L, Action, Args...> add_clicks(
    Emitter<G, L> out,
    OnRightClick<Action, Args...> event,
    Vector<ResolvedClick> clicks
)
fun<G, Language L, S, Args...> add_clicks(
    Emitter<G, L> out,
    OnHover<S, Args...> event,
    Vector<ResolvedClick> clicks
)
fun<G, Language L, Function F> check_action_function(
    Emitter<G, L> out,
    ActionFrom<F> action,
    Int count
)
fun<G, Language L, Handlers...> add_clicks(
    Emitter<G, L> out,
    Events<Handlers...> event,
    Vector<ResolvedClick> clicks
)
fun<G, Language L, Handlers...> add_clicks(
    Emitter<G, L> out,
    FirstLegal<Handlers...> event,
    Vector<ResolvedClick> clicks
)
```
