# ui.event_handler

What the mouse does. `ui.scene` imports this.

```rlc
import ui.event_handler
```

It also imports [`ui.ui_value`](../ui/ui_value.md), [`ui.selection`](../ui/selection.md).

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/ui/event_handler.rl)

## EventHandler

```rlc
trait<T> EventHandler:
    fun is_event_handler(T handler)
```

What the mouse does, as `OnClick`.

**Satisfied by:** [`Events`](#events), [`FirstLegal`](#firstlegal), [`OnClick`](#onclick), [`OnHover`](#onhover), [`OnRightClick`](#onrightclick).

## OnClick

```rlc
cls<Action, UIValue... Args> OnClick:
    Args args...
```

Makes an action when the widget is clicked. The arguments of the action come
from `Args`.

**Satisfies:** [`EventHandler`](#eventhandler).

## OnRightClick

```rlc
cls<Action, UIValue... Args> OnRightClick:
    Args args...
```

Makes an action when the widget is clicked with the right button.

**Satisfies:** [`EventHandler`](#eventhandler).

## OnHover

```rlc
cls<Selection Action, UIValue... Args> OnHover:
    Args args...
```

A Select that is made as soon as the mouse is over the widget, and stays
until it is over another one, as in OnHover\<Select\<"looked">, I>.

**Satisfies:** [`EventHandler`](#eventhandler).

## Events

```rlc
cls<EventHandler... Handlers> Events:
    Handlers handlers...
```

The events of a widget, as `OnClick` and `OnRightClick`.

**Satisfies:** [`EventHandler`](#eventhandler).

## FirstLegal

```rlc
cls<EventHandler... Handlers> FirstLegal:
    Handlers handlers...
```

Clicks that share a button, of which the first that is legal is made. The
order is that of the list:

```rl
FirstLegal<OnClick<GameMoveTo, X, Y>, OnClick<GameDeployAt, X, Y>>
```

**Satisfies:** [`EventHandler`](#eventhandler).

## ActionFrom

```rlc
cls<Function F> ActionFrom
```

The action that a function returns, for a click that means a different action
from time to time. The function takes the game followed by Int arguments, and
returns an action of the game or an AnyGameAction. It is called to know
whether the click is legal, so it must leave the game as it is: the interface
applies the action.

## events

```rlc
map events -> EventHandler:
    for<T> T -> Events<>
```

The events of each type of the game. A program adds rules to make what it
shows clickable.

## simulation_events

```rlc
map simulation_events -> EventHandler:
    for<T> T -> Events<>
```

Simulation events propagate to the first compatible kind on each branch.
