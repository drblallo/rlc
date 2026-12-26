# What the mouse does. `ui.scene` imports this.

import ui.ui_value
import ui.selection

# What the mouse does, as `OnClick`.
trait<T> EventHandler:
    fun is_event_handler(T handler)

# Makes an action when the widget is clicked. The arguments of the action come
# from `Args`.
cls<Action, UIValue... Args> OnClick:
    Args args...

fun<Action, Args...> is_event_handler(OnClick<Action, Args...> handler):
    return

# Makes an action when the widget is clicked with the right button.
cls<Action, UIValue... Args> OnRightClick:
    Args args...

fun<Action, Args...> is_event_handler(OnRightClick<Action, Args...> handler):
    return

# A Select that is made as soon as the mouse is over the widget, and stays
# until it is over another one, as in OnHover<Select<"looked">, I>.
cls<Selection Action, UIValue... Args> OnHover:
    Args args...

fun<Action, Args...> is_event_handler(OnHover<Action, Args...> handler):
    return

# The events of a widget, as `OnClick` and `OnRightClick`.
cls<EventHandler... Handlers> Events:
    Handlers handlers...

fun<Handlers...> is_event_handler(Events<Handlers...> handler):
    return

# Clicks that share a button, of which the first that is legal is made. The
# order is that of the list:
#
#     FirstLegal<OnClick<GameMoveTo, X, Y>, OnClick<GameDeployAt, X, Y>>
cls<EventHandler... Handlers> FirstLegal:
    Handlers handlers...

fun<Handlers...> is_event_handler(FirstLegal<Handlers...> handler):
    return

# The action that a function returns, for a click that means a different action
# from time to time. The function takes the game followed by Int arguments, and
# returns an action of the game or an AnyGameAction. It is called to know
# whether the click is legal, so it must leave the game as it is: the interface
# applies the action.
cls<Function F> ActionFrom:
    Bool unused

# The events of each type of the game. A program adds rules to make what it
# shows clickable.
map events -> EventHandler:
    for<T> T -> Events<>

# Simulation events propagate to the first compatible kind on each branch.
map simulation_events -> EventHandler:
    for<T> T -> Events<>
