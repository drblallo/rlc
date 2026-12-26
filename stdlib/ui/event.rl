# What the mouse does. `ui.scene` imports this.

import ui.ui_value
import ui.clicks

# What the mouse does on a widget, as `OnClick`. `add_clicks` appends the clicks
# that it makes.
trait<T> Event:
    fun<G, Language L> add_clicks(Emitter<G, L> out, T event, Vector<ResolvedClick> clicks)

# Makes an action when the widget is clicked. The arguments of the action come
# from `Args`.
cls<Action, UIValue... Args> OnClick:
    Args args...

fun<G, Language L, Action, Args...> add_clicks(Emitter<G, L> out, OnClick<Action, Args...> event, Vector<ResolvedClick> clicks):
    let action : Action
    clicks.append(click_of(out, action, event, 1))

# Makes an action when the widget is clicked with the right button.
cls<Action, UIValue... Args> OnRightClick:
    Args args...

fun<G, Language L, Action, Args...> add_clicks(Emitter<G, L> out, OnRightClick<Action, Args...> event, Vector<ResolvedClick> clicks):
    let action : Action
    clicks.append(click_of(out, action, event, 3))

# A click that selects instead of acting on the game: OnClick<Select<Name>,
# I> stores the value of I under Name in the state of the interface, and
# the widget is drawn as selected while it holds that value. Clicking it
# again clears the selection. Selected<Name> passes the value to an action,
# as in OnRightClick<GameShoot, Selected<"unit">, I>, which is not legal
# while nothing is selected.
cls<StringLiteral Name> Select:
    Bool unused

fun<StringLiteral Name> selection_name(Select<Name> select) -> StringLiteral:
    return Name

# A Select that is made as soon as the mouse is over the widget, and stays
# until it is over another one, as in OnHover<Select<"looked">, I>.
cls<Exactly<Select> S, UIValue... Args> OnHover:
    Args args...

fun<G, Language L, S, Args...> add_clicks(Emitter<G, L> out, OnHover<S, Args...> event, Vector<ResolvedClick> clicks):
    let selection : S
    clicks.append(click_of(out, selection, event, 0))

# The action that a function returns, for a click that means a different action
# from time to time. The function takes the game followed by Int arguments, and
# returns an action of the game or an AnyGameAction. It is called to know
# whether the click is legal, so it must leave the game as it is: the interface
# applies the action.
cls<Function F> ActionFrom:
    Bool unused

fun<Function F> action_function(ActionFrom<F> action) -> StringLiteral:
    return function_name(F)

fun<G, Language L, Function F> check_action_function(Emitter<G, L> out, ActionFrom<F> action, Int count):
    if !returns_action(F, G) or arity_after_game(F, G) != count:
        signature_error(out, out.event_location, function_name(F), type_name(G), "an action", count)

# The events of a widget, as `OnClick` and `OnRightClick`.
cls<Event... Handlers> Events:
    Handlers handlers...

fun<G, Language L, Handlers...> add_clicks(Emitter<G, L> out, Events<Handlers...> event, Vector<ResolvedClick> clicks):
    for name, handler of event:
        if handler is Event:
            add_clicks(out, handler, clicks)

# Clicks that share a button, of which the first that is legal is made. The
# order is that of the list:
#
#     FirstLegal<OnClick<GameMoveTo, X, Y>, OnClick<GameDeployAt, X, Y>>
cls<Event... Handlers> FirstLegal:
    Handlers handlers...

fun<G, Language L, Handlers...> add_clicks(Emitter<G, L> out, FirstLegal<Handlers...> event, Vector<ResolvedClick> clicks):
    let start = clicks.size()
    for name, handler of event:
        if handler is Event:
            let i = clicks.size()
            add_clicks(out, handler, clicks)
            while i < clicks.size():
                let j = start
                while j < i:
                    if clicks.get(j).button == clicks.get(i).button:
                        clicks.get(i).alternative = true
                    j = j + 1
                i = i + 1

# The events of each widget. A program adds rules to make what it shows
# clickable.
map events -> Event:
    for<T> T -> Events<>

# The events of each type or place of the game, which the first widget that
# takes clicks receives.
map simulation_events -> Event:
    for<T> T -> Events<>
