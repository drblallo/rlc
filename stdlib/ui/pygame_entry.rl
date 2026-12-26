# The generator that rlc-pygame runs, which writes the interface of the game
# as Python classes for pygame (ui/interface.rl). Like learn.rl, it is
# added to the command line next to the game, which declares Game.

import ui.interface

# Returns the source of the interface, in Python.
fun emit_ui() -> String:
    let game : Game
    return python_classes(game)
