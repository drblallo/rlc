# The generator of the canvas interface (ui/interface.rl). Like
# pygame_entry.rl, it is added to the command line next to the game.

import ui.interface

# Returns the source of the interface, in JavaScript.
fun emit_ui() -> String:
    let game : Game
    return javascript_classes(game)
