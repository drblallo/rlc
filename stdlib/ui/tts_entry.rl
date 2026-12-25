# Writes the game as a saved object of Tabletop Simulator (ui/tts.rl). Like
# pygame_entry.rl, it is added to the command line next to the game, whose
# action play starts it.

import ui.tts

fun emit_ui() -> String:
    let game = play()
    return tabletop(game)
