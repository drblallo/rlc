# The generator of the table of Tabletop Simulator. Like pygame_entry.rl, it is
# added to the command line next to the game, and it writes a program that is
# added in its place to write the table (ui/tts.rl).

import ui.tts_calls

fun emit_ui() -> String:
    let game : Game
    return tabletop_program(game)
