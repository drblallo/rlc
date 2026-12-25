# RUN: rlc %s %stdlib/ui/tts_entry.rl -i %stdlib --interpret=emit_ui -o %t.table.rl
# RUN: rlc %s %t.table.rl -i %stdlib --interpret=emit_table -o %t.json
# RUN: FileCheck %s --input-file %t.json
# RUN: cd %S && not rlc tts_address.rl %t.table.rl -i %stdlib --interpret=emit_table -o %t.none 2>&1 | FileCheck %s --check-prefix=ERROR
# UNSUPPORTED: interpret

# Without a to_tabletop the pictures are next to this file, whose directory is
# known when rlc is given its whole path.

# CHECK: "ImageURL":"file:///{{.*}}/ui/tts/board.png"
# ERROR: tts_address.rl:{{.*}}error: Tabletop Simulator needs the address of the pictures.

import action
import ui.scene

@classes
act play() -> Game:
    act stop()

map to_scene:
    Game -> Picture<"board.png", 200, 100>
