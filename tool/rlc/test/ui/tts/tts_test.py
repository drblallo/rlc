"""Checks the saved object that stdlib/ui/tts.rl wrote for tts.rl."""
import json
import os
import sys
from pathlib import Path

os.environ["SDL_VIDEODRIVER"] = "dummy"
sys.path.insert(0, sys.argv[1])

import pygame
from command_line import load_program_from_args, make_rlc_argparse
from play_ui import build_ui
from rlc.pygame_ui import Context, Theme, dispatch, draw, window_size

source, stdlib, written = sys.argv[2:]
file = json.loads(Path(written).read_text(encoding="utf-8"))
objects = file["ObjectStates"]
table, board, first, second, waiting, deck, bag, plain, title, goal = objects


def close(a, b):
    return abs(a - b) < 1e-4


def at(entry, axis):
    return entry["Transform"]["pos" + axis]


def color(entry):
    return tuple(entry["ColorDiffuse"][channel] for channel in "rgb")


# nothing is scripted
def scripts(entry):
    assert not entry.get("LuaScript") and not entry.get("XmlUI")
    for inner in entry.get("ContainedObjects", entry.get("ObjectStates", ())):
        scripts(inner)


scripts(file)

# the table is as wide as asked, and what lies on it stays where it is
assert table["Name"] == board["Name"] == "BlockSquare" and table["Locked"] and board["Locked"]
assert table["Transform"]["scaleX"] == 10 and at(table, "X") == at(table, "Z") == 0
assert color(board) == (0, 1, 0)
unit = board["Transform"]["scaleX"] / 384
assert close(board["Transform"]["scaleZ"], 184 * unit)
left = at(board, "X") - 192 * unit
top = at(board, "Z") + 92 * unit

# the units are at their pixels, the second over the first
for i, piece in enumerate((first, second)):
    assert piece["Name"] == "Checker_white" and not piece["Locked"] and color(piece) == (1, 0, 0)
    assert close(piece["Transform"]["scaleX"], 30 * unit)
    assert close(at(piece, "X"), left + (50 + 10 * i) * unit) and close(at(piece, "Z"), top - 100 * unit)
heights = [at(entry, "Y") for entry in (table, board, first, second)]
assert all(low + 0.1 < high for low, high in zip(heights, heights[1:]))

# that without a place is beside the board
assert color(waiting) == (1, 0, 0) and at(waiting, "X") - 15 * unit > 5

# the deck lies face down with every card, and equal cards share a sheet
assert deck["Name"] == "DeckCustom" and deck["Transform"]["rotZ"] == 180 and color(deck) == (1, 1, 1)
assert deck["DeckIDs"][:8] == [100, 100, 200, 200, 300, 300, 400, 500]
assert len(deck["DeckIDs"]) == 80 and len(deck["CustomDeck"]) == 77
assert [card["CardID"] for card in deck["ContainedObjects"]] == deck["DeckIDs"]
for card in deck["ContainedObjects"]:
    number = str(card["CardID"] // 100)
    assert card["CustomDeck"] == {number: deck["CustomDeck"][number]}
assert deck["CustomDeck"]["77"] == {
    "FaceURL": "https://example.com/game/cards/79.png",
    "BackURL": "https://example.com/game/card%20back.png",
    "NumWidth": 1, "NumHeight": 1, "BackIsHidden": True,
}

# the bag has the coins, named after their texts, and so has the deck without
# pictures
assert bag["Name"] == plain["Name"] == "Bag" and bag["Nickname"] == "coins"
for entry in (bag, plain):
    assert [coin["Name"] for coin in entry["ContainedObjects"]] == ["BlockSquare"] * 2
    assert [coin["Nickname"] for coin in entry["ContainedObjects"]] == ["1", "5"]

assert title["Text"]["Text"] == 'to "win" ' and goal["Text"]["Text"] == "stop!"
line, = file["VectorLines"]
assert line["loop"] and line["color"] == {"r": 0, "g": 0, "b": 1} and close(line["thickness"], 2 * unit)
corners = [(corner["x"], corner["z"]) for corner in line["points3"]]
assert close(corners[1][0] - corners[0][0], 10 * unit) and close(corners[1][1] - corners[2][1], 10 * unit)

ids = [entry["GUID"] for outer in objects for entry in [outer] + outer.get("ContainedObjects", [])]
assert len(set(ids)) == len(ids)

# in a window the deck is a pile with a number, which a click draws from
args = make_rlc_argparse("test", description="tts test").parse_args([source, "--stdlib", stdlib, "--rlc", "rlc"])
root = build_ui(args)
with load_program_from_args(args, optimize=False) as program:
    state = program.start()
    pygame.font.init()
    ctx = Context(Theme(), state)

    def frame():
        surface = pygame.Surface(window_size(root, state.state, ctx, state))
        draw(surface, root, state.state, ctx, state)
        return surface

    def pile():
        found = [node for node in ctx.targets if type(node).__name__ == "DeckValueDeckOf"]
        return found[0] if found else None

    frame()
    assert pile().rect.size == (60, 90) and len(pile().shown) == 80
    click = pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=pile().rect.center, button=1)
    assert dispatch(ctx, state, click)
    frame()
    assert len(pile().shown) == 79
    while pile():
        assert dispatch(ctx, state, click)
        frame()
print("tts test passed")
