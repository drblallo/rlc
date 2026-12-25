"""Checks the saved objects that rlc-tts wrote for tts.rl."""
import json
import os
import sys
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

os.environ["SDL_VIDEODRIVER"] = "dummy"
sys.path.insert(0, sys.argv[1])

import pygame
from command_line import load_program_from_args, make_rlc_argparse
from play_ui import build_ui
from rlc.pygame_ui import Context, Theme, dispatch, draw, window_size

source, stdlib, local, web = sys.argv[2:]
text = Path(local, "game.json").read_text(encoding="utf-8")
objects = json.loads(text)["ObjectStates"]
board, first, second, deck, bag, waiting = objects


def close(a, b):
    return abs(a - b) < 1e-6


def load(url):
    path = url2pathname(urlparse(url).path)
    return pygame.image.load(path)


def place(entry):
    return entry["Transform"]["posX"], entry["Transform"]["posZ"]


def color(entry):
    picture = load(entry["CustomImage"]["ImageURL"])
    return picture.get_at(picture.get_rect().center)[:3]


# nothing is scripted
def scripts(entry):
    assert not entry.get("LuaScript") and not entry.get("XmlUI")
    for inner in entry.get("ContainedObjects", entry.get("ObjectStates", ())):
        scripts(inner)


scripts(json.loads(text))

# the board is as wide as asked, stays where it is, and has no pieces on it
assert board["Name"] == "Custom_Tile" and board["Locked"]
assert close(board["Transform"]["scaleX"] * 2, 10)
picture = load(board["CustomImage"]["ImageURL"])
unit = 10 / picture.get_width()
assert picture.get_at((8 + 50, 8 + 100))[:3] == pygame.Color("green")[:3]
assert Path(local, "game.png").exists()

# the units lie on it, the second on the first
for i, piece in enumerate((first, second)):
    assert piece["Name"] == "Custom_Tile" and not piece["Locked"]
    assert piece["CustomImage"]["CustomTile"]["Type"] == 2
    assert close(piece["Transform"]["scaleX"] * 2, 30 * unit)
    x = (8 + 50 + 10 * i - picture.get_width() // 2) * unit
    z = (picture.get_height() // 2 - 8 - 100) * unit
    assert abs(place(piece)[0] - x) <= unit and abs(place(piece)[1] - z) <= unit
    assert color(piece) == pygame.Color("red")[:3]
thickness = board["CustomImage"]["CustomTile"]["Thickness"]
heights = [entry["Transform"]["posY"] for entry in (board, first, second)]
assert heights[0] + thickness < heights[1] and heights[1] + thickness < heights[2]

# that without a place is beside the board
assert waiting["CustomImage"] == first["CustomImage"]
assert place(waiting)[0] - 15 * unit > 5

# the deck lies face down with every card, on two sheets
assert deck["Name"] == "DeckCustom" and deck["Transform"]["rotZ"] == 180
assert len(deck["DeckIDs"]) == 80 and sorted(deck["CustomDeck"]) == ["1", "2"]
assert deck["DeckIDs"][:8] == [100, 100, 101, 101, 102, 102, 103, 104] and deck["DeckIDs"][-1] == 206
assert [card["CardID"] for card in deck["ContainedObjects"]] == deck["DeckIDs"]
for sheet in deck["CustomDeck"].values():
    faces = load(sheet["FaceURL"])
    assert faces.get_size() == (sheet["NumWidth"] * 60, sheet["NumHeight"] * 90)
    assert faces.get_at((55, 85))[:3] == (255, 255, 255)
    assert load(sheet["BackURL"]).get_at((30, 45))[:3] == Theme().cell

# the bag has the coins
assert bag["Name"] == "Bag" and bag["Nickname"] == "coins"
assert [entry["Name"] for entry in bag["ContainedObjects"]] == ["Custom_Tile"] * 2
assert bag["ContainedObjects"][0]["CustomImage"] != bag["ContainedObjects"][1]["CustomImage"]

ids = [entry["GUID"] for entry in objects + deck["ContainedObjects"] + bag["ContainedObjects"]]
assert len(set(ids)) == len(ids)

# the same files at another address
hosted = json.loads(Path(web, "game.json").read_text(encoding="utf-8"))["ObjectStates"]
url = hosted[0]["CustomImage"]["ImageURL"]
assert url.startswith("https://example.com/game/")
assert Path(web, "game_pictures", url.rsplit("/", 1)[1]).exists()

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
