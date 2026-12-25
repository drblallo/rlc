"""Writes the start of a game as a saved object of Tabletop Simulator: a
board and pieces that people move by hand, without any script.

The interface of the game says what there is. What it draws is the picture of
the board, a tile, except for

* the elements of a Placed, a PlacedAt or a Scatter, which are a tile each,
* a DeckOf, which is a deck with the elements as cards,
* a BagOf, which is a bag with the elements as tiles.

A tile that is drawn over another lies on it. Elements that have no place yet
are put beside the board. What only takes clicks is left out.

https://kb.tabletopsimulator.com/custom-content/save-file-format describes the
file.
"""
import hashlib
import json
import math
from pathlib import Path

import pygame

from .base import (
    BagOf, Button, Context, DeckOf, Disc, FaceButton, Layers, LegalRow, Picture, Pictures, Pile, Placed, Ring, Scatter,
    Spots, Tooltip, draw, draw_child, theme_of, window_size,
)

# The sizes in units of Tabletop Simulator, about an inch, of what has scale
# 1. Its documentation does not tell them. A tile that stretches its picture is
# a square, and the height of a card does not depend on its picture.
TILE_SIDE = 2.0
CARD_HEIGHT = 3.0

THICKNESS = 0.1
# where the board lies, over the table
GROUND = 1.0
# the most pixels of a side of a picture, and cards of a side of a sheet
LARGEST = 4096
SHEET = (10, 7)

BOX, CIRCLE = 0, 2


class Piece:
    """What is not part of the picture of the board. value and ctx are those it
    is drawn with, and level is how many tiles are under it."""

    def __init__(self, node, value, ctx):
        self.node, self.value, self.ctx = node, value, ctx
        self.rect = pygame.Rect(node.rect)
        self.level = 1


class Lifter:
    """Takes the pieces out of the picture of the board, as the lifter of a
    Context."""

    def __init__(self):
        self.pieces = []
        self.unplaced = []

    def leaves_out(self, node):
        return isinstance(node, (Button, FaceButton, LegalRow, Spots, Tooltip))

    def takes(self, node, surface, value, ctx):
        if isinstance(node, Pile):
            self.pieces.append(Piece(node, value, ctx))
            return True
        if not isinstance(node, (Placed, Scatter)):
            return False
        for child, part in node.shown:
            if holds_pile(child):
                draw_child(child, surface, part, ctx)
            else:
                self.pieces.append(Piece(child, part, ctx))
        if isinstance(node, Placed):
            self.unplaced += [(child, part, ctx) for child, part in node.unplaced]
        return True


def holds_pile(node):
    return isinstance(node, Pile) or any(holds_pile(child) for child, _ in getattr(node, "shown", ()))


def only(node, value):
    """The widget that is all node shows, with its value."""
    while isinstance(node, Layers) and not isinstance(node, Disc) and len(node.shown) == 1:
        node, value = node.shown[0]
    return node, value


def face(node, value, ctx, size):
    """The picture of node, which is measured, in a tile of size. A picture is
    not scaled down to its size on the screen."""
    single, shown = only(node, value)
    surface = None
    if isinstance(single, Picture):
        surface = ctx.pictures.original(single.file_of(shown))
    if surface is None or surface.get_width() < size[0]:
        surface = pygame.Surface(size, pygame.SRCALPHA, 32)
        node.place(pygame.Rect((0, 0), size))
        lifter, ctx.lifter = ctx.lifter, None
        node.draw(surface, value, ctx)
        ctx.lifter = lifter
    # tiles and cards are not transparent
    opaque = pygame.Surface(surface.get_size(), 0, 24)
    opaque.fill(ctx.theme.background)
    opaque.blit(surface, (0, 0))
    return opaque


def shrunk(surface, most):
    """surface, scaled down when a side is longer than most."""
    longest = max(surface.get_size())
    if longest <= most:
        return surface
    return pygame.transform.smoothscale(surface, [max(1, n * most // longest) for n in surface.get_size()])


class Table:
    """The objects of the file. unit is the length of a pixel, center the
    pixel in the middle of the table, and pictures the directory where they are
    written, which has the address url."""

    def __init__(self, unit, center, pictures, url):
        self.unit, self.center = unit, center
        self.pictures, self.url = Path(pictures), url.rstrip("/")
        self.count = 0

    def picture(self, surface):
        """The address of surface. Tabletop Simulator keeps the pictures it has
        seen by address, so that another picture must have another name."""
        surface = shrunk(surface, LARGEST)
        data = pygame.image.tobytes(surface, "RGB")
        name = hashlib.sha256(repr(surface.get_size()).encode() + data).hexdigest()[:16] + ".png"
        if not (self.pictures / name).exists():
            pygame.image.save(surface, str(self.pictures / name))
        return f"{self.url}/{name}"

    def object(self, name, rect, height, scale, face_down=False, **fields):
        self.count += 1
        return {
            "Name": name,
            "Transform": {
                "posX": (rect.centerx - self.center[0]) * self.unit,
                "posY": height,
                "posZ": (self.center[1] - rect.centery) * self.unit,
                # what looks upright to the player at the bottom of the board
                "rotX": 0.0, "rotY": 180.0, "rotZ": 180.0 if face_down else 0.0,
                "scaleX": scale[0], "scaleY": 1.0, "scaleZ": scale[1],
            },
            "Nickname": "", "Description": "",
            "ColorDiffuse": {"r": 1.0, "g": 1.0, "b": 1.0},
            "Locked": False, "Grid": False, "Snap": True, "Autoraise": True, "Sticky": True, "Tooltip": True,
            "GUID": f"{self.count:06x}",
            **fields,
        }

    def tile(self, surface, rect, level, shape=BOX, **fields):
        address = self.picture(surface)
        # a little space, so that nothing starts inside of what is under it
        height = GROUND + level * THICKNESS * 1.1
        return self.object("Custom_Tile", rect, height, [n * self.unit / TILE_SIDE for n in rect.size], **{
            "CustomImage": {
                "ImageURL": address, "ImageSecondaryURL": address, "WidthScale": 0.0,
                "CustomTile": {"Type": shape, "Thickness": THICKNESS, "Stackable": False, "Stretch": True},
            },
            **fields,
        })

    def piece(self, piece):
        """The object of piece, or None for a pile without elements."""
        if isinstance(piece.node, Pile):
            return self.deck(piece) if isinstance(piece.node, DeckOf) else self.bag(piece)
        shape = CIRCLE if isinstance(only(piece.node, piece.value)[0], (Ring, Disc)) else BOX
        return self.tile(face(piece.node, piece.value, piece.ctx, piece.rect.size), piece.rect, piece.level, shape)

    def elements(self, piece):
        """The elements of a pile with their sizes. Who opens it sees them, also
        when nobody does in the game."""
        ctx = piece.ctx
        viewer, ctx.viewer = ctx.viewer, "all"
        ctx.look(ctx.state)
        for node, value in piece.node.parts(piece.value, ctx):
            size = node.measure(value, ctx)
            if size is not None:
                yield node, value, size
        ctx.viewer = viewer
        ctx.look(ctx.state)

    def bag(self, piece):
        inside = []
        for node, value, size in self.elements(piece):
            node.rect = pygame.Rect(piece.rect.topleft, size)
            inside.append(self.piece(Piece(node, value, piece.ctx)))
        inside = [entry for entry in inside if entry]
        # a bag is about a unit high
        return inside and self.object("Bag", piece.rect, GROUND + 1, (1.0, 1.0), Nickname=piece.node.title,
                                      ColorDiffuse={"r": 0.45, "g": 0.3, "b": 0.2}, ContainedObjects=inside)

    def deck(self, piece):
        elements = [(face(node, value, piece.ctx, size), size) for node, value, size in self.elements(piece)]
        if not elements:
            return None
        # the largest card, on the screen and in its picture
        w, h = (max(size[a] for _, size in elements) for a in (0, 1))
        across = min(max(surface.get_width() for surface, _ in elements), LARGEST // SHEET[0])
        card = (across, max(1, across * h // w))
        # equal cards share a place on the sheets
        slots, order = {}, []
        for surface, _ in elements:
            surface = pygame.transform.smoothscale(surface, card)
            key = pygame.image.tobytes(surface, "RGB")
            slots.setdefault(key, (len(slots), surface))
            order.append(slots[key][0])
        back = piece.node.file and piece.ctx.pictures.original(piece.node.file)
        cover = pygame.Surface(card, 0, 24)
        cover.fill(piece.ctx.theme.cell)
        if back:
            cover.blit(pygame.transform.smoothscale(back, card), (0, 0))
        cover = self.picture(cover)
        per_sheet = SHEET[0] * SHEET[1]
        pictures = [surface for _, surface in slots.values()]
        sheets = {
            str(i + 1): self.sheet(pictures[i * per_sheet:(i + 1) * per_sheet], card, cover)
            for i in range(math.ceil(len(pictures) / per_sheet))
        }
        ids = [(slot // per_sheet + 1) * 100 + slot % per_sheet for slot in order]
        scale = [h * self.unit / CARD_HEIGHT] * 2
        rect = pygame.Rect(0, 0, w, h)
        rect.center = piece.rect.center
        height = GROUND + piece.level * THICKNESS * 1.1
        cards = [
            self.object("CardCustom", rect, height, scale, face_down=True, CardID=number, HideWhenFaceDown=True,
                        Hands=True, CustomDeck={str(number // 100): sheets[str(number // 100)]})
            for number in ids
        ]
        if len(cards) == 1:
            return cards[0]
        # above the board, where it falls from, as a deck is as high as its cards
        return self.object("DeckCustom", rect, height + 1, scale, face_down=True, DeckIDs=ids, HideWhenFaceDown=True,
                           CustomDeck=sheets, ContainedObjects=cards)

    def sheet(self, pictures, card, back):
        columns = max(2, min(SHEET[0], len(pictures)))
        rows = max(2, math.ceil(len(pictures) / columns))
        surface = pygame.Surface((columns * card[0], rows * card[1]), 0, 24)
        for i, picture in enumerate(pictures):
            surface.blit(picture, (i % columns * card[0], i // columns * card[1]))
        return {"FaceURL": self.picture(surface), "BackURL": back, "NumWidth": columns, "NumHeight": rows,
                "BackIsHidden": True, "UniqueBack": False}


def beside(lifter, size, gap):
    """The pieces without a place, in columns at the right of the board."""
    x, y, widest = size[0] + gap, 0, 0
    for node, value, ctx in lifter.unplaced:
        needed = node.measure(value, ctx)
        if needed is None:
            continue
        if y != 0 and y + needed[1] > size[1]:
            x, y, widest = x + widest + gap, 0, 0
        node.place(pygame.Rect((x, y), needed))
        yield Piece(node, value, ctx)
        y += needed[1] + gap
        widest = max(widest, needed[0])


def export(root, state, name, directory, assets=".", width=20.0, url=None):
    """Writes the game of state, as root shows it, in directory: the saved
    object name.json, its preview name.png and the pictures in name_pictures.
    width is the longer side of the board in units of Tabletop Simulator, and
    url the address where the pictures will be, instead of that of the files.
    Returns the path of the object."""
    pygame.font.init()
    directory = Path(directory).resolve()
    pictures = directory / f"{name}_pictures"
    pictures.mkdir(parents=True, exist_ok=True)

    ctx = Context(theme_of(root), state, None, Pictures(assets))
    ctx.marks = False
    preview = pygame.Surface(window_size(root, state.state, ctx, state))
    draw(preview, root, state.state, ctx, state)

    lifter = ctx.lifter = Lifter()
    board = pygame.Surface(window_size(root, state.state, ctx, state))
    draw(board, root, state.state, ctx, state)
    for i, piece in enumerate(lifter.pieces):
        under = [other.level for other in lifter.pieces[:i] if other.rect.colliderect(piece.rect)]
        piece.level = 1 + max(under, default=0)

    rect = board.get_rect()
    table = Table(width / max(rect.size), rect.center, pictures, url or pictures.as_uri())
    objects = [table.tile(board, rect, 0, Locked=True)]
    objects += [table.piece(piece) for piece in lifter.pieces]
    objects += [table.piece(piece) for piece in beside(lifter, rect.size, 2 * ctx.theme.padding)]

    pygame.image.save(preview, str(directory / f"{name}.png"))
    path = directory / f"{name}.json"
    path.write_text(json.dumps({
        "SaveName": "", "GameMode": "", "Date": "", "Table": "", "Sky": "", "Note": "", "Rules": "",
        "LuaScript": "", "LuaScriptState": "", "XmlUI": "", "ObjectStates": [entry for entry in objects if entry],
    }, indent=2), encoding="utf-8")
    return path
