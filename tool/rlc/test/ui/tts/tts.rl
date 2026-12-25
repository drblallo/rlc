# RUN: rlc %s %stdlib/ui/pygame_entry.rl -i %stdlib --interpret=emit_ui -o %t.py
# RUN: FileCheck %s --check-prefix=CODE --input-file %t.py
# RUN: rlc %s %stdlib/ui/canvas_entry.rl -i %stdlib --interpret=emit_ui -o %t.mjs
# RUN: FileCheck %s --check-prefix=CANVAS --input-file %t.mjs
# RUN: rlc %s %stdlib/ui/tts_entry.rl -i %stdlib --interpret=emit_ui -o %t.table.rl
# RUN: FileCheck %s --check-prefix=TABLE --input-file %t.table.rl
# RUN: rlc %s %t.table.rl -i %stdlib --interpret=emit_table -o %t.json
# RUN: python %S/tts_test.py %pyscript %s %stdlib %t.json
# REQUIRES: has_pygame
# UNSUPPORTED: interpret

# The start of a game as a saved object of Tabletop Simulator: a board with
# pieces over each other, one that has no place yet, a deck that nobody can
# look at in the game, one without pictures, a bag, a text and a line.

# CODE: class DeckValueDeckOf(DeckOf):
# CODE-NEXT: file = "card back.png"
# CODE-NEXT: item = (DeckValueNumberPictureOf, "number")
# CODE: buttons = (1,)
# CODE: class VectorBagOf(BagOf):
# CODE-NEXT: title = "coins"

# TABLE: return can unit_at(about, numbers.get(0))
# TABLE: result = unit_at(about, numbers.get(0))
# TABLE: fun tabletop_answer(TabletopFunction<coin_value> function, Money about, Vector<Int> numbers, Int result):
# TABLE-NEXT: result = coin_value(about)
# TABLE: fun emit_table() -> String:

# CANVAS: class DeckValueDeckOf extends DeckOf {
# CANVAS-NEXT: static file = "card back.png";
# CANVAS: class VectorBagOf extends BagOf {
# CANVAS-NEXT: static title = "coins";

import action
import collections.vector
import machine_learning
import ui.scene

cls Card:
    Int number

fun make_deck() -> Vector<Card>:
    let deck : Vector<Card>
    let i = 0
    while i != 80:
        let card : Card
        # two of each of the first ones
        card.number = i / 2
        if i >= 6:
            card.number = i
        deck.append(card)
        i = i + 1
    return deck

@classes
act play() -> Game:
    frm deck : Hidden<Vector<Card>>
    deck.value = make_deck()
    frm units : Int[3]
    frm over = false
    while !over:
        actions:
            act draw_card() { deck.value.size() != 0 }
                deck.value.pop()
            act stop()
                over = true

cls Pixel:
    Int x
    Int y

# the third unit enters the board later
fun unit_at(Game game, Int unit) -> Pixel { unit != 2 }:
    let pixel : Pixel
    pixel.x = 50 + 10 * unit
    pixel.y = 100
    return pixel

cls Money:
    Int worth

fun coins(Game game) -> Vector<Money>:
    let values : Vector<Money>
    let coin : Money
    coin.worth = 1
    values.append(coin)
    coin.worth = 5
    values.append(coin)
    return values

fun goal(Game game) -> String:
    return "stop"s

fun border(Game game, Int viewer) -> Vector<Pixel>:
    let corners : Vector<Pixel>
    let corner : Pixel
    corners.append(corner)
    corner.x = 10
    corners.append(corner)
    corner.y = 10
    corners.append(corner)
    return corners

# only used by what is in a bag
fun coin_value(Money coin) -> Int:
    return coin.worth

using Coin = Layers<Filled<Rectangle{width: 20, height: 20, color: yellow}>, Computed<coin_value, Label<Text{}>>>

map to_scene:
    Game -> Row<
        Layers<
            Filled<Rectangle{width: 384, height: 184, color: green}>,
            Field<"units", PlacedAt<unit_at, StackAtPoint, Ring<Circle{radius: 15, color: red}>>>
        >,
        Field<"deck", Field<"value", DeckOf<"card back.png">>>,
        Computed<coins, BagOf<"coins", Coin>>,
        Computed<coins, DeckOf<"", Coin>>,
        Titled<"to \"win\" ", Computed<goal, Label<Text{suffix: "!"}>>>,
        Polygon<border, Stroke{width: 2, color: blue}>,
        ActionButtons<GameStop>
    >
    Card -> Field<"number", PictureOf<"cards/{}.png", 60, 90>>

map to_tabletop:
    Game -> Tabletop<"https://example.com/game/", 10>

map simulation_events:
    Game.deck.value -> OnClick<GameDrawCard>
