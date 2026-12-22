# Plays known positions of Over the Top. Chance is a move like the others,
# so a test decides every card.
import over_the_top

fun at(Int index) -> DeckIndex:
    let to_return : DeckIndex
    to_return = index
    return to_return

fun slot(Int index) -> Slot:
    let to_return : Slot
    to_return = index
    return to_return

# Deals always the last card of the deck: 5 5 4 to the first player and
# 5 4 4 to the second.
fun deal_highest(Game game):
    while can game.draw(at(0)):
        game.draw(at(game.table.deck.value.size() - 1))

fun test_deal():
    let game = play()
    assert(get_current_player(game) == -1, "chance deals")
    assert(!can game.put(slot(0)), "nobody plays before the deal")
    deal_highest(game)
    assert(get_current_player(game) == 0, "the first player starts")
    assert(game.table.players[0].hand.value.get(2) == 4, "third card of the first player")
    assert(game.table.deck.value.size() == 9, "nine cards are left")

fun test_swap_once():
    let game = play()
    deal_highest(game)
    game.swap(slot(0))
    game.draw(at(0))
    assert(get_current_player(game) == 0, "a swap does not end the turn")
    assert(!can game.swap(slot(0)), "only one swap for each player")

fun test_over_the_limit():
    let game = play()
    deal_highest(game)
    game.put(slot(0))
    game.draw(at(0))
    assert(get_current_player(game) == 1, "the turn passes")
    game.put(slot(0))
    assert(game.table.players[1].lives == 2, "exactly the limit is allowed")
    game.draw(at(0))
    game.put(slot(0))
    assert(game.table.players[0].lives == 1, "over the limit costs a life")
    assert(game.table.pile == 0, "the pile is discarded")
    assert(!game.is_done(), "the first player has another life")

fun main() -> Int:
    test_deal()
    test_swap_once()
    test_over_the_limit()
    print("all passed"s)
    return 0
