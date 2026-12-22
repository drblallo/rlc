# Over the Top, a card game for two players.
#
# The deck holds the cards 1 to 5, three of each. Both players hold three
# secret cards. On their turn, players put a card on the common pile and
# draw a replacement. Who brings the pile over 10 loses a life, and the pile
# is discarded. Once per game, before playing, a player can swap a card of
# their hand for the next of the deck. Who loses two lives loses the game.
# When the deck is empty, the discarded cards become the deck.
import action
import bounded_arg
import collections.vector
import machine_learning

const NUM_PLAYERS = 2
const HAND_SIZE = 3
const DECK_SIZE = 15
const LIMIT = 10

using PlayerId = BInt<0, 2>
using Card = BInt<1, 6>
using Slot = BInt<0, 3>
using DeckIndex = BInt<0, 15>
using Cards = BoundedVector<Card, 15>

# Who takes the next decision. -1 is chance.
using Decider = BInt<-1, 2>

cls Player:
    # filled in play, one owner for each player
    HiddenInformation<BoundedVector<Card, 3>> hand
    BInt<0, 3> lives
    Bool swapped

cls Table:
    Player[2] players
    # nobody can see what is left in the deck
    Hidden<Cards> deck
    Cards discarded
    BInt<0, 16> pile
    # the cards that are on the pile
    Cards on_pile
    PlayerId current
    Decider decider

    fun hand_size() -> Int:
        return self.players[self.current.value].hand.value.size()

    # Removes a card from the hand of the current player.
    fun take(Int slot) -> Card:
        ref hand = self.players[self.current.value].hand.value
        let card = hand.get(slot)
        hand.erase(slot)
        return card

    fun discard_pile():
        let i = 0
        while i < self.on_pile.size():
            self.discarded.append(self.on_pile.get(i))
            i = i + 1
        self.on_pile.clear()
        self.pile = 0

    # Puts a card on the pile, and makes the current player pay for it.
    fun put(Card card):
        self.on_pile.append(card)
        self.pile = self.pile.value + card.value
        if self.pile > LIMIT:
            ref player = self.players[self.current.value]
            player.lives = player.lives - 1
            self.discard_pile()

    fun refill_deck():
        if self.deck.value.empty():
            self.deck.value = self.discarded
            self.discarded.clear()

    fun next_player():
        self.current = (self.current.value + 1) % NUM_PLAYERS

    fun someone_lost() -> Bool:
        return self.players[0].lives == 0 or self.players[1].lives == 0

fun make_table() -> Table:
    let table : Table
    let value = 1
    while value < 6:
        let card : Card
        card = value
        table.deck.value.append(card)
        table.deck.value.append(card)
        table.deck.value.append(card)
        value = value + 1
    let i = 0
    while i < NUM_PLAYERS:
        table.players[i].hand.owner = i
        table.players[i].lives = 2
        i = i + 1
    return table

# Chance gives a card of the deck to the current player.
act draw_card(ctx Table table) -> DrawCard:
    table.refill_deck()
    table.decider = -1
    act draw(DeckIndex index) { index.value < table.deck.value.size() }
    table.players[table.current.value].hand.value.append(table.deck.value.get(index.value))
    table.deck.value.erase(index.value)
    table.decider = table.current.value

@classes
act play() -> Game:
    frm table = make_table()

    frm dealt : BInt<0, 7>
    while dealt < NUM_PLAYERS * HAND_SIZE:
        table.current = dealt.value % NUM_PLAYERS
        subaction*(table) dealing = draw_card(table)
        dealt = dealt + 1
    table.current = 0
    table.decider = 0

    while !table.someone_lost():
        actions:
            act swap(Slot slot) {
                !table.players[table.current.value].swapped,
                slot.value < table.hand_size()
            }
                table.discarded.append(table.take(slot.value))
                table.players[table.current.value].swapped = true
                subaction*(table) swapping = draw_card(table)
                # the turn is not over, a card must still be played
                continue
            act put(Slot slot) { slot.value < table.hand_size() }
                table.put(table.take(slot.value))
        if table.someone_lost():
            return
        subaction*(table) drawing = draw_card(table)
        table.next_player()
        table.decider = table.current.value

fun get_num_players() -> Int:
    return NUM_PLAYERS

fun get_current_player(Game game) -> Int:
    if game.is_done():
        return -4
    return game.table.decider.value

fun score(Game game, Int player_id) -> Float:
    if !game.is_done():
        return 0.0
    if game.table.players[player_id].lives == 0:
        return -1.0
    return 1.0

fun pretty_print(Game game):
    print("pile: "s + to_string(game.table.pile))
    let i = 0
    while i < NUM_PLAYERS:
        ref player = game.table.players[i]
        print("player "s + to_string(i) + ", lives "s + to_string(player.lives) + ", hand "s + to_string(player.hand.value))
        i = i + 1
