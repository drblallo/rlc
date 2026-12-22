# Patterns for game rules

Each example is a complete program, apart from the functions `get_current_player`,
`get_num_players` and `score`, which are shown only where they are the point.

- [Dice](#dice)
- [Decks and drawing](#decks-and-drawing)
- [Secret hands](#secret-hands)
- [Simultaneous secret choices](#simultaneous-secret-choices)
- [Boards](#boards)
- [Moves made of several decisions](#moves-made-of-several-decisions)
- [Phases shared by several places](#phases-shared-by-several-places)
- [Decisions out of turn](#decisions-out-of-turn)
- [Betting rounds and elimination](#betting-rounds-and-elimination)
- [Different kinds of pieces](#different-kinds-of-pieces)
- [Games that could last forever](#games-that-could-last-forever)

## Dice

A roll is an action taken by chance, with the result as argument. The caller
can then replay it, test it and enumerate it.

```rlc
import action
import machine_learning

using Die = BInt<1, 7>

@classes
act play() -> Game:
    frm current : BInt<0, 2>
    frm rolling : Bool
    frm totals : BInt<0, 41>[2]
    while totals[0] < 40 and totals[1] < 40:
        rolling = true
        act roll(frm Die first, frm Die second)
        rolling = false
        actions:
            act keep()
                totals[current.value] = totals[current.value] + first.value + second.value
            act decline()
        current = 1 - current.value

fun get_current_player(Game game) -> Int:
    if game.is_done():
        return -4
    if game.rolling:
        return -1
    return game.current.value
```

The dice are `frm` because they are used after the next action, `keep`.
Leaving it out is the most common mistake, and the compiler names the variable.

Chance picks uniformly among the legal moves. For other odds, let it pick a
number and derive the outcome, as in a `BInt<0, 100>` compared with a
percentage.

## Decks and drawing

Keep the deck sorted and let chance pick which card leaves it. That is the
same as shuffling, with one decision for each card drawn instead of one for
each card of the deck. The deck is `Hidden`, since its content tells what
other players do not have.

```rlc
import action
import collections.vector
import machine_learning

using Card = BInt<1, 11>
using DeckIndex = BInt<0, 40>

fun make_deck() -> BoundedVector<Card, 40>:
    let deck : BoundedVector<Card, 40>
    let value = 1
    while value <= 10:
        let card : Card
        card = value
        let copies = 0
        while copies < 4:
            deck.append(card)
            copies = copies + 1
        value = value + 1
    return deck

@classes
act play() -> Game:
    frm deck : Hidden<BoundedVector<Card, 40>>
    deck.value = make_deck()
    frm last : Card
    while !deck.value.empty():
        act draw(DeckIndex index) { index.value < deck.value.size() }
        last = deck.value.get(index.value)
        deck.value.erase(index.value)
```

When the order of the deck matters after the draw (cards put back on top,
looking at the next three), shuffle for real: draw every card at the start
into a second `Hidden` vector, and use that one as the deck.

## Secret hands

`HiddenInformation` is seen by its `owner`. The owner starts as 0, so a
forgotten assignment shows the value to player 0. `-1` makes it public. Use
`Hidden` for what nobody sees.

```rlc
import action
import collections.vector
import machine_learning

using Card = BInt<1, 11>

cls Seat:
    HiddenInformation<BoundedVector<Card, 5>> hand
    # how many cards others hold is public in most games
    BInt<0, 6> hand_size

@classes
act play() -> Game:
    frm seats : Seat[3]
    let i = 0
    while i < 3:
        seats[i].hand.owner = i
        i = i + 1
    frm dealt : BInt<0, 16>
    while dealt < 15:
        act deal(Card card)
        ref seat = seats[dealt.value % 3]
        seat.hand.value.append(card)
        seat.hand_size = seat.hand.value.size()
        dealt = dealt + 1
    act show(BInt<0, 3> player)
    seats[player.value].hand.owner = -1
    act finish()
```

## Simultaneous secret choices

Players choose one after the other, and the first choice stays secret until
the second is made. An argument marked `frm` would be visible to the second
player, so copy it in a `HiddenInformation` instead.

```rlc
import action
import enum_utils
import machine_learning

enum Gesture:
    rock
    paper
    scissors

@classes
act play() -> Game:
    frm choices : HiddenInformation<Gesture>[2]
    choices[0].owner = 0
    choices[1].owner = 1
    frm current : BInt<0, 2>
    act choose(Gesture gesture)
    choices[0].value = gesture
    current = 1
    act choose(Gesture gesture)
    choices[1].value = gesture
    choices[0].owner = -1
    choices[1].owner = -1
```

## Boards

Arrays of arrays, with a `BInt` for each coordinate in the action. Bounds are
then checked by the type, and the preconditions only express the rule.

```rlc
import action
import machine_learning
import range

const SIZE = 5
using Coord = BInt<0, 5>
# 0 is empty, 1 and 2 are the players
using Cell = BInt<0, 3>

cls Board:
    Cell[5][5] cells
    BInt<0, 2> current

    fun is_inside(Int x, Int y) -> Bool:
        return x >= 0 and x < SIZE and y >= 0 and y < SIZE

    fun neighbours(Int x, Int y, Int content) -> Int:
        let count = 0
        for dx in range(3):
            for dy in range(3):
                let nx = x + dx - 1
                let ny = y + dy - 1
                if (dx != 1 or dy != 1) and self.is_inside(nx, ny):
                    if self.cells[ny][nx] == content:
                        count = count + 1
        return count

    fun can_place(Int x, Int y) -> Bool:
        return self.cells[y][x] == 0 and self.neighbours(x, y, 2 - self.current.value) == 0

    fun has_move() -> Bool:
        for x in range(SIZE):
            for y in range(SIZE):
                if self.can_place(x, y):
                    return true
        return false

@classes
act play() -> Game:
    frm board : Board
    while board.has_move():
        act place(Coord x, Coord y) { board.can_place(x.value, y.value) }
        board.cells[y.value][x.value] = board.current.value + 1
        board.current = 1 - board.current.value
```

`has_move` and the precondition of `place` call the same function. Two copies
of a rule drift apart, and then the game waits for a move that does not exist.

## Moves made of several decisions

The number of candidates of an action is the product of the sizes of its
arguments, and every tool enumerates them all. `move(Coord x, Coord y, Coord
to_x, Coord to_y)` on an 8x8 board is 4096 candidates, while a `select` and a
`move_to` are 64 each. Split when the product passes a few thousands, and
only let players select what has a legal continuation.

```rlc
import action
import machine_learning
import range

using Place = BInt<0, 9>

cls Track:
    # 0 is empty, 1 and 2 are the players
    BInt<0, 3>[9] cells
    BInt<0, 2> current

    fun can_go(Int from, Int to) -> Bool:
        return self.cells[to] == 0 and to > from and to <= from + 2

    fun has_target(Int from) -> Bool:
        for to in range(9):
            if self.can_go(from, to):
                return true
        return false

    fun can_select(Int place) -> Bool:
        return self.cells[place] == self.current.value + 1 and self.has_target(place)

    fun has_move() -> Bool:
        for place in range(9):
            if self.can_select(place):
                return true
        return false

@classes
act play() -> Game:
    frm track : Track
    track.cells[0] = 1
    track.cells[1] = 2
    while track.has_move():
        act select(frm Place from) { track.can_select(from.value) }
        act move_to(Place to) { track.can_go(from.value, to.value) }
        track.cells[to.value] = track.cells[from.value]
        track.cells[from.value] = 0
        track.current = 1 - track.current.value
```

For a selection of several things, such as discarding any number of cards,
loop over an `actions:` block with `discard(Slot slot)` and `end_discard()`.

## Phases shared by several places

An action function can be used by another one. State shared with the caller is
a `ctx` argument, listed again in the parentheses after `subaction*`. The
actions of the inner function become actions of `Game`.

```rlc
import action
import machine_learning

using Die = BInt<1, 7>

cls Fight:
    BInt<0, 11>[2] health
    BInt<0, 2> attacker
    Bool rolling

act attack(ctx Fight fight, frm BInt<0, 7> threshold) -> Attack:
    fight.rolling = true
    act roll(Die die)
    fight.rolling = false
    if die.value < threshold.value:
        return
    ref health = fight.health[1 - fight.attacker.value]
    health = health - die.value

@classes
act play() -> Game:
    frm fight : Fight
    fight.health[0] = 10
    fight.health[1] = 10
    frm threshold : BInt<0, 7>
    while fight.health[0] > 0 and fight.health[1] > 0:
        actions:
            act careful()
                threshold = 2
                subaction*(fight) strike = attack(fight, threshold)
            act reckless()
                threshold = 4
                subaction*(fight) first_strike = attack(fight, threshold)
                subaction*(fight) second_strike = attack(fight, threshold)
        fight.attacker = 1 - fight.attacker.value
```

`return` in the inner function ends only the inner function. A result is read
from its frame, as in `if strike.hit:` with a `frm hit : Bool` in `attack`.

## Decisions out of turn

Whoever must decide next is part of the state, not something computed from
whose turn it is. Set it before each action.

```rlc
import action
import machine_learning

using PlayerId = BInt<0, 3>

@classes
act play() -> Game:
    frm turn : PlayerId
    # who takes the next decision, and can differ from turn
    frm decider : PlayerId
    frm claims : BInt<0, 6>
    while claims < 5:
        decider = turn
        act claim()
        claims = claims + 1
        # each opponent in order can object
        frm asked : BInt<0, 4>
        asked = 1
        frm objected = false
        while asked.value < 3 and !objected:
            decider = (turn.value + asked.value) % 3
            actions:
                act object()
                    objected = true
                act accept()
            asked = asked + 1
        turn = (turn.value + 1) % 3

fun get_current_player(Game game) -> Int:
    if game.is_done():
        return -4
    return game.decider.value
```

`asked` is a `BInt<0, 4>` because the loop ends when it is 3. In a `BInt<0, 3>`
the addition would stay at 2, and the loop would never end.

## Betting rounds and elimination

Skip who is out when looking for the next player, and end the game before
looking when at most one is left, or the search never ends.

```rlc
import action
import machine_learning
import range

const PLAYERS = 4

cls Seats:
    Bool[4] folded
    BInt<0, 4> current
    BInt<0, 101> pot

    fun active() -> Int:
        let count = 0
        for i in range(PLAYERS):
            if !self.folded[i]:
                count = count + 1
        return count

    fun next() { self.active() > 0 }:
        self.current = (self.current.value + 1) % PLAYERS
        while self.folded[self.current.value]:
            self.current = (self.current.value + 1) % PLAYERS

@classes
act play() -> Game:
    frm seats : Seats
    # how many players in a row did not raise
    frm quiet : BInt<0, 5>
    frm raises : BInt<0, 7>
    while seats.active() > 1 and quiet.value < seats.active():
        actions:
            act raise_by(BInt<1, 6> amount) { raises < 6 }
                seats.pot = seats.pot + amount.value
                raises = raises + 1
                quiet = 1
            act call()
                quiet = quiet + 1
            act fold()
                seats.folded[seats.current.value] = true
        if seats.active() > 1:
            seats.next()
```

## Different kinds of pieces

An alternative holds one of several classes, for pieces with different state.
Pieces that differ only in numbers are better as an enum with a table.

```rlc
import action
import machine_learning

cls Wall:
    BInt<0, 6> strength

cls Tower:
    BInt<0, 6> strength
    BInt<0, 4> arrows

using Building = Wall | Tower

fun make_tower() -> Tower:
    let tower : Tower
    tower.strength = 5
    tower.arrows = 3
    return tower

fun can_shoot(Building building) -> Bool:
    if building is Tower:
        return building.arrows > 0
    return false

@classes
act play() -> Game:
    frm buildings : Building[2]
    buildings[1] = make_tower()
    while can_shoot(buildings[0]) or can_shoot(buildings[1]):
        act shoot(BInt<0, 2> index) { can_shoot(buildings[index.value]) }
        ref building = buildings[index.value]
        if building is Tower:
            building.arrows = building.arrows - 1
```

The first class of the list is the default. Ranges and costs of an enum:

```rlc
import enum_utils

enum Unit:
    scout:
        Int cost = 1
        Int reach = 4
    knight:
        Int cost = 3
        Int reach = 2

    fun equal(Unit other) -> Bool:
        return self.value == other.value

fun main() -> Int:
    let unit = Unit::knight
    if unit == Unit::scout:
        return 1
    return unit.cost() - 3
```

## Games that could last forever

Players that move at random, and learning ones, will repeat positions. When
the rules have a draw by repetition or by number of moves, write it. When
they do not, and pieces can move back, add a limit on the number of turns,
tell the user about it, and make it a constant.

```rlc
import action
import machine_learning

const MAX_TURNS = 100

@classes
act play() -> Game:
    frm position : BInt<0, 9>
    position = 4
    frm turns : BInt<0, 101>
    while position != 0 and position != 8 and turns < MAX_TURNS:
        actions:
            act left()
                position = position - 1
            act right()
                position = position + 1
        turns = turns + 1
```
