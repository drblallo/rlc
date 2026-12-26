# A small battle for the examples of the guide on interfaces: two players,
# each with two soldiers and a secret number.

import action
import bounded_arg
import hidden
import math.numeric

enum Ground:
    grass
    water

enum Direction:
    left
    right
    up
    down

cls Soldier:
    BInt<0, 6> x
    BInt<0, 4> y
    BInt<0, 2> player
    Int health

@classes
act play() -> Game:
    frm map : Ground[6][4]
    frm soldiers : Soldier[4]
    frm secrets : HiddenInformation<BInt<1, 7>>[2]
    frm player : BInt<0, 2>
    frm round = 1
    map[1][2] = Ground::water
    map[1][3] = Ground::water
    map[2][3] = Ground::water
    let i = 0
    while i < 4:
        soldiers[i].x = (i / 2) * 4 + i % 2
        soldiers[i].y = (i % 2) * 2 + i / 2
        soldiers[i].player = i / 2
        soldiers[i].health = 3
        i = i + 1
    secrets[0].value = 2
    secrets[1].value = 5
    secrets[1].owner = 1
    while round < 100:
        actions:
            act move(BInt<0, 4> soldier, Direction direction) {
                soldiers[soldier.value].player == player.value,
                can_enter(map, soldiers, soldier.value, direction)
            }
            soldiers[soldier.value].x = next_x(soldiers[soldier.value], direction)
            soldiers[soldier.value].y = next_y(soldiers[soldier.value], direction)

            act shoot(BInt<0, 4> soldier, BInt<0, 4> target) {
                soldiers[soldier.value].player == player.value,
                soldiers[target.value].player != player.value,
                soldiers[target.value].health > 0
            }
            soldiers[target.value].health = soldiers[target.value].health - 1

            act end_turn()
            player = 1 - player.value
            round = round + 1

fun next_x(Soldier soldier, Direction direction) -> Int:
    return soldier.x.value + int(direction.as_int() == 1) - int(direction.as_int() == 0)

fun next_y(Soldier soldier, Direction direction) -> Int:
    return soldier.y.value + int(direction.as_int() == 3) - int(direction.as_int() == 2)

fun can_enter(Ground[6][4] map, Soldier[4] soldiers, Int soldier, Direction direction) -> Bool:
    let x = next_x(soldiers[soldier], direction)
    let y = next_y(soldiers[soldier], direction)
    if x < 0 or x >= 6 or y < 0 or y >= 4:
        return false
    if map[y][x].as_int() == 1:
        return false
    let i = 0
    while i < 4:
        if soldiers[i].x.value == x and soldiers[i].y.value == y:
            return false
        i = i + 1
    return true

fun get_current_player(Game game) -> Int:
    return game.player.value

fun get_num_players() -> Int:
    return 2
