# A game with one value of each kind, for the pictures of the widgets.

import action
import bounded_arg
import collections.vector
import string

enum Color3:
    red
    green
    blue

cls Token:
    BInt<0, 4> x
    BInt<0, 2> y
    BInt<0, 3> owner

cls Player:
    Int score
    Int coins

@classes
act play() -> Game:
    frm number = 7
    frm mark : BInt<0, 3>
    mark = 1
    frm color = Color3::green
    frm story = "The wind is strong today, so the ships stay in the harbor."s
    frm player : Player
    player.score = 12
    player.coins = 3
    frm board : BInt<0, 3>[4][2]
    board[0][1] = 1
    board[1][2] = 2
    frm hand : BInt<0, 3>[6]
    hand[0] = 1
    hand[1] = 2
    hand[3] = 1
    frm tokens : Token[2]
    tokens[0].x = 1
    tokens[1].x = 3
    tokens[1].y = 1
    tokens[1].owner = 1
    frm places = 4
    while true:
        actions:
            act sail(BInt<0, 5> place) {place.value != 2}
            act paint(Color3 color) {color.as_int() != 0}
            act wait()

fun get_current_player(Game game) -> Int:
    return 0

fun get_num_players() -> Int:
    return 1
