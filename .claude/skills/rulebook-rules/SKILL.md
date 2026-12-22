---
name: rulebook-rules
description: Write, extend, fix and test the rules of games in Rulebook, the language of the rlc compiler (.rl files). Use this skill whenever someone wants a board game, card game, dice game, wargame or other turn-based simulation implemented in Rulebook or RLC, wants to change or debug the rules in a .rl file, asks for a game to train with rlc-learn or play with rlc-play, or mentions act play(), BInt, frm, subaction or HiddenInformation, even if they only say "implement this game" in a project that has .rl files. Rulebook looks like Python but is not, and guessing its syntax fails. It covers the rules only, not interfaces made with ui.scene.
---

# Game rules in Rulebook

In Rulebook the rules are written as a procedure that stops wherever somebody has
to decide. Those stops are *actions*. The compiler turns the procedure into an
object that can be copied, saved, asked what is legal and moved forward, so the
same file is played by people, tested at random and used for training.

This gives the two principles behind everything below:

- **Every decision and every random event is an action.** Dice and cards are
  actions too, taken by chance. Rules never call a random generator, otherwise a
  game could not be replayed, tested or searched.
- **Whatever makes a move illegal is in its precondition.** Tools ask which moves
  are legal and pick one. A move that is accepted and then ignored, or that breaks
  the state, is a bug in the rules.

## A complete small game

```rlc
import action
import machine_learning

# Pig: roll and add up, or keep what you have. A 1 loses the turn.
const GOAL = 20
using Die = BInt<1, 7>

cls Table:
    BInt<0, 26>[2] points
    BInt<0, 26> turn_points
    BInt<0, 2> current
    Bool rolling

    fun end_turn():
        self.turn_points = 0
        self.current = 1 - self.current.value

    fun has_winner() -> Bool:
        return self.points[0] >= GOAL or self.points[1] >= GOAL

@classes
act play() -> Game:
    frm table : Table
    while !table.has_winner():
        actions:
            act roll()
                table.rolling = true
                act die(Die result)
                table.rolling = false
                if result == 1:
                    table.end_turn()
                else:
                    table.turn_points = table.turn_points + result.value
            act keep() { table.turn_points > 0 }
                ref points = table.points[table.current.value]
                points = points + table.turn_points.value
                if !table.has_winner():
                    table.end_turn()

# -4 when the game is over, -1 when chance decides, else the player from 0
fun get_current_player(Game game) -> Int:
    if game.is_done():
        return -4
    if game.table.rolling:
        return -1
    return game.table.current.value

fun get_num_players() -> Int:
    return 2

fun score(Game game, Int player_id) -> Float:
    if !game.is_done():
        return 0.0
    if game.table.points[player_id] >= GOAL:
        return 1.0
    return -1.0
```

`play`, `Game`, `get_current_player`, `get_num_players` and `score` have these exact
names and types because the tools look for them. `play` takes no arguments.

## How to work

1. **Settle the rules before coding.** Write down the state, who decides what and
   when, what chance does, what each player can see, how the game ends and who
   wins. When the rules you were given leave something open (empty deck, ties, a
   player without moves), choose the usual answer, write it in a comment, and tell
   the user which choices you made.
2. **Read `references/language.md`.** The language is small and has several
   silent traps for people who know Python. Read `references/patterns.md` for the
   mechanisms the game has: dice, decks, secret hands, simultaneous choices, boards,
   moves in several steps, shared phases, reactions, betting, kinds of pieces.
   `assets/over_the_top.rl` is a whole card game with most of them together.
3. **Write the state as classes with methods**, and `play()` as the sequence of the
   game, reading like the rulebook. Name actions after what players say they do.
   Start with the shortest version that can be finished, compile it, then add rules
   one at a time. Errors are much easier to place that way.
4. **Test it** as below, and only then report it done.

## Rules of thumb

These are the ones that produce wrong games without any error message.

- `BInt<0, 5>` holds 0 to 4, and stays at 4 when you add to it. A counter that
  must reach 5 is a `BInt<0, 6>`, or the loop never ends.
- `append` on a full `BoundedVector` drops the element.
- `frm` arguments and variables are visible to every player, unless they are
  `Hidden` (nobody) or `HiddenInformation` (its `owner`, which starts as player 0,
  set it). Anything computed from a secret is as secret: `frm can_win =
  hand_is_good(...)` tells everybody. This is about what learning players see, so
  nothing fails when it is wrong, the player just learns to cheat.
- Inside `actions:` each line at the first level is an `act`. An `if` around an `act`
  compiles, but does not make it optional: it is taken as a consequence of the
  alternative above. Use a precondition.
- A state in which nobody has a legal move, and that is not the end, blocks the
  game. If a player can be without moves, check for it before the action, or offer
  `pass_turn` with a precondition that nothing else is possible. Use the same
  function for the check and for the precondition.
- Store who decides next in the state, and set it before each action. Computing it
  in `get_current_player` with `can game.some_action(default)` works only as long
  as the default argument happens to be legal.
- Functions can change their arguments, numbers included.
- State fields that matter to a player are `BInt`, `Bool` or enums. `Int`, `Float`
  and `Vector` are left out of what learning players see. That is right for
  bookkeeping and wrong for the score of the opponent.
- Fewer than a few thousand candidates for each action, counting every combination
  of its arguments. Split bigger ones in two decisions.

## Test

Find the compiler first: `rlc` on the PATH, from `pip install rl_language`. In a
checkout of the Rulebook repository that is not installed, add `-i <repo>/stdlib`
to the commands. If there is no compiler and you cannot install it, say that the
rules were not compiled.

**Random games.** `assets/check_rules.rl` plays 200 random games, following only
legal moves. It stops when a state has no legal move, when a game does not end, or
when `get_current_player` answers something impossible. It then prints how often
each action was legal, and the average scores. The game must not have a `main`.

```bash
rlc game.rl <skill>/assets/check_rules.rl -o check && ./check
```

Read the numbers, they are the point. An action that is never legal, a score that
is always 0, games of 2 moves or an average move count that does not resemble the
real game each mean a rule is wrong. `WARNING: obj.x is of type Int` lists what
learning players do not see. Two constants at the top set the number of games and
the longest accepted one.

**Known positions.** Random games show that the rules hold together, not that they
are the right ones. Write `game_test.rl` with `import game` and a `main` that plays
short sequences and asserts what the rulebook says: each way to win, each special
rule, and moves that must be refused, with `assert(!can game.put(slot(0)), "...")`.
Tests choose the dice and the cards, since chance is an action.
`assets/over_the_top_test.rl` is an example. In games with secrets, also play
two games that differ only in what a player must not know, and assert that
`to_string(to_observation_tensor(game, player))` is the same in both.

```bash
rlc game_test.rl -o game_test && ./game_test
```

`rlc file.rl --interpret` runs a `main` without producing an executable, which is
quicker to iterate with. It does not notice a missing `frm`, so compile before you
call it done.

When a test fails, print the state: `print(game)` shows all of it.

Other tools of the pip package, when the user wants them: `rlc-random game.rl` plays
one random game and prints the moves, `rlc-learn game.rl -o net` trains a player and
`rlc-play game.rl net` shows it playing. A `fun pretty_print(Game game)` makes their
output readable.

## Report

Tell the user the choices you made where the rules were open, what you left out,
which positions you tested, and the figures of the random games.
