# Rulebook for game rules, in short

Only what rules need. For anything else read `docs/sphinx_doc/language-reference.md`
of the Rulebook repository, or the modules of the standard library, which are
short and in the `stdlib` directory next to the compiler (`rlc` prints the path of
the module in its errors).

- [Syntax](#syntax)
- [Numbers and BInt](#numbers-and-bint)
- [Enums](#enums)
- [Classes](#classes)
- [References and copies](#references-and-copies)
- [Collections](#collections)
- [Text](#text)
- [Action functions](#action-functions)
- [What the standard library has](#what-the-standard-library-has)
- [Reading compiler errors](#reading-compiler-errors)

## Syntax

Blocks are indented, comments start with `#`. Types come before names.

```rlc
import range
import serialization.print

const MAX_ROUNDS = 3

# constants that are not a number or a text come from a function
fun make_prices() -> Int[3]:
    return [2, 5, 9]

const PRICES = make_prices()

fun total(Int[3] prices, Bool discount) -> Int:
    let sum = 0
    for i in range(3):
        sum = sum + prices[i]
    let round = 0
    while round < MAX_ROUNDS:
        round = round + 1
        if round == 2 and discount:
            continue
        else if sum > 100 or !discount:
            break
        else:
            sum = sum - 1
    return sum

fun main() -> Int:
    print(total(PRICES, true))
    return 0
```

What other languages have and this one does not: `+=`, `++`, `x if c else y`,
`elif` (write `else if`), `not` (write `!`), `null`, default arguments, default
values of class fields, lambdas, `switch`, exceptions, `for` over an interval
with a start (`range` takes only a size).

These words cannot be names: `pass`, `type`, `of`, `in`, `is`, `ref`, `req`,
`gen`, `rul`, `evn`, `ext`, `system`, `enable`, `actions`, `can`, `classes`,
`ctx`, `frm`, `trait`, `cls`. `pass` is the one that games run into, name the
action `pass_turn`.

A variable called `s` hides the suffix of texts, and then `"text"s` does not
compile in that function.

## Numbers and BInt

`Int` is 64 bits, `/` between integers truncates towards zero, `%` has the sign
of the left side. `float(x)`, `int(x)` convert.

`BInt<low, high>` holds `low` to `high - 1` and starts at `low`. The bounds are
written as numbers or as a `const`.

```rlc
import bounded_arg
import serialization.print

using Health = BInt<0, 11>

fun main() -> Int:
    let health : Health
    health = 10
    health = health - 3
    print(health.value)           # 7
    health = health + 90
    print(health.value)           # 10, held at the limit without an error
    health = health.value / 3     # division needs .value
    if health == 3 and health < 5:
        print("comparisons work")
    let index = health.value * 2 + 1
    print(index)                  # an Int, never limited
    return 0
```

- Assigning and `+ - *` hold the result inside the bounds silently. This is
  convenient for health, and a trap for counters: with `BInt<0, 5>`, `count =
  count + 1` never reaches 5, so give the type room for the last value.
- Assigning to `.value` is not checked at all, and can put a number outside of
  the bounds. Assign to the variable itself.
- The number is on the right: `health > 3`, not `3 < health`.
- `.value` is needed to index an array, for `/`, to return or assign it as an
  `Int`, to pass it to a function that takes an `Int`, and between two `BInt`
  of different bounds.
- An `Int` cannot be passed where a `BInt` is expected. Declare a variable and
  assign it. In tests, write a small function that does it.

## Enums

An enum has a `.value`, starting at 0. `==` between two of them must be
declared, and `!=` too if you want it.

```rlc
import enum_utils
import serialization.print

enum Suit:
    hearts
    clubs
    spades

    fun equal(Suit other) -> Bool:
        return self.value == other.value

    fun not_equal(Suit other) -> Bool:
        return self.value != other.value

fun main() -> Int:
    let suit = Suit::clubs
    if suit != Suit::hearts:
        print(suit)               # clubs
    let last : Suit
    last.value = suit.max()       # 2, the highest value
    print(last)
    for each in range(suit):
        print(each)
    return 0
```

## Classes

Fields start at their default: 0, false, the low bound, the first of an enum,
empty. Read and write fields through `self`. To start from other values write a
function that builds the object, which is simpler than `init`: `init` has to
call `init` of every field first.

```rlc
import bounded_arg

cls Unit:
    BInt<0, 21> health
    Bool exhausted

    fun hit(Int damage):
        self.health = self.health - damage

    fun is_alive() -> Bool:
        return self.health > 0

fun make_unit(Int health) -> Unit:
    let unit : Unit
    unit.health = health
    return unit

fun main() -> Int:
    let unit = make_unit(12)
    unit.hit(20)
    if unit.is_alive():
        return 1
    return 0
```

Functions can have a precondition, `fun hit(Int damage) { damage > 0 }:`. The
program stops if a caller breaks it, so it is a cheap check of your own rules.

## References and copies

Arguments are passed by reference, numbers included, and the function can change
them. `let` copies, `ref` names something that exists already.

```rlc
import serialization.print

fun advance(Int turn):
    turn = turn + 1

fun main() -> Int:
    let turn = 0
    advance(turn)
    print(turn)          # 1
    let grid : Int[2][3]
    let copy = grid[1]
    copy[0] = 5
    ref row = grid[1]
    row[0] = 7
    print(grid)          # [[0, 0], [7, 0], [0, 0]]
    return 0
```

- Do not use a parameter as a scratch variable, the caller sees it. Copy it with
  `let` first.
- `let card = hand.get(i)` before `hand.erase(i)`. With `ref`, the name would then
  mean the next card.
- `Int[2][3]` is three rows of two. `grid[y][x]` goes with `T[COLUMNS][ROWS]`.
- A `for` over a vector gives references, so assigning changes the vector.

## Collections

`T[N]` has a fixed size. `BoundedVector<T, N>` has a maximum one, and is what a
state should use, since `Vector<T>` is left out of what learning players see.

```rlc
import bounded_arg
import collections.vector
import serialization.print

using Card = BInt<1, 14>

fun main() -> Int:
    let hand : BoundedVector<Card, 5>
    let card : Card
    card = 12
    hand.append(card)
    card = 4
    hand.append(card)
    print(hand.size())           # 2
    print(hand.get(0).value)     # 12
    hand.get(0) = 9              # get returns a reference
    hand.erase(0)                # shifts the others back
    let last = hand.pop()        # removes and returns the last
    print(hand.empty())          # true
    return last.value - 4
```

- `append` on a full `BoundedVector` does nothing, without an error. Size it for
  the worst case, or cards disappear.
- `append` needs exactly the type of the elements, `hand.append(3)` does not
  compile.
- There is no `contains`, `sort`, `insert` or `shuffle`: write the loop.
- `Dict<Key, Value>` of `collections.dictionary` has `insert`, `get`, `contains`,
  `remove`, `keys`. An array indexed by an enum's or a `BInt`'s `.value` is
  usually better in a state.

## Text

`"abc"` is a `StringLiteral`, `"abc"s` is a `String` and needs `import string`.
`+` joins two `String`. `to_string(x)` works on everything, states and actions
included, and so does `print(x)` of `serialization.print`.

## Action functions

```rlc
import action
import bounded_arg

using Place = BInt<0, 9>

cls Field:
    Bool[9] taken
    BInt<0, 10> count

act double_step(ctx Field field) -> DoubleStep:
    act first(Place place) { !field.taken[place.value] }
    field.taken[place.value] = true
    act second(Place place) { !field.taken[place.value] }
    field.taken[place.value] = true
    field.count = field.count + 2

@classes
act play() -> Game:
    frm field : Field
    while field.count < 7:
        actions:
            act single(Place place) { !field.taken[place.value] }
                field.taken[place.value] = true
                field.count = field.count + 1
            act double()
                subaction*(field) steps = double_step(field)
            act stop()
                return

fun main() -> Int:
    let game = play()
    let place : Place
    game.single(place)
    if can game.single(place):
        return 1
    game.double()
    let any_move : AnyGameAction
    for move in enumerate(any_move):
        if can apply(move, game):
            apply(move, game)
            return 0
    return 1
```

- Variables used after a later action are `frm`, arguments of actions too. Others
  are `let`. A `ref` never survives an action, write it again after it. `frm`
  variables can be read from outside, as `game.field`.
- An action alone in the code has its consequences after it, at the same
  indentation, and no `:`. Inside `actions:` the consequences of an alternative
  are indented under it, and all alternatives continue after the block.
- The first level of an `actions:` block contains only `act`. An `if` there is
  accepted by the compiler, but it becomes a consequence of the alternative above
  it, so an `act` inside is not offered with the others. Put the condition in the
  precondition: `act attack() { !peaceful }`.
- The conditions in the braces are separated by commas and checked in order, and
  the first false one stops, so test an index before you use it. They see the
  arguments of the action, `frm` and `ctx` variables, and can call functions.
  They must not change the state.
- A `while` can contain actions, a `for` cannot.
- `continue`, `break` and `return` work around actions. `return` ends the
  function it is written in.
- The same name can be used in several places, if the arguments have the same
  types. They become one kind of move, here `GameSingle`, `GameFirst` and so on.
- Arguments of the actions of a game are `BInt`, `Bool`, enums, or classes made of
  them. `Int` and arrays have no list of values, so moves would be missing from
  the menu, the tests and the training. Instead of an array, use several actions.
- `subaction*(field) steps = double_step(field)`: the arguments of the call, and
  before the name the `ctx` ones again.

## What the standard library has

| Module | For rules |
| --- | --- |
| `action` | `enumerate`, `apply`, `parse_and_execute`, and through it `bounded_arg`, `vector`, `print`, `enum_utils`, `min`, `max`, `abs` |
| `machine_learning` | `Hidden`, `HiddenInformation` |
| `bounded_arg` | `BInt`, and `LinearlyDistributedInt` for large amounts such as money, which learning players see as one number instead of one flag for each value |
| `collections.vector` | `Vector`, `BoundedVector` |
| `collections.dictionary` | `Dict` |
| `range` | `range(n)` |
| `enum_utils` | `range(enum)`, `.max()`, `.as_int()`, `.from_int(n)` |
| `string` | `String`, `to_string` |
| `rng` | a generator for tests. Rules take chance as actions instead |

## Reading compiler errors

Only the first error matters, and the long list of `remark: Candidate` after it is
noise. Pipe through `grep -A2 error:`.

| Error | Usual cause |
| --- | --- |
| `declared as a local variable, but it is used in different actions` | `let` or an argument that must be `frm` |
| `Could not find matching function equal(X,X)` | an enum or class without its `equal` |
| `Could not find matching function assign(Int,BInt<...>)`, `less(Int,BInt...)`, `add(Int,BInt...)` | `.value` missing, or the `BInt` is on the right |
| `Could not find matching function append(...)` | the element has another type |
| `Could not find matching function s(StringLiteral)` | a variable called `s` |
| `Array access must have a integer index operand` | `.value` missing |
| `Unexpected token: 'KeywordPass'` or other `Keyword` | a reserved word as a name |
| `empty expression` at an operator | `+=` |
| `actions inside for loops are not allowed` | make it a `while` with a `frm` counter |
| `Multiple definitions of actions with same name but different argument types` | give one of them another name |
| `Multiple definitions of function main` | the game has a `main` and was compiled with another file that has one |
