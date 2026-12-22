# Plays random games and reports what looks wrong with the rules.
# It is compiled together with a game, which must not have a main:
#
#   rlc game.rl check_rules.rl -o check && ./check
#
# The game must provide play() -> Game marked with @classes,
# get_current_player(Game), get_num_players() and score(Game, Int).
import action
import machine_learning
import rng
import string

const CHECK_GAMES = 200
# A game longer than this is reported as one that may never end.
const CHECK_MAX_MOVES = 5000

fun check_fail(Game game, String problem):
    print("FAILED: "s + problem)
    print("in the state:"s)
    print(game)
    assert(false, "the rules are broken, see above")

# The position of the kind of a move among all the kinds.
fun check_kind(AnyGameAction move) -> Int:
    let kind = 0
    for field of move:
        using Kind = type(field)
        if move is Kind:
            return kind
        kind = kind + 1
    return -1

fun check_player(Game game):
    let player = get_current_player(game)
    if game.is_done():
        if player != -4:
            check_fail(game, "get_current_player must return -4 when the game is over, not "s + to_string(player))
    else if player < -1 or player >= get_num_players():
        check_fail(game, "get_current_player returned "s + to_string(player) + " while the game is not over"s)

fun main() -> Int:
    let first = play()
    let any_move : AnyGameAction
    print_enumeration_errors(any_move)
    emit_observation_tensor_warnings(first)

    let groups : ResumptionGameAction
    let cache : ActionGroupCache<ResumptionGameAction, AnyGameAction>
    let rng = make_rng(42)
    let legal_count : Vector<Int>
    let played_count : Vector<Int>
    for field of any_move:
        legal_count.append(0)
        played_count.append(0)
    let totals : Vector<Float>
    totals.resize(get_num_players())
    let any_score = false
    let moves = 0
    let longest = 0

    let index = 0
    while index < CHECK_GAMES:
        let game = play()
        let length = 0
        check_player(game)
        while !game.is_done():
            if length == CHECK_MAX_MOVES:
                check_fail(game, "the game is still going after many random moves, it may never end"s)
            let legal : Vector<Int>
            ref candidates = cache.get(game.resume_index)
            let i = 0
            while i < candidates.size():
                if can apply(candidates.get(i), game):
                    legal.append(i)
                i = i + 1
            if legal.empty():
                check_fail(game, "the game is not over but nobody has a legal move"s)
            # Pick the kind first, so that a kind with few moves is tried too.
            let seen : Vector<Int>
            for position in legal:
                let kind = check_kind(candidates.get(position))
                let known = false
                for other in seen:
                    if other == kind:
                        known = true
                if !known:
                    seen.append(kind)
                    legal_count.get(kind) = legal_count.get(kind) + 1
            let wanted = seen.get(rng.randint(0, seen.size()))
            let choice = legal.get(rng.randint(0, legal.size()))
            while check_kind(candidates.get(choice)) != wanted:
                choice = legal.get(rng.randint(0, legal.size()))
            played_count.get(wanted) = played_count.get(wanted) + 1
            apply(candidates.get(choice), game)
            check_player(game)
            length = length + 1
        moves = moves + length
        longest = max(longest, length)
        let player = 0
        while player < get_num_players():
            totals.get(player) = totals.get(player) + score(game, player)
            if score(game, player) != 0.0:
                any_score = true
            player = player + 1
        index = index + 1

    print("games: "s + to_string(CHECK_GAMES) + ", average moves: "s + to_string(moves / CHECK_GAMES) + ", longest: "s + to_string(longest))
    let player = 0
    while player < get_num_players():
        print("average score of player "s + to_string(player) + ": "s + to_string(totals.get(player) / float(CHECK_GAMES)))
        player = player + 1
    if !any_score:
        print("WARNING: every finished game scored 0 for every player"s)
    let kind = 0
    for name, field of any_move:
        print(s(name) + ": legal at "s + to_string(legal_count.get(kind)) + " decisions, played "s + to_string(played_count.get(kind)) + " times"s)
        if legal_count.get(kind) == 0:
            print("WARNING: this move was never legal"s)
        kind = kind + 1
    return 0
