# learn

What `rlc-learn` adds to a game to train on it. It is not imported: the tool
compiles it with the game, which declares `Game`.

```rlc
import learn
```

It also imports [`action`](action.md).

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/learn.rl)

## Functions

```rlc
fun gen_printer_parser()
```

Uses the functions that Python needs of the game, so that they are part of
the program.

```rlc
fun<Groups, Any> policy_action_tables(Groups groups, Any variant) -> Vector<Vector<Any>>
```

Returns the candidate actions of each resumption group, which are the
choices that a network has when the game waits there. The actions are those
that `enumerate` returns for `AnyGameAction`.
