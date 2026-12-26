# learn

What Python and JavaScript need of a game, to train on it and to show it.
`rlc-learn`, `rlc-play` and the other tools compile it with the game by
themselves. A program that is compiled by hand can import it, or name it
among the files to compile. The program must declare `Game`.

```rlc
import learn
```

It also imports [`action`](action.md), [`algorithms.equal`](algorithms/equal.md), [`observation`](observation.md), [`serialization.print`](serialization/print.md), [`serialization.to_byte_vector`](serialization/to_byte_vector.md).

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/learn.rl)

## Functions

```rlc
fun<FrameType, AllActionsVariant> gen_python_methods(
    FrameType state_var,
    AllActionsVariant variant
)
```

Uses every function that Python and JavaScript need, so that they are part
of the program and can be called. It is not meant to run.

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
