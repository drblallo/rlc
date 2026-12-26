# learn

```rlc
import learn
```

It also imports `action`.

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/learn.rl)

## Functions

```rlc
fun gen_printer_parser()
```

```rlc
fun<Groups, Any> policy_action_tables(Groups groups, Any variant) -> Vector<Vector<Any>>
```

Keep the existing action representation for apply, masks and replay.
Each inner alternative enumerates only the choices at one resumption group.
