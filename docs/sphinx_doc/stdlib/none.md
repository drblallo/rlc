# none

Results that can be missing.

```rlc
import none
```

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/none.rl)

## Nothing

```rlc
cls Nothing
```

The absence of a value, for functions that do not always have one to return:

**Example:**

```rl
fun maybe_int() -> Int | Nothing
```

## Functions

```rlc
fun none() -> Nothing
```

Returns a `Nothing`.
