# range

Loops over numbers.

```rlc
import range
```

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/range.rl)

## Range

```rlc
cls Range
```

The numbers from 0 to a size, as `range` returns them for a loop.

### Methods of Range

```rlc
fun get(Int i) -> Int
```

Returns `i`.

```rlc
fun size() -> Int
```

How many numbers there are.

```rlc
fun set_size(Int new_size)
```

Changes how many numbers there are.

## Functions

```rlc
fun range(Int size) -> Range
```

The numbers from 0 to `size - 1`, to loop over them.

```rl
for i in range(3):
    print(i)
```
