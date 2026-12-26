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

Changes how many numbers there are, which are none if `new_size` is
negative.

## Functions

```rlc
fun range(Int size) -> Range
```

The numbers from 0 to `size - 1`, to loop over them. There are none if
`size` is negative.

**Example:**

```rl
for i in range(3):
    print(i)
```
