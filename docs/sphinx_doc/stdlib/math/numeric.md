# math.numeric

Functions on numbers.

```rlc
import math.numeric
```

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/math/numeric.rl)

## Functions

```rlc
fun max(Int a, Int b) -> Int
fun max(Float a, Float b) -> Float
```

The larger of two numbers.

```rlc
fun min(Int a, Int b) -> Int
fun min(Float a, Float b) -> Float
```

The smaller of two numbers.

```rlc
ext fun sqrt(Float f) -> Float
```

The square root of a number.

```rlc
fun abs(Int a) -> Int
fun abs(Float a) -> Float
```

The absolute value of a number.

```rlc
fun near(Float value, Float target, Float distance) -> Bool
```

Whether `value` is less than `distance` away from `target`.
