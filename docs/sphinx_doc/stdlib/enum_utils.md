# enum_utils

```rlc
import enum_utils
```

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/enum_utils.rl)

## Enum

```rlc
trait<T> Enum:
  fun max(T obj) -> Int
  fun is_enum(T obj) -> Bool
  fun as_int(T obj) -> Int
  fun from_int(T obj, Int new_value)
  fun as_string_literal(T obj) -> StringLiteral
```

## EnumRange

```rlc
cls<T> EnumRange
```

### Methods of EnumRange

```rlc
fun get(Int x) -> T
fun size() -> Int
```

## Functions

```rlc
fun<Enum T> range(T t) -> EnumRange<T>
```
