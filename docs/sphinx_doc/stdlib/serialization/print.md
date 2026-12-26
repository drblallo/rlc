# serialization.print

```rlc
import serialization.print
```

It also imports `string`.

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/serialization/print.rl)

## Functions

```rlc
ext fun print_string(String s)
ext fun print_string_lit(StringLiteral s)
```

```rlc
fun<T> print(T to_print)
```

print a arbitrary object to stdout

```rlc
fun<T> print_indented(T to_print)
```

print a arbitrary object to stdout on multiple
lines and indented
