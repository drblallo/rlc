# serialization.print

Printing to the standard output.

```rlc
import serialization.print
```

It also imports [`string`](../string.md).

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/serialization/print.rl)

## Functions

```rlc
ext fun print_string(String s)
```

Prints a string and a new line.

```rlc
ext fun print_string_lit(StringLiteral s)
```

```rlc
fun<T> print(T to_print)
```

Prints a value of any type, as `to_string` writes it, and a new line.
Strings have no quotes.

```rlc
fun<T> print_indented(T to_print)
```

Prints a value on more lines, indented as `to_indented_lines` does.
