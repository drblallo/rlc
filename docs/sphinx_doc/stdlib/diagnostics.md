# diagnostics

Errors that generators report about the program they read.

```rlc
import diagnostics
```

It also imports [`string`](string.md).

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/diagnostics.rl)

## Functions

```rlc
ext fun error_at(StringLiteral location, String message)
ext fun error_at(StringLiteral location, StringLiteral message)
```

Reports an error at a position of the source, which `source_location`
returns. Only programs that run in the interpreter can use it, as generators
do.
