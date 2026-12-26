# diagnostics

```rlc
import diagnostics
```

It also imports `string`.

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/diagnostics.rl)

## Functions

```rlc
ext fun error_at(StringLiteral location, String message)
ext fun error_at(StringLiteral location, StringLiteral message)
```

Interpreter diagnostics at a compile-time source_location result.
