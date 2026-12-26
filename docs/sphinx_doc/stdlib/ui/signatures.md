# ui.signatures

What the functions that a scene names take and return. They are checked when
the interface is generated.

```rlc
import ui.signatures
```

It also imports [`action`](../action.md), [`string`](../string.md), [`diagnostics`](../diagnostics.md), [`ui.emitter`](../ui/emitter.md).

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/ui/signatures.rl)

## Functions

```rlc
fun arity_after_game(type F, type G) -> Int
```

Returns how many `Int` arguments F takes after the game G, or -1 when it
takes something else.

```rlc
fun call_arity(type F, type G) -> Int
```

As `arity_after_game`, but -1 also when F does not return an `Int`.

```rlc
fun returns_bool(type F) -> Bool
```

Whether F returns a `Bool`.

```rlc
fun returns_int(type F) -> Bool
```

Whether F returns an `Int`.

```rlc
fun returns_action(type F, type G) -> Bool
```

Whether F returns an action of the game G, or one of several.

```rlc
fun asks_about(type F, type V) -> Bool
```

Whether F takes a V, and maybe the viewer after it.

```rlc
fun asks_viewer(type F) -> Bool
```

Whether a function that `asks_about` something also takes the viewer.

```rlc
fun animates(type F, type G, type A) -> Bool
```

Whether F takes the game G and then the action A.

```rlc
fun<G, Language L> signature_error(
    Emitter<G, L> out,
    StringLiteral location,
    StringLiteral function,
    StringLiteral game,
    StringLiteral result,
    Int count
)
```

Stops with an error that says what a function must return and take: the game,
and `count` numbers.
