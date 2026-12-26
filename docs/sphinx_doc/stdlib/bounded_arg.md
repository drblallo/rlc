# bounded_arg

```rlc
import bounded_arg
```

It also imports `serialization.to_byte_vector`, `string`.

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/bounded_arg.rl)

## BInt

```rlc
cls<Int min, Int max> BInt:
    Int value
```

An integer from `min` (inclusive) to `max` (exclusive). For example,
`BInt<0, 3>` enumerates 0, 1 and 2. The default observation encodes these
choices as a one-hot vector.

### Methods of BInt

```rlc
fun init()
fun equal(Int other) -> Bool
fun equal(BInt<min, max> other) -> Bool
fun less(BInt<min, max> other) -> Bool
fun less(Int other) -> Bool
fun greater(BInt<min, max> other) -> Bool
fun greater(Int other) -> Bool
fun greater_equal(BInt<min, max> other) -> Bool
fun greater_equal(Int other) -> Bool
fun less_equal(BInt<min, max> other) -> Bool
fun less_equal(Int other) -> Bool
fun assign(Int other)
fun not_equal(Int other) -> Bool
fun not_equal(BInt<min, max> other) -> Bool
fun add(Int val) -> BInt<min, max>
fun add(BInt<min, max> other) -> BInt<min, max>
fun mul(BInt<min, max> other) -> BInt<min, max>
fun reminder(Int val) -> BInt<min, max>
fun reminder(BInt<min, max> val) -> BInt<min, max>
fun mul(Int val) -> BInt<min, max>
fun sub(BInt<min, max> other) -> BInt<min, max>
fun sub(Int val) -> BInt<min, max>
```

## LinearlyDistributedInt

```rlc
cls<Int min, Int max> LinearlyDistributedInt:
    Int value
```

A integer with a max and min, so that
enumerate will return the range of values
between the two, and machine learning serialization
will serialize it as a single float with normalized value
(real_value - min - ((max - min) / 2)) / (max - min).
This class makes sense when it is used to rappresent
integers that appear with the same frequency for
each possible value.

### Methods of LinearlyDistributedInt

```rlc
fun init()
fun equal(Int other) -> Bool
fun equal(LinearlyDistributedInt<min, max> other) -> Bool
fun less(LinearlyDistributedInt<min, max> other) -> Bool
fun less(Int other) -> Bool
fun greater(LinearlyDistributedInt<min, max> other) -> Bool
fun greater(Int other) -> Bool
fun greater_equal(LinearlyDistributedInt<min, max> other) -> Bool
fun greater_equal(Int other) -> Bool
fun less_equal(LinearlyDistributedInt<min, max> other) -> Bool
fun less_equal(Int other) -> Bool
fun assign(Int other)
fun not_equal(Int other) -> Bool
fun not_equal(LinearlyDistributedInt<min, max> other) -> Bool
fun add(Int val) -> LinearlyDistributedInt<min, max>
fun add(LinearlyDistributedInt<min, max> other) -> LinearlyDistributedInt<min, max>
fun mul(LinearlyDistributedInt<min, max> other) -> LinearlyDistributedInt<min, max>
fun reminder(Int val) -> LinearlyDistributedInt<min, max>
fun reminder(LinearlyDistributedInt<min, max> val) -> LinearlyDistributedInt<min, max>
fun mul(Int val) -> LinearlyDistributedInt<min, max>
fun sub(LinearlyDistributedInt<min, max> other) -> LinearlyDistributedInt<min, max>
fun sub(Int val) -> LinearlyDistributedInt<min, max>
```

## Functions

```rlc
fun<Int min, Int max> max(BInt<min, max> l, BInt<min, max> r) -> BInt<min, max>
fun<Int min, Int max> min(BInt<min, max> l, BInt<min, max> r) -> BInt<min, max>
fun<Int min, Int max> append_to_vector(BInt<min, max> to_add, Vector<Byte> output)
fun<Int min, Int max> parse_from_vector(BInt<min, max> to_add, Vector<Byte> output, Int index) -> Bool
fun<Int min, Int max> append_to_string(BInt<min, max> to_add, String output)
fun<Int min, Int max> parse_string(BInt<min, max> to_add, String input, Int index) -> Bool
fun<Int min, Int max> enumerate(BInt<min, max> to_add, Vector<BInt<min, max>> output)
fun<Int min, Int max> tensorable_warning(BInt<min, max> x, String out)
fun<Int min, Int max> max(LinearlyDistributedInt<min, max> l, LinearlyDistributedInt<min, max> r) -> LinearlyDistributedInt<min, max>
fun<Int min, Int max> min(LinearlyDistributedInt<min, max> l, LinearlyDistributedInt<min, max> r) -> LinearlyDistributedInt<min, max>
fun<Int min, Int max> append_to_vector(LinearlyDistributedInt<min, max> to_add, Vector<Byte> output)
fun<Int min, Int max> parse_from_vector(LinearlyDistributedInt<min, max> to_add, Vector<Byte> output, Int index) -> Bool
fun<Int min, Int max> append_to_string(LinearlyDistributedInt<min, max> to_add, String output)
fun<Int min, Int max> parse_string(LinearlyDistributedInt<min, max> to_add, String input, Int index) -> Bool
fun<Int min, Int max> enumerate(LinearlyDistributedInt<min, max> to_add, Vector<LinearlyDistributedInt<min, max>> output)
fun<Int min, Int max> tensorable_warning(LinearlyDistributedInt<min, max> x, String out)
```
