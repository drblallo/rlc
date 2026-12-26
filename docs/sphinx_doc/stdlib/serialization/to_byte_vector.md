# serialization.to_byte_vector

```rlc
import serialization.to_byte_vector
```

It also imports `collections.vector`, `enum_utils`, `string`.

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/serialization/to_byte_vector.rl)

## ByteVectorSerializable

```rlc
trait<T> ByteVectorSerializable:
    fun append_to_vector(T to_add, Vector<Byte> output)
```

Trait that must be implemented by a type
to override the standad way it is added to
a vector of bytes

## ByteVectorParsable

```rlc
trait<T> ByteVectorParsable:
    fun parse_from_vector(T result, Vector<Byte> input, Int index) -> Bool
```

Trait that can be implemented to override the default conversion
from a array of bytes to a object.
It must be implemented if the trait has implemented ByteVectorSerializable

## Functions

```rlc
fun append_to_vector(Int to_add, Vector<Byte> output)
fun append_to_vector(Float to_add, Vector<Byte> output)
fun append_to_vector(Bool to_add, Vector<Byte> output)
fun append_to_vector(Byte to_add, Vector<Byte> output)
fun<Enum T> append_to_vector(T to_add, Vector<Byte> output)
fun<T> append_to_vector(Vector<T> to_add, Vector<Byte> output)
fun<T, Int X> append_to_vector(T[X] to_add, Vector<Byte> output)
```

```rlc
fun<T> append_to_byte_vector(T to_convert, Vector<Byte> out)
```

converts `to_convert` to a sequence of bytes and adds it
to `out`.

```rlc
fun<T> as_byte_vector(T to_convert) -> Vector<Byte>
```

converts `to_convert` to a sequence of bytes

```rlc
fun wrapped(Int value, Int size) -> Int
```

The remainder of `value` divided by `size`, which is never negative.

```rlc
fun parse_from_vector(Int result, Vector<Byte> input, Int index) -> Bool
fun parse_from_vector(Float result, Vector<Byte> input, Int index) -> Bool
fun parse_from_vector(Bool result, Vector<Byte> input, Int index) -> Bool
fun parse_from_vector(Byte result, Vector<Byte> input, Int index) -> Bool
fun<T> parse_from_vector(Vector<T> output, Vector<Byte> input, Int index) -> Bool
```

```rlc
fun<T, Int max_size> parse_from_vector(BoundedVector<T, max_size> output, Vector<Byte> input, Int index) -> Bool
```

fails if there are more elements than the vector can hold

```rlc
fun parse_from_vector(String output, Vector<Byte> input, Int index) -> Bool
fun<Enum X> parse_from_vector(X to_add, Vector<Byte> input, Int index) -> Bool
fun<T, Int X> parse_from_vector(T[X] to_add, Vector<Byte> input, Int index) -> Bool
```

fails if the null terminator is missing

```rlc
fun<T> from_byte_vector(T result, Vector<Byte> input) -> Bool
```

converts the bytes in `input` into a T and
assigns the value to `result`. Returns false if the conversion failed.

```rlc
fun<T> from_byte_vector(T result, Vector<Byte> input, Int read_bytes) -> Bool
```

converts the bytes in `input` starting at `read_bytes` into a T and
assigns the value to `result`. Returns false if the conversion failed.
read_bytes is advanced up to the index of the first bytes not used to
parse `result`
