# observation

Turning values into the numbers that machine learning observes.

**Example:**

```rl
to_observation_tensor(state, 0) # what the first player sees
```

```rlc
import observation
```

It also imports [`collections.vector`](collections/vector.md), [`string`](string.md), [`bounded_arg`](bounded_arg.md), [`enum_utils`](enum_utils.md), [`enumeration`](enumeration.md), [`hidden`](hidden.md), [`math.numeric`](math/numeric.md), [`serialization.print`](serialization/print.md).

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/observation.rl)

## Tensorable

```rlc
trait<T> Tensorable:
  fun write_in_observation_tensor(T obj, Int observer_id, Vector<Float> output, Int counter)
  fun size_as_observation_tensor(T obj) -> Int
```

A type that chooses how machine learning observes it.
`size_as_observation_tensor` returns how many numbers it takes, which must
not depend on the value. `write_in_observation_tensor` writes that many from
`counter` on, and moves `counter` after them. They should be from -1 to 1,
and one-hot when they stand for a choice. `observer_id` is the player that
observes, for what is not shown to everyone.

Types that do not implement it are observed through their fields.

**Satisfied by:** [`BInt`](bounded_arg.md#bint), `Bool`, [`BoundedVector`](collections/vector.md#boundedvector), `Byte`, [`ConfigureRNG`](rng.md#configure_rng), `Float`, [`Hidden`](hidden.md#hidden-1), [`HiddenInformation`](hidden.md#hiddeninformation), `Int`, [`LinearlyDistributedInt`](bounded_arg.md#linearlydistributedint), [`RNG`](rng.md#rng-1), [`Vector`](collections/vector.md#vector).

## CustomTensorWarnings

```rlc
trait<T> CustomTensorWarnings:
  fun tensorable_warning(T x, String out, Vector<String> context)
```

A type that warns when machine learning would not observe it, or that looks
for such types in its elements. `context` has the names of the fields that
lead to `x`.

**Satisfied by:** [`BoundedVector`](collections/vector.md#boundedvector), `Float`, `Int`, [`Vector`](collections/vector.md#vector).

## Functions

```rlc
fun write_zeros_in_observation_tensor(Int count, Vector<Float> output, Int index)
```

Writes `count` zeros from `index` on and moves `index` after them. Whatever
has nothing to show must still fill the room that size_as_observation_tensor
declares: the tensor can hold the observation of another player.

```rlc
fun write_in_observation_tensor(
    Int value,
    Int min,
    Int max,
    Vector<Float> output,
    Int index
)
```

Writes `value` as a one-hot vector: a number for each value from `min` to
`max - 1`, all of them 0 but that of `value`, which is 1.

```rlc
fun write_in_observation_tensor(
    Int obj,
    Int observer_id,
    Vector<Float> output,
    Int index
)
```

Writes nothing. What an Int without bounds means is not known, so it is not
observed, and `tensorable_warning` tells it.

```rlc
fun size_as_observation_tensor(Int obj) -> Int
```

An Int is not observed.

```rlc
fun write_in_observation_tensor(
    Float obj,
    Int observer_id,
    Vector<Float> output,
    Int index
)
```

Writes nothing, as for an Int.

```rlc
fun size_as_observation_tensor(Float obj) -> Int
```

A Float is not observed.

```rlc
fun write_in_observation_tensor(
    Bool obj,
    Int observer_id,
    Vector<Float> output,
    Int index
)
```

Writes 1 for true and 0 for false.

```rlc
fun size_as_observation_tensor(Bool obj) -> Int
```

A Bool is a number.

```rlc
fun write_in_observation_tensor(
    Byte obj,
    Int observer_id,
    Vector<Float> output,
    Int index
)
```

Writes a one-hot vector.

```rlc
fun size_as_observation_tensor(Byte obj) -> Int
```

A Byte has 256 values.

```rlc
fun<T, Int X> write_in_observation_tensor(
    T[X] obj,
    Int observer_id,
    Vector<Float> output,
    Int index
)
```

Writes the elements one after the other.

```rlc
fun<T, Int X> size_as_observation_tensor(T[X] obj) -> Int
```

An array takes the room of all of its elements.

```rlc
fun<T> write_in_observation_tensor(
    Vector<T> obj,
    Int observer_id,
    Vector<Float> output,
    Int index
)
```

Writes nothing, because a Vector can have any size. Use a `BoundedVector`
for what must be observed.

```rlc
fun<T> size_as_observation_tensor(Vector<T> obj) -> Int
```

A Vector is not observed.

```rlc
fun<T, Int max_size> write_in_observation_tensor(
    BoundedVector<T, max_size> obj,
    Int observer_id,
    Vector<Float> output,
    Int index
)
```

Writes the elements one after the other, and zeros for those that are
missing up to `max_size`.

```rlc
fun<T, Int max_size> size_as_observation_tensor(BoundedVector<T, max_size> obj) -> Int
```

A BoundedVector always takes the room of `max_size` elements.

```rlc
fun<Int min, Int max> write_in_observation_tensor(
    BInt<min, max> obj,
    Int observer_id,
    Vector<Float> output,
    Int index
)
```

Writes a one-hot vector.

```rlc
fun<Int min, Int max> size_as_observation_tensor(BInt<min, max> obj) -> Int
```

A BInt has a number for each of its values.

```rlc
fun<Int min, Int max> write_in_observation_tensor(
    LinearlyDistributedInt<min, max> obj,
    Int observer_id,
    Vector<Float> output,
    Int index
)
```

Writes a number, which is -0.5 for `min` and less than 0.5 for all the
others.

```rlc
fun<Int min, Int max> size_as_observation_tensor(
    LinearlyDistributedInt<min, max> obj
) -> Int
```

A LinearlyDistributedInt is a single number.

```rlc
fun<T> write_in_observation_tensor(
    Hidden<T> obj,
    Int observer_id,
    Vector<Float> output,
    Int index
)
```

Writes nothing, whoever observes.

```rlc
fun<T> size_as_observation_tensor(Hidden<T> obj) -> Int
```

What is hidden takes no room.

```rlc
fun<T> write_in_observation_tensor(
    HiddenInformation<T> obj,
    Int observer_id,
    Vector<Float> output,
    Int index
)
```

Writes the value for the players that see it, and zeros for the others.

```rlc
fun<T> size_as_observation_tensor(HiddenInformation<T> obj) -> Int
```

The room of the value, whether it is visible or not.

```rlc
fun<T> to_observation_tensor(T obj, Int observer_id, Vector<Float> output)
```

Writes in `output` what the player `observer_id` sees of `obj`. `output`
must already have room for the `observation_tensor_size` of `obj`.

```rlc
fun<T> to_observation_tensor(
    T obj,
    Int observer_id,
    Vector<Float> output,
    Int written_bytes
)
```

The same, from the position `written_bytes` on, which is moved after what is
written. In spite of its name it counts numbers.

```rlc
fun<T> to_observation_tensor(T obj, Int observer_id) -> Vector<Float>
```

Returns what the player `observer_id` sees of `obj`.

```rlc
fun<T> observation_tensor_size(T obj) -> Int
```

How many numbers the observation of `obj` takes. It does not depend on its
value.

```rlc
fun tensorable_warning(Int x, String out, Vector<String> context)
fun tensorable_warning(Float x, String out, Vector<String> context)
fun<T> tensorable_warning(OwningPtr<T> x, String out, Vector<String> context)
fun<T, Int size> tensorable_warning(T[size] x, String out, Vector<String> context)
fun<T, Int max_size> tensorable_warning(
    BoundedVector<T, max_size> x,
    String out,
    Vector<String> context
)
fun<T> tensorable_warning(Vector<T> x, String out, Vector<String> context)
```

Appends to `out` that values of this type are not observed. The elements of
arrays and bounded vectors are checked instead of them.

```rlc
fun<T> to_observation_tensor_warnings(T obj) -> String
```

Returns the fields of `obj` that machine learning does not observe, and why,
or an empty string if there are none. Wrap in `Hidden` what is left out on
purpose.

```rlc
fun<T> emit_observation_tensor_warnings(T obj)
```

Prints what `to_observation_tensor_warnings` returns, if there is something.
