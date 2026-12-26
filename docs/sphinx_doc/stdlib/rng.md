# rng

```rlc
import rng
```

It also imports `collections.vector`.

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/rng.rl)

## RNG

```rlc
cls RNG:
    Int[4] s
```

### Methods of RNG

```rlc
fun randint(Int min, Int max) -> Int
fun set_seed(Int new_seed)
fun next() -> Int
```

## configure_rng

```rlc
act configure_rng() -> ConfigureRNG:
    act set_rng_bit(Bool bit)
```

## Functions

```rlc
fun make_rng(Int seed) -> RNG
fun size_as_observation_tensor(RNG obj) -> Int
fun size_as_observation_tensor(ConfigureRNG obj) -> Int
fun write_in_observation_tensor(RNG obj, Int observer_id, Vector<Float> output, Int counter)
fun write_in_observation_tensor(ConfigureRNG obj, Int observer_id, Vector<Float> output, Int counter)
```
