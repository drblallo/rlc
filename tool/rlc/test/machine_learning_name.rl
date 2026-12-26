# RUN: rlc %s -o %t -i %stdlib
# RUN: %t%exeext

# the name that these declarations had before
import machine_learning

fun main() -> Int:
  let value : HiddenInformation<BInt<0, 4>>
  value.owner = 1
  if to_observation_tensor(value, 1).size() != 4:
    return 1
  return enumerate(value.value).size() - 4
