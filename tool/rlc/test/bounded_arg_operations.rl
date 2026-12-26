# RUN: rlc %s -o %t -i %stdlib
# RUN: %t%exeext

import bounded_arg
import string

fun check(BInt<2, 10> x) -> Bool:
  x = 7
  if x + 1 != 8 or x + 5 != 9 or x - 9 != 2 or x * 2 != 9:
    return false
  if x / 2 != 3 or x / 7 != 2 or x % 4 != 3 or x % 7 != 2:
    return false
  let two : BInt<2, 10>
  two = 2
  if x + two != 9 or x - two != 5 or x * two != 9 or x / two != 3 or x % two != 2:
    return false

  # a value that cannot be read does not change the one that was there
  if from_string(x, "12"s) or x != 7 or from_string(x, "a"s) or x != 7:
    return false
  return from_string(x, "4"s) and x == 4

fun check(LinearlyDistributedInt<2, 10> x) -> Bool:
  x = 7
  if x + 1 != 8 or x + 5 != 9 or x - 9 != 2 or x * 2 != 9:
    return false
  if x / 2 != 3 or x / 7 != 2 or x % 4 != 3 or x % 7 != 2:
    return false
  let two : LinearlyDistributedInt<2, 10>
  two = 2
  if x + two != 9 or x - two != 5 or x * two != 9 or x / two != 3 or x % two != 2:
    return false

  # a value that cannot be read does not change the one that was there
  if from_string(x, "12"s) or x != 7 or from_string(x, "a"s) or x != 7:
    return false
  return from_string(x, "4"s) and x == 4

fun main() -> Int:
  let choice : BInt<2, 10>
  if !check(choice):
    return 1
  let quantity : LinearlyDistributedInt<2, 10>
  if !check(quantity):
    return 2
  return 0
