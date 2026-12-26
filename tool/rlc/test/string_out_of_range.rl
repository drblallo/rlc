# RUN: rlc %s -o %t -i %stdlib --sanitize
# RUN: %t%exeext
# RUN: rlc --interpret %s -i %stdlib

# What does not fit in a type is not read, and leaves it as it was.

import string

fun main() -> Int:
  let i = 5
  let index = 0
  if from_string(i, "9223372036854775808"s, index) or i != 5 or index != 0:
    return 1
  if from_string(i, "-9223372036854775809"s) or i != 5:
    return 2
  if !from_string(i, " 9223372036854775807,"s, index) or i != 9223372036854775807 or index != 20:
    return 3

  let b = byte(5)
  if from_string(b, "128"s) or from_string(b, "-129"s) or from_string(b, "x"s) or b != byte(5):
    return 4
  if !from_string(b, "127"s) or b != byte(127) or !from_string(b, "-128"s) or b != byte(-128):
    return 5

  let f = 0.0
  index = 0
  if !from_string(f, "-1.5e2}"s, index) or f != -150.0 or index != 6 or from_string(f, "}"s):
    return 6

  let few : BoundedVector<Int, 2>
  if from_string(few, "[1, 2, 3]"s):
    return 7
  if !from_string(few, "[4, 5]"s) or few.size() != 2 or few.get(1) != 5:
    return 8
  return 0
