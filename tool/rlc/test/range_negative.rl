# RUN: rlc %s -o %t -i %stdlib
# RUN: %t%exeext

import range

fun main() -> Int:
  for i in range(-2):
    return 1
  for i in range(0):
    return 2
  let sum = 0
  for i in range(4):
    sum = sum + i
  return sum - 6
