# RUN: rlc %s -o %t -i %stdlib
# RUN: %t%exeext

import math.numeric

fun main() -> Int:
  if max(1.5, 2.5) != 2.5 or max(2.5, 1.5) != 2.5:
    return 1
  if min(1.5, 2.5) != 1.5 or min(2.5, 1.5) != 1.5:
    return 2
  if abs(-1.5) != 1.5 or abs(1.5) != 1.5:
    return 3
  if max(1, 2) != 2 or min(1, 2) != 1 or abs(-1) != 1:
    return 4
  return 0
