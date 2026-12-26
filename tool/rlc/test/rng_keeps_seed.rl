# RUN: rlc %s -o %t -i %stdlib
# RUN: %t%exeext

import rng

fun main() -> Int:
  let seed = 42
  let first = make_rng(seed)
  let second = make_rng(seed)
  if seed != 42:
    return 1
  if first.next() != second.next():
    return 2
  return 0
