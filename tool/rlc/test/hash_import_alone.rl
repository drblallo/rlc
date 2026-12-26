# RUN: rlc %s -o %t -i %stdlib
# RUN: %t%exeext

import algorithms.hash

fun main() -> Int:
  if compute_hash_of(1) == compute_hash_of(2):
    return 1
  return 0
