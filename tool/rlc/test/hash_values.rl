# RUN: rlc %s -o %t -i %stdlib --sanitize
# RUN: %t%exeext

import algorithms.hash
import collections.dictionary
import string

cls Named:
  String name
  Vector<Int> numbers
  Float weight

fun main() -> Int:
  # the elements matter and the memory that is reserved does not
  let numbers = to_vector([1, 2])
  let same : Vector<Int>
  same.append(1)
  same.append(2)
  same.append(3)
  same.pop()
  if compute_hash_of(numbers) != compute_hash_of(same):
    return 1
  if compute_hash_of(numbers) == compute_hash_of(to_vector([2, 1])):
    return 2
  if compute_hash_of([1, 2]) == compute_hash_of([1, 3]):
    return 3
  let first : BoundedVector<Int, 3>
  let second : BoundedVector<Int, 3>
  first.append(1)
  second.append(2)
  if compute_hash_of(first) == compute_hash_of(second):
    return 4

  let named : Named
  let other : Named
  named.numbers = numbers
  other.numbers = same
  let dict : Dict<Named, Int>
  dict.insert(named, 1)
  if !dict.contains(other):
    return 5
  other.weight = 0.0000001
  if dict.contains(other):
    return 6

  let zero = 0.0
  if compute_hash_of(zero) != compute_hash_of(zero * -1.0):
    return 7
  if compute_hash_of(0.0000001) == compute_hash_of(0.0000002):
    return 8
  if compute_hash_of(10000000000000.0) == compute_hash_of(20000000000000.0):
    return 9
  return 0
