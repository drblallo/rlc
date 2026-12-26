# RUN: rlc %s -o %t -i %stdlib
# RUN: %t%exeext

import algorithms.equal
import serialization.to_hash
import serialization.key_equal
import collections.vector
import string

cls Give:
  Int n

cls Take:
  Int n

cls Named:
  String name
  Int[2] numbers

fun main() -> Int:
  let first : Named
  let second : Named
  first.name = "abc"s
  second.name = "xyz"s
  if equal(first, second):
    return 1
  second.name = "abc"s
  if !equal(first, second):
    return 2
  second.numbers[1] = 1
  if equal(first, second):
    return 3

  # the memory they reserve does not matter
  let numbers = to_vector([1, 2])
  numbers.append(3)
  numbers.pop()
  if !equal(numbers, to_vector([1, 2])) or equal(numbers, to_vector([1, 3])):
    return 4

  let give : Give
  let take : Take
  let one : Give | Take
  let two : Give | Take
  one = give
  two = take
  if equal(one, two):
    return 5
  two = give
  if !equal(one, two):
    return 6
  give.n = 1
  two = give
  if equal(one, two):
    return 7
  return 0
