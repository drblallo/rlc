# RUN: rlc %s -o %t -i %stdlib
# RUN: %t%exeext

import algorithms.equal
import serialization.to_hash
import collections.dictionary
import collections.vector
import string

cls Give:
  Int n

cls Take:
  Int n

cls Named:
  String name
  Int[2] numbers

# equal to any other
cls Loose:
  Int n

fun custom_equal(Loose lhs, Loose rhs) -> Bool:
  return true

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

  let left : Dict<Int, String>
  let right : Dict<Int, String>
  left.insert(1, "a"s)
  if equal(left, right):
    return 8
  right.insert(1, "b"s)
  if equal(left, right):
    return 9
  right.insert(1, "a"s)
  if !equal(left, right):
    return 10
  # the order of the keys and the size of the table do not matter
  let i = 2
  while i != 20:
    left.insert(i, "x"s)
    i = i + 1
  while i != 2:
    i = i - 1
    right.insert(i, "x"s)
  right.insert(50, "x"s)
  right.remove(50)
  if !equal(left, right):
    return 11
  right.remove(5)
  right.insert(50, "x"s)
  if equal(left, right):
    return 12

  let loose : Loose
  let other : Loose
  other.n = 1
  if !equal(loose, other):
    return 13
  return 0
