# RUN: rlc %s -o %t -i %stdlib --sanitize
# RUN: %t%exeext

import collections.dictionary
import serialization.to_byte_vector
import string

cls State:
  Dict<String, Int> points
  Dict<Int, Dict<Int, Bool>> nested
  Int last

fun main() -> Int:
  let state : State
  state.last = 4
  let copy : State
  copy.points.insert("removed"s, 1)
  if !from_string(copy, to_string(state)) or !equal(copy, state):
    return 1

  state.points.insert("one, two"s, 1)
  if to_string(state.points) != "{\"one, two\": 1}":
    return 2
  state.points.insert("b"s, -2)
  let inner : Dict<Int, Bool>
  inner.insert(3, true)
  state.nested.insert(7, inner)
  if !from_string(copy, to_string(state)) or !equal(copy, state):
    return 3
  if !from_string(copy, to_string(state).to_indented_lines()) or !equal(copy, state):
    return 4
  let read : State
  if !from_byte_vector(read, as_byte_vector(state)) or !equal(read, state) or read.points.keys().size() != 2:
    return 5
  let bytes = as_byte_vector(state)
  bytes.resize(20)
  if from_byte_vector(read, bytes):
    return 6
  if from_string(inner, "{1: true"s) or from_string(inner, "1: true}"s) or from_string(inner, "{1 true}"s):
    return 7

  # the hash does not depend on the order nor on the room in the table
  let first : Dict<Int, Int>
  let second : Dict<Int, Int>
  let i = 0
  while i != 20:
    second.insert(19 - i, 19 - i)
    i = i + 1
  while i != 2:
    i = i - 1
    second.remove(i)
  first.insert(0, 0)
  first.insert(1, 1)
  if !equal(first, second) or compute_hash_of(first) != compute_hash_of(second):
    return 8
  let by_dict : Dict<Dict<Int, Int>, Int>
  by_dict.insert(first, 9)
  if !by_dict.contains(second):
    return 9
  second.insert(0, 1)
  if by_dict.contains(second):
    return 10
  return 0
