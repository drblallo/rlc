# RUN: rlc %s -o %t -i %stdlib
# RUN: %t%exeext

# no bytes can give a value that its type does not allow

import action
import string

enum Fruit:
  apple
  pear
  plum

cls First:
  Bool x

cls Second:
  Int y

cls Third:
  Bool z

fun main() -> Int:
  let bytes = as_byte_vector(-1)
  let fruit : Fruit
  if !from_byte_vector(fruit, bytes) or fruit.as_int() != 2:
    return 1
  let large : BInt<10, 1000>
  if !from_byte_vector(large, bytes) or large.value != 999:
    return 2
  let i = -128
  while i != 128:
    let small : BInt<3, 8>
    if !from_byte_vector(small, as_byte_vector(byte(i))):
      return 3
    if small < 3 or small >= 8:
      return 4
    i = i + 1

  let bounded : BoundedVector<Int, 2>
  if from_byte_vector(bounded, as_byte_vector(to_vector([1, 2, 3]))) or bounded.size() != 0:
    return 5
  if !from_byte_vector(bounded, as_byte_vector(to_vector([1, 2]))) or bounded.get(1) != 2:
    return 6

  let text = "before"s
  let empty : Vector<Byte>
  if from_byte_vector(text, as_byte_vector(empty)) or text != "before":
    return 7
  if !from_byte_vector(text, as_byte_vector("after"s)) or text != "after":
    return 8

  # any first byte chooses a kind of action
  let counts : Int[3]
  i = -128
  while i != 128:
    let kind : First | Second | Third
    let input : Vector<Byte>
    input.append(byte(i))
    append_to_byte_vector(5, input)
    if !parse_action_optimized(kind, input, 0):
      return 9
    if kind is First:
      counts[0] = counts[0] + 1
    if kind is Second:
      if kind.y != 5:
        return 10
      counts[1] = counts[1] + 1
    if kind is Third:
      counts[2] = counts[2] + 1
    i = i + 1
  if counts[0] != 86 or counts[1] != 85 or counts[2] != 85:
    return 11
  return 0
