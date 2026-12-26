# RUN: rlc %s -o %t -i %stdlib
# RUN: %t%exeext

# what to_string writes is read back as the same value

import string

cls Named:
  String name
  Bool flag

fun same(Float value) -> Bool:
  let read : Float
  return from_string(read, to_string(value)) and read == value

fun main() -> Int:
  let texts = ["a\\", "\\\"", "\"quoted\"", "a\\b", "", "\\\\"]
  let i = 0
  while i != 6:
    let written : Named
    written.name = s(texts[i])
    written.flag = true
    let read : Named
    if !from_string(read, to_string(written)):
      return 1
    if read.name != written.name or !read.flag:
      return 2
    i = i + 1

  if !same(0.0000001) or !same(1.0 / 3.0) or !same(0.1) or !same(-2.5):
    return 3
  if to_string(0.5) != "0.500000":
    return 4

  let flag : Bool
  if from_string(flag, "trueish"s):
    return 5

  # an offset does not move when there is nothing to read
  let number : Int
  let offset = 0
  if from_string(number, "abc"s, offset) or offset != 0:
    return 6
  return 0
