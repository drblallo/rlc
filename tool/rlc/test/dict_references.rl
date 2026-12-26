# RUN: rlc %s -o %t -i %stdlib --sanitize
# RUN: %t%exeext

# Random changes to a dictionary, compared with an array, and values that are
# read from the dictionary that is changed.

import collections.dictionary
import string

fun name(Int i) -> String:
  return "a rather long name for the value "s + to_string(i)

fun main() -> Int:
  let dict : Dict<Int, String>
  let known : Int[64]
  let count = 0
  let random = 12345
  let step = 0
  while step != 4000:
    random = (random * 1103515245 + 12345) & 2147483647
    let key = (random / 7) % 64
    if (random / 1024) % 3 == 0:
      if dict.remove(key) != (known[key] != 0):
        return 1
      if known[key] != 0:
        count = count - 1
      known[key] = 0
    else:
      if known[key] == 0:
        count = count + 1
      known[key] = step + 1
      dict.insert(key, name(step + 1))
    if dict.size() != count:
      return 2
    step = step + 1
  let key = 0
  while key != 64:
    if dict.contains(key) != (known[key] != 0):
      return 3
    if known[key] != 0 and dict.get(key) != name(known[key]):
      return 4
    key = key + 1

  # get returns a reference
  let lists : Dict<Int, Vector<Int>>
  let empty : Vector<Int>
  lists.insert(1, empty)
  lists.get(1).append(5)
  if lists.get(1).size() != 1:
    return 5

  # the value moves while the table grows and the entries make room
  let copies : Dict<Int, String>
  copies.insert(0, name(0))
  let i = 1
  while i != 200:
    copies.insert(i, copies.get(i - 1))
    i = i + 1
  while i != 0:
    i = i - 1
    if copies.get(i) != name(0):
      return 6
  copies = copies
  if copies.size() != 200 or copies.get(77) != name(0):
    return 7
  return 0
