# RUN: rlc %s -o %t -i %stdlib --sanitize
# RUN: %t%exeext

import collections.dictionary
import collections.vector
import string

cls Holder:
  Dict<Int, String> names

fun main() -> Int:
  let first : Holder
  let i = 0
  while i != 20:
    first.names.insert(i, "name"s)
    i = i + 1

  let second = first
  second.names.insert(1, "other"s)
  second.names.remove(2)
  if first.names.get(1) != "name" or second.names.get(1) != "other":
    return 1
  if first.names.size() != 20 or second.names.size() != 19:
    return 2

  first = first
  if first.names.size() != 20 or first.names.get(19) != "name":
    return 3

  let holders : Vector<Holder>
  while holders.size() != 5:
    holders.append(first)
  holders.get(0).names.clear()
  if holders.get(4).names.size() != 20:
    return 4
  return 0
