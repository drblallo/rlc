# RUN: rlc %s -o %t -i %stdlib --sanitize
# RUN: %t%exeext

# Removed elements are destroyed and not copied, and leave a default value.

import collections.vector
import string

cls Counted:
  Int value
  OwningPtr<Int> copies

  fun assign(Counted other):
    self.value = other.value
    self.copies = other.copies
    if self.value != 0:
      self.copies[0] = self.copies[0] + 1

fun main() -> Int:
  let copies = __builtin_malloc_do_not_use<Int>(1)
  copies[0] = 0
  let element : Counted
  element.value = 1
  element.copies = copies
  let counted : Vector<Counted>
  counted.resize(10)
  let i = 0
  while i != 10:
    counted.set(i, element)
    i = i + 1
  copies[0] = 0
  counted.erase(9)
  counted.resize(5)
  counted.clear()
  let made = copies[0]
  let left = counted.size()
  __builtin_free_do_not_use(copies)
  if made != 0 or left != 0:
    return 1

  let names : Vector<String>
  names.append("a"s)
  names.append("b"s)
  names.append("c"s)
  names.erase(0)
  if names.size() != 2 or names.get(0) != "b" or names.get(1) != "c":
    return 2
  names.resize(1)
  names.resize(3)
  if names.get(0) != "b" or names.get(1) != "" or names.get(2) != "":
    return 3
  names.clear()
  names.append("d"s)
  if names.size() != 1 or names.back() != "d":
    return 4

  let few : BoundedVector<Int, 2>
  if !few.append(1) or !few.append(2) or few.append(3) or few.size() != 2:
    return 5
  return 0
