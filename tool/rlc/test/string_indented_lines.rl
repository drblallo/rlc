# RUN: rlc %s -o %t -i %stdlib --sanitize
# RUN: %t%exeext | FileCheck %s --match-full-lines --strict-whitespace

import string
import serialization.print

cls Named:
  String name
  Int x

fun main() -> Int:
  let named : Named
  named.name = "a, (b) \\ \"c, "s + "d"
  let text = to_string(named).to_indented_lines()
  #      CHECK:{
  # CHECK-NEXT:  name: "a, (b) \\ \"c, d",
  # CHECK-NEXT:  x: 0
  # CHECK-NEXT:}
  print(text)
  let copy : Named
  if !from_string(copy, text) or copy.name != named.name:
    return 1

  # nothing is open
  # CHECK-NEXT:a
  # CHECK-NEXT:)b
  print("a)b"s.to_indented_lines())
  # CHECK-NEXT:(
  # CHECK-NEXT:  c
  # CHECK-NEXT:)
  print_indented("(c)")
  return 0
