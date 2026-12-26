# RUN: rlc %s -o %t -i %stdlib
# RUN: not --crash %t%exeext
# UNSUPPORTED: interpret

enum Kind:
  first
  second

fun main() -> Int:
  let kind = Kind::first
  kind.from_int(1)
  if kind.as_int() != 1:
    # not the crash that is expected
    return 0
  kind.from_int(2)
  return 0
