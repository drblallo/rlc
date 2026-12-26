# RUN: rlc %s -o %t -i %stdlib
# RUN: %t%exeext

import action
import string

@classes
act play() -> Game:
  frm total = 0
  while true:
    act go(BInt<0, 3> x)
    total = total + x.value

fun main() -> Int:
  let any : AnyGameAction
  if parse_actions(any, "go {x: 1}\n# a\n\n  # b\ngo {x: 2}\n"s).size() != 2:
    return 1
  if parse_actions(any, "# a\n# b\ngo {x: 1}\n# end"s).size() != 1:
    return 2
  if parse_actions(any, "# only a comment"s).size() != 0 or parse_actions(any, ""s).size() != 0:
    return 3
  return 0
