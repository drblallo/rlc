# The pages that rlc-doc writes from the comments of a module.
#
# RUN: split-file %s %t
# RUN: rlc-doc %t/module.rl --module-name=games.documentation --source-url=https://example.com/a.rl | FileCheck %t/page.txt
# RUN: rlc-doc %t/module.rl --undocumented | FileCheck %t/undocumented.txt

#--- module.rl
# Copyright 2026 Somebody

# What the module is <about>.
#
#     let example = 1

import string
import collections.vector

const LIMIT = 3

# Some cards.
cls<T, Int size> Pile:
  # how many there are
  Int count
  # not shown
  Int _secret

  fun first() -> Int {
    self.count > 0
  }:
    return 0

  fun _hidden():
    return

@classes
act play(frm Int players) -> Game:
  # takes a card
  act take(Int card) { card > 0 }

# Doubles `x`.
fun twice(Int x) -> Int:
  return x * 2

fun twice(Float x) -> Float:
  return x * 2.0

# whether T is an Int
fun is_int(type T) -> Bool:
  return T is Int

# ---- shapes
#
# About shapes.

enum Shape:
  circle
  square

trait<T> Round:
  fun radius(T value) -> Int

using Number = Int | Float

map shape_of:
  Int -> Pile<Int, 3>

#--- page.txt
CHECK-NOT: Copyright
CHECK: # games.documentation
CHECK: What the module is \<about>.
CHECK: ```rlc
CHECK-NEXT: let example = 1
CHECK-NEXT: ```
CHECK: import games.documentation
CHECK: It also imports `string`, `collections.vector`.
CHECK: [Source](https://example.com/a.rl)
CHECK: ## Constants
CHECK: const LIMIT = 3
CHECK: ## Pile
CHECK: cls<T, Int size> Pile:
CHECK-NEXT: # how many there are
CHECK-NEXT: Int count
CHECK-NEXT: ```
CHECK: Some cards.
CHECK: ### Methods of Pile
CHECK: fun first() -> Int {
CHECK-NEXT: self.count > 0
CHECK-NEXT: }
CHECK-NOT: _hidden
CHECK: ## play
CHECK: act play(frm Int players) -> Game:
CHECK-NEXT: # takes a card
CHECK-NEXT: act take(Int card) { card > 0 }
CHECK: ## Functions
CHECK: fun twice(Int x) -> Int
CHECK-NEXT: fun twice(Float x) -> Float
CHECK-NEXT: ```
CHECK: Doubles `x`.
CHECK: fun is_int(type T) -> Bool
CHECK: whether T is an Int
CHECK: ## Shapes
CHECK: About shapes.
CHECK: ### Shape
CHECK: enum Shape:
CHECK-NEXT: circle
CHECK-NEXT: square
CHECK: ### Round
CHECK: trait<T> Round:
CHECK-NEXT: fun radius(T value) -> Int
CHECK: ### Number
CHECK: using Number = Int | Float
CHECK: ### shape_of
CHECK: map shape_of:
CHECK-NEXT: Int -> Pile<Int, 3>

#--- undocumented.txt
CHECK-NOT: the module
CHECK: {{.*}}module.rl:{{[0-9]+}}: Pile: fun first() -> Int { self.count > 0 }
CHECK-NEXT: {{.*}}module.rl:{{[0-9]+}}: act play(frm Int players) -> Game
CHECK-NEXT: {{.*}}module.rl:{{[0-9]+}}: enum Shape
CHECK-NOT: twice
