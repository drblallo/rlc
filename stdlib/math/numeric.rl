# Copyright 2024 Massimo Fioravanti
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Functions on numbers.

# The larger of two numbers.
fun max(Int a, Int b) -> Int:
  if a > b:
    return a
  return b

fun max(Float a, Float b) -> Float:
  if a > b:
    return a
  return b

# The smaller of two numbers.
fun min(Int a, Int b) -> Int:
  if b > a:
    return a
  return b

fun min(Float a, Float b) -> Float:
  if b > a:
    return a
  return b

# The square root of a number.
ext fun sqrt(Float f) -> Float

# The absolute value of a number.
fun abs(Int a) -> Int:
  if 0 > a:
    return -a
  return a

fun abs(Float a) -> Float:
  if 0.0 > a:
    return -a
  return a

# Whether `value` is less than `distance` away from `target`.
fun near(Float value, Float target, Float distance) -> Bool:
  return target + distance > value and target - distance < value

