## Copyright 2025 Massimo Fioravanti
##
## Licensed under the Apache License, Version 2.0 (the "License");
## you may not use this file except in compliance with the License.
## You may obtain a copy of the License at
##
##    http://www.apache.org/licenses/LICENSE-2.0
##
## Unless required by applicable law or agreed to in writing, software
## distributed under the License is distributed on an "AS IS" BASIS,
## WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
## See the License for the specific language governing permissions and
## limitations under the License.

# Loops over numbers.

# The numbers from 0 to a size, as `range` returns them for a loop.
cls Range:
    Int _size 

    # Returns `i`.
    fun get(Int i) -> Int:
        return i

    # How many numbers there are.
    fun size() -> Int:
        return self._size

    # Changes how many numbers there are, which are none if `new_size` is
    # negative.
    fun set_size(Int new_size):
        self._size = new_size
        if new_size < 0:
            self._size = 0

# The numbers from 0 to `size - 1`, to loop over them. There are none if
# `size` is negative.
#
#     for i in range(3):
#         print(i)
fun range(Int size) -> Range:
    let range : Range
    range.set_size(size)
    return range
