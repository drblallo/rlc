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

# Integers with bounds. Actions take them as arguments, because all of their
# values can be enumerated, and states hold them, because they have a place in
# the observation of machine learning.
#
#     act move(BInt<0, 3> x, BInt<0, 3> y)

import serialization.to_byte_vector
import string 

# An integer from `min` (inclusive) to `max` (exclusive). For example,
# `BInt<0, 3>` enumerates 0, 1 and 2. The default observation encodes these
# choices as a one-hot vector.
cls<Int min, Int max> BInt:
    Int value

    # The value starts from `min`.
    fun init():
        self.value = min

    # `==`, `!=`, `<`, `<=`, `>` and `>=`, with a number or with another value
    # of the same type.
    fun equal(Int other) -> Bool:
        return self.value == other

    fun equal(BInt<min, max> other) -> Bool:
        return self.value == other.value

    # `==`, `!=`, `<`, `<=`, `>` and `>=`, with a number or with another value
    # of the same type.
    fun not_equal(Int other) -> Bool:
        return self.value != other

    fun not_equal(BInt<min, max> other) -> Bool:
        return self.value != other.value

    # `==`, `!=`, `<`, `<=`, `>` and `>=`, with a number or with another value
    # of the same type.
    fun less(BInt<min, max> other) -> Bool:
        return self.value < other.value

    fun less(Int other) -> Bool:
        return self.value < other

    # `==`, `!=`, `<`, `<=`, `>` and `>=`, with a number or with another value
    # of the same type.
    fun greater(BInt<min, max> other) -> Bool:
        return self.value > other.value

    fun greater(Int other) -> Bool:
        return self.value > other

    # `==`, `!=`, `<`, `<=`, `>` and `>=`, with a number or with another value
    # of the same type.
    fun greater_equal(BInt<min, max> other) -> Bool:
        return self.value >= other.value

    fun greater_equal(Int other) -> Bool:
        return self.value >= other

    # `==`, `!=`, `<`, `<=`, `>` and `>=`, with a number or with another value
    # of the same type.
    fun less_equal(BInt<min, max> other) -> Bool:
        return self.value <= other.value

    fun less_equal(Int other) -> Bool:
        return self.value <= other

    # Takes the value of `other`, or the closest one that is in the bounds.
    fun assign(Int other):
        self.value = other
        if self.value >= max:
            self.value = max - 1 
        if self.value < min:
            self.value = min 

    # `+`, `-`, `*` and `%`. A result out of the bounds becomes the closest
    # one that is not.
    fun add(Int val) -> BInt<min, max>:
        let other : BInt<min, max>
        other.value = val
        return self + other

    fun add(BInt<min, max> other) -> BInt<min, max>:
        let to_return : BInt<min, max>
        to_return.value = self.value + other.value
        if to_return.value >= max:
            to_return.value = max - 1
        if to_return.value < min:
            to_return.value = min
        return to_return

    # `+`, `-`, `*` and `%`. A result out of the bounds becomes the closest
    # one that is not.
    fun mul(BInt<min, max> other) -> BInt<min, max>:
        let to_return : BInt<min, max>
        to_return.value = self.value * other.value
        if to_return.value >= max:
            to_return.value = max - 1
        if to_return.value < min:
            to_return.value = min
        return to_return

    fun mul(Int val) -> BInt<min, max>:
        let other : BInt<min, max>
        other.value = val
        return self * other

    # `+`, `-`, `*` and `%`. A result out of the bounds becomes the closest
    # one that is not.
    fun reminder(Int val) -> BInt<min, max>:
        let to_return : BInt<min, max>
        let value = self.value % val
        to_return = value
        return to_return 

    fun reminder(BInt<min, max> val) -> BInt<min, max>:
        let to_return : BInt<min, max>
        let value = self.value % val.value
        to_return = value
        return to_return 

    # `+`, `-`, `*` and `%`. A result out of the bounds becomes the closest
    # one that is not.
    fun sub(BInt<min, max> other) -> BInt<min, max>:
        let to_return : BInt<min, max>
        to_return.value = self.value - other.value
        if to_return.value >= max:
            to_return.value = max - 1
        if to_return.value < min:
            to_return.value = min
        return to_return

    fun sub(Int val) -> BInt<min, max>:
        let other : BInt<min, max>
        other.value = val
        return self - other


# The larger of two values.
fun<Int min, Int max> max(BInt<min, max> l, BInt<min, max> r) -> BInt<min, max>:
  if l < r:
    return r
  return l


# The smaller of two values.
fun<Int min, Int max> min(BInt<min, max> l, BInt<min, max> r) -> BInt<min, max>:
  if r < l:
    return r
  return l

# Writes the distance from `min`, in one byte if there are fewer than 256
# values and in eight otherwise.
fun<Int min, Int max> append_to_vector(BInt<min, max> to_add, Vector<Byte> output):
    if max - min < 256:
        let to_append = byte(to_add.value - min - 128)
        append_to_vector(to_append, output)
    else:
        let to_append = to_add.value - min
        append_to_vector(to_append, output)

# Reads what `append_to_vector` writes. Any bytes give a value in the bounds,
# so the only failure is that there are too few of them.
fun<Int min, Int max> parse_from_vector(BInt<min, max> to_add, Vector<Byte> output, Int index) -> Bool:
    if max - min < 256:
        let value : Byte 
        if !parse_from_vector(value, output, index):
            return false
        let value_casted = int(value) + 128
        to_add.value = wrapped(value_casted, max - min) + min
        return true
    else:
        let value : Int
        if !parse_from_vector(value, output, index):
            return false
        to_add.value = wrapped(value, max - min) + min
        return true

# Writes the value as an Int.
fun<Int min, Int max> append_to_string(BInt<min, max> to_add, String output):
    append_to_string(to_add.value, output)

# Reads an Int. Fails if it is out of the bounds.
fun<Int min, Int max> parse_string(BInt<min, max> to_add, String input, Int index) -> Bool:
    if !parse_string(to_add.value, input, index):
        return false
    if to_add.value < min or to_add.value >= max:
        return false
    return true

# Appends every value, from `min` to `max - 1`.
fun<Int min, Int max> enumerate(BInt<min, max> to_add, Vector<BInt<min, max>> output):
    let counter = min
    while counter < max:
        let x : BInt<min, max>
        x.value = counter
        output.append(x)
        counter = counter + 1

fun<Int min, Int max> tensorable_warning(BInt<min, max> x, String out):
    return

# An integer from `min` (inclusive) to `max` (exclusive), as `BInt`, that is
# observed as a single number instead of a one-hot vector: `(value - min -
# (max - min) / 2) / (max - min)`, which is -0.5 for `min` and less than 0.5
# for all the others.
#
# Use it for quantities, where close numbers mean similar things, and when all
# of the values are about as frequent, as health points or a distance. Use
# `BInt` for choices.
cls<Int min, Int max> LinearlyDistributedInt:
    Int value

    # The value starts from `min`.
    fun init():
        self.value = min

    # `==`, `!=`, `<`, `<=`, `>` and `>=`, with a number or with another value
    # of the same type.
    fun equal(Int other) -> Bool:
        return self.value == other

    fun equal(LinearlyDistributedInt<min, max> other) -> Bool:
        return self.value == other.value

    # `==`, `!=`, `<`, `<=`, `>` and `>=`, with a number or with another value
    # of the same type.
    fun not_equal(Int other) -> Bool:
        return self.value != other

    fun not_equal(LinearlyDistributedInt<min, max> other) -> Bool:
        return self.value != other.value

    # `==`, `!=`, `<`, `<=`, `>` and `>=`, with a number or with another value
    # of the same type.
    fun less(LinearlyDistributedInt<min, max> other) -> Bool:
        return self.value < other.value

    fun less(Int other) -> Bool:
        return self.value < other

    # `==`, `!=`, `<`, `<=`, `>` and `>=`, with a number or with another value
    # of the same type.
    fun greater(LinearlyDistributedInt<min, max> other) -> Bool:
        return self.value > other.value

    fun greater(Int other) -> Bool:
        return self.value > other

    # `==`, `!=`, `<`, `<=`, `>` and `>=`, with a number or with another value
    # of the same type.
    fun greater_equal(LinearlyDistributedInt<min, max> other) -> Bool:
        return self.value >= other.value

    fun greater_equal(Int other) -> Bool:
        return self.value >= other

    # `==`, `!=`, `<`, `<=`, `>` and `>=`, with a number or with another value
    # of the same type.
    fun less_equal(LinearlyDistributedInt<min, max> other) -> Bool:
        return self.value <= other.value

    fun less_equal(Int other) -> Bool:
        return self.value <= other

    # Takes the value of `other`, or the closest one that is in the bounds.
    fun assign(Int other):
        self.value = other
        if self.value >= max:
            self.value = max - 1 
        if self.value < min:
            self.value = min 

    # `+`, `-`, `*` and `%`. A result out of the bounds becomes the closest
    # one that is not.
    fun add(Int val) -> LinearlyDistributedInt<min, max>:
        let other : LinearlyDistributedInt<min, max>
        other.value = val
        return self + other

    fun add(LinearlyDistributedInt<min, max> other) -> LinearlyDistributedInt<min, max>:
        let to_return : LinearlyDistributedInt<min, max>
        to_return.value = self.value + other.value
        if to_return.value >= max:
            to_return.value = max - 1
        if to_return.value < min:
            to_return.value = min
        return to_return

    # `+`, `-`, `*` and `%`. A result out of the bounds becomes the closest
    # one that is not.
    fun mul(LinearlyDistributedInt<min, max> other) -> LinearlyDistributedInt<min, max>:
        let to_return : LinearlyDistributedInt<min, max>
        to_return.value = self.value * other.value
        if to_return.value >= max:
            to_return.value = max - 1
        if to_return.value < min:
            to_return.value = min
        return to_return

    fun mul(Int val) -> LinearlyDistributedInt<min, max>:
        let other : LinearlyDistributedInt<min, max>
        other.value = val
        return self * other

    # `+`, `-`, `*` and `%`. A result out of the bounds becomes the closest
    # one that is not.
    fun reminder(Int val) -> LinearlyDistributedInt<min, max>:
        let to_return : LinearlyDistributedInt<min, max>
        let value = self.value % val
        to_return = value
        return to_return 

    fun reminder(LinearlyDistributedInt<min, max> val) -> LinearlyDistributedInt<min, max>:
        let to_return : LinearlyDistributedInt<min, max>
        let value = self.value % val.value
        to_return = value
        return to_return 

    # `+`, `-`, `*` and `%`. A result out of the bounds becomes the closest
    # one that is not.
    fun sub(LinearlyDistributedInt<min, max> other) -> LinearlyDistributedInt<min, max>:
        let to_return : LinearlyDistributedInt<min, max>
        to_return.value = self.value - other.value
        if to_return.value >= max:
            to_return.value = max - 1
        if to_return.value < min:
            to_return.value = min
        return to_return

    fun sub(Int val) -> LinearlyDistributedInt<min, max>:
        let other : LinearlyDistributedInt<min, max>
        other.value = val
        return self - other


# The larger of two values.
fun<Int min, Int max> max(LinearlyDistributedInt<min, max> l, LinearlyDistributedInt<min, max> r) -> LinearlyDistributedInt<min, max>:
  if l < r:
    return r
  return l


# The smaller of two values.
fun<Int min, Int max> min(LinearlyDistributedInt<min, max> l, LinearlyDistributedInt<min, max> r) -> LinearlyDistributedInt<min, max>:
  if r < l:
    return r
  return l

# Writes the distance from `min`, in one byte if there are fewer than 256
# values and in eight otherwise.
fun<Int min, Int max> append_to_vector(LinearlyDistributedInt<min, max> to_add, Vector<Byte> output):
    if max - min < 256:
        let to_append = byte(to_add.value - min - 128)
        append_to_vector(to_append, output)
    else:
        let to_append = to_add.value - min
        append_to_vector(to_append, output)

# Reads what `append_to_vector` writes. Any bytes give a value in the bounds,
# so the only failure is that there are too few of them.
fun<Int min, Int max> parse_from_vector(LinearlyDistributedInt<min, max> to_add, Vector<Byte> output, Int index) -> Bool:
    if max - min < 256:
        let value : Byte 
        if !parse_from_vector(value, output, index):
            return false
        let value_casted = int(value) + 128
        to_add.value = wrapped(value_casted, max - min) + min
        return true
    else:
        let value : Int
        if !parse_from_vector(value, output, index):
            return false
        to_add.value = wrapped(value, max - min) + min
        return true

# Writes the value as an Int.
fun<Int min, Int max> append_to_string(LinearlyDistributedInt<min, max> to_add, String output):
    append_to_string(to_add.value, output)

# Reads an Int. Fails if it is out of the bounds.
fun<Int min, Int max> parse_string(LinearlyDistributedInt<min, max> to_add, String input, Int index) -> Bool:
    if !parse_string(to_add.value, input, index):
        return false
    if to_add.value < min or to_add.value >= max:
        return false
    return true

# Appends every value, from `min` to `max - 1`.
fun<Int min, Int max> enumerate(LinearlyDistributedInt<min, max> to_add, Vector<LinearlyDistributedInt<min, max>> output):
    let counter = min
    while counter < max:
        let x : LinearlyDistributedInt<min, max>
        x.value = counter
        output.append(x)
        counter = counter + 1

fun<Int min, Int max> tensorable_warning(LinearlyDistributedInt<min, max> x, String out):
    return
