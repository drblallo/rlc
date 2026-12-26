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

# How values are written as bytes and read back. States are saved, and actions
# sent, this way.

import collections.vector
import enum_utils
import string

# A type that chooses how it is written as bytes. The others are written
# through their fields.
trait<T> ByteVectorSerializable:
    fun append_to_vector(T to_add, Vector<Byte> output)

# Appends the eight bytes of the number.
fun append_to_vector(Int to_add, Vector<Byte> output):
    let array = __builtin_to_array(to_add)  
    let counter = 0
    while counter < 8:
        output.append(array[counter])
        counter = counter + 1 

# Appends the eight bytes of the number.
fun append_to_vector(Float to_add, Vector<Byte> output):
    let array = __builtin_to_array(to_add)  
    let counter = 0
    while counter < 8:
        output.append(array[counter])
        counter = counter + 1 

# Appends one byte.
fun append_to_vector(Bool to_add, Vector<Byte> output):
    let array = __builtin_to_array(to_add)  
    output.append(array[0])

# Appends one byte.
fun append_to_vector(Byte to_add, Vector<Byte> output):
    output.append(to_add)

# Appends the position of the member, as an Int.
fun<Enum T> append_to_vector(T to_add, Vector<Byte> output):
    let value = to_add.as_int()
    let array = __builtin_to_array(value)  
    let counter = 0
    while counter < 8:
        output.append(array[counter])
        counter = counter + 1 

# Appends the number of elements, as an Int, and then the elements.
fun<T> append_to_vector(Vector<T> to_add, Vector<Byte> output):
    append_to_vector(to_add.size(), output)
    let counter = 0
    while counter < to_add.size():
        _to_vector_impl(to_add.get(counter), output)
        counter = counter + 1 

# Appends the elements.
fun<T, Int X> append_to_vector(T[X] to_add, Vector<Byte> output):
    let counter = 0
    while counter < X:
        _to_vector_impl(to_add[counter], output)
        counter = counter + 1

fun<T> _to_vector_impl(T to_add, Vector<Byte> output):
    if to_add is ByteVectorSerializable:
        to_add.append_to_vector(output)
    else if to_add is Alternative:
        let counter = 0
        for field of to_add:
            using Type = type(field)
            if to_add is Type:
                _to_vector_impl(counter, output)
                _to_vector_impl(to_add, output)
            counter = counter + 1
    else:
        for field of to_add:
            _to_vector_impl(field, output)

# Appends to `out` what `as_byte_vector` returns.
fun<T> append_to_byte_vector(T to_convert, Vector<Byte> out):
    _to_vector_impl(to_convert, out)

# Returns a value of any type as bytes, which `from_byte_vector` can read.
fun<T> as_byte_vector(T to_convert) -> Vector<Byte>:
    let vec : Vector<Byte>
    _to_vector_impl(to_convert, vec)
    return vec

# A type that chooses how it is read from bytes. One that implements
# `ByteVectorSerializable` must implement it too, to be read back.
#
# `parse_from_vector` reads from the byte at `index` on and moves `index`
# after what it read. It returns false if that is not possible.
trait<T> ByteVectorParsable:
    fun parse_from_vector(T result, Vector<Byte> input, Int index) -> Bool

# The remainder of `value` divided by `size`, which is never negative.
fun wrapped(Int value, Int size) -> Int:
    return ((value % size) + size) % size

# Reads eight bytes.
fun parse_from_vector(Int result, Vector<Byte> input, Int index) -> Bool:
    if index + 8 > input.size():
        return false
    let to_parse : Byte[8]
    let counter = 0
    while counter < 8:
        to_parse[counter] = input.get(index)
        index = index + 1   
        counter = counter + 1 
    result = __builtin_from_array<Int>(to_parse)    
    return true

# Reads eight bytes.
fun parse_from_vector(Float result, Vector<Byte> input, Int index) -> Bool:
    if input.size() < index + 8:
        return false
    let to_parse : Byte[8]
    let counter = 0
    while counter < 8:
        to_parse[counter] = input.get(index)
        index = index + 1   
        counter = counter + 1 
    result = __builtin_from_array<Float>(to_parse)  
    return true

# Reads one byte.
fun parse_from_vector(Bool result, Vector<Byte> input, Int index) -> Bool:
    if input.size() <= index:
        return false
    let to_parse : Byte[1]
    to_parse[0] = input.get(index)
    index = index + 1   
    result = __builtin_from_array<Bool>(to_parse)   
    return true

# Reads one byte.
fun parse_from_vector(Byte result, Vector<Byte> input, Int index) -> Bool:
    if input.size() <= index:
        return false
    result = input.get(index)
    index = index + 1
    return true

# Reads the elements, in place of those that the vector has.
fun<T> parse_from_vector(Vector<T> output, Vector<Byte> input, Int index) -> Bool:
    let size : Int
    if !parse_from_vector(size, input, index):
        return false
    # a game that was started already has elements
    output.clear()
    let counter = 0
    while counter < size:
        let raw : T
        if !_from_vector_impl(raw, input, index):
            return false
        output.append(raw)
        counter = counter + 1 
    return true

# Reads the elements. Fails if there are more than `max_size`.
fun<T, Int max_size> parse_from_vector(BoundedVector<T, max_size> output, Vector<Byte> input, Int index) -> Bool:
    let elements : Vector<T>
    if !parse_from_vector(elements, input, index):
        return false
    if elements.size() > max_size:
        return false
    output.clear()
    for element in elements:
        output.append(element)
    return true

# Reads a string. Fails if the null terminator is missing.
fun parse_from_vector(String output, Vector<Byte> input, Int index) -> Bool:
    let characters : Vector<Byte>
    if !parse_from_vector(characters, input, index):
        return false
    if characters.empty():
        return false
    if characters.back() != '\0':
        return false
    characters.pop()
    output = ""s
    for character in characters:
        output.append(character)
    return true

# Reads a member of an enum. Any number gives one.
fun<Enum X> parse_from_vector(X to_add, Vector<Byte> input, Int index) -> Bool:
    let value = 0
    let success = _from_vector_impl(value, input, index)
    if success:
        value = wrapped(value, to_add.max() + 1)
    to_add.from_int(value)
    
    return success

# Reads as many elements as the array has.
fun<T, Int X> parse_from_vector(T[X] to_add, Vector<Byte> input, Int index) -> Bool:
    let counter = 0
    while counter < X:
        if !_from_vector_impl(to_add[counter], input, index):
            return false
        counter = counter + 1
    return true

fun<T> _from_vector_impl(T to_add, Vector<Byte> input, Int index) -> Bool:
    if to_add is ByteVectorParsable:
        return to_add.parse_from_vector(input, index)
    else if to_add is Alternative:
        let counter = 0
        if !_from_vector_impl(counter, input, index):
            return false
        for field of to_add:
            if counter == 0:
                using Type = type(field)
                let to_parse : Type
                if !_from_vector_impl(to_parse, input, index):
                    return false
                to_add = to_parse
                return true
            counter = counter - 1
        return false
    else:
        for field of to_add:
            if !_from_vector_impl(field, input, index):
                return false
        return true

# Reads `result` from the bytes that `as_byte_vector` returns. Returns false
# if that is not possible.
fun<T> from_byte_vector(T result, Vector<Byte> input) -> Bool:
    return _from_vector_impl(result, input, 0)

# The same, from the byte at `read_bytes` on. `read_bytes` is moved after what
# is read.
fun<T> from_byte_vector(T result, Vector<Byte> input, Int read_bytes) -> Bool:
    return _from_vector_impl(result, input, read_bytes)
