# The values that a type of the game can have, as an interface shows them and
# gives them to actions.

import string
import bounded_arg
import enumeration
import enum_utils
import collections.vector

# The numbers that stand for the values of a type: those of a `BInt`, the
# positions of the members of an enum, 0 and 1 for a `Bool`. They go from
# `low` to `high` excluded, and `names` has the names of the values, in order.
# A type that is not `bounded` has too many values, and no names.
cls ValueRange:
    Bool bounded
    Int low
    Int high
    Vector<String> names

# Returns the names of the members of an enum, in order, and none for other
# types.
fun<V> enum_names(V value) -> Vector<String>:
    let names : Vector<String>
    let member : V
    if member is Enum:
        let i = 0
        while i <= member.max():
            member.from_int(i)
            names.append(s(member.as_string_literal()))
            i = i + 1
    return names

# Whether the type is a number that lists its values, as a `BInt`: an
# `Enumerable` class with a single field, `Int value`.
fun<T> is_bounded_number(T value) -> Bool:
    if is_enumeration(T):
        return false
    if is_class(T):
        if value is Enumerable:
            let fields = 0
            let found = false
            for name, field of value:
                fields = fields + 1
                if field is Int:
                    found = s(name) == "value"
            return found and fields == 1
    return false

# Returns the number in a value of a type that `is_bounded_number` accepts.
fun<T> number_in(T value) -> Int:
    for name, field of value:
        if field is Int:
            return field
    return 0

# Returns the values that a type can have. Without `Enumerable` it has no
# range.
fun<T> value_range(T value) -> ValueRange:
    let range : ValueRange
    if value is Bool:
        range.names.append("no"s)
        range.names.append("yes"s)
        range.high = 2
    if is_enumeration(T):
        range.names = enum_names(value)
        range.high = range.names.size()
    if is_class(T):
        if value is Enumerable:
            if is_bounded_number(value):
                let values : Vector<T>
                enumerate(value, values)
                let i = 0
                while i < values.size():
                    range.names.append(to_string(number_in(values.get(i))))
                    i = i + 1
                if values.size() != 0:
                    range.low = number_in(values.get(0))
                    range.high = number_in(values.back()) + 1
    range.bounded = range.high > range.low
    return range

# Returns the names of the fields of `element` that are numbers, as `Int` and
# `BInt`.
fun<T> number_fields(T element) -> Vector<String>:
    let fields : Vector<String>
    if is_class(T):
        for name, field of element:
            if field is Int:
                fields.append(s(name))
            else if is_bounded_number(field):
                fields.append(s(name))
    return fields

# Whether `value` has the fields `x` and `y`, which are numbers.
fun<T> is_pixel(T value) -> Bool:
    let coordinates = 0
    for field in number_fields(value):
        if field == "x"s or field == "y"s:
            coordinates = coordinates + 1
    return coordinates == 2

# Whether a value has a field with a name.
fun<R> has_field(R value, StringLiteral wanted) -> Bool:
    for name, f of value:
        if s(name) == s(wanted):
            return true
    return false

# Whether a field is the one where the frame of an action keeps where it
# resumes, which is not shown.
fun is_internal(StringLiteral name) -> Bool:
    return s(name) == "resume_index"
