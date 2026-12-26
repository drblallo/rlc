import collections.vector
import string

trait<T> Comparable:
    fun custom_equal(T lhs, T rhs) -> Bool

fun custom_equal(Int lhs, Int rhs) -> Bool:
    return lhs == rhs

fun custom_equal(Bool lhs, Bool rhs) -> Bool:
    return lhs == rhs

fun custom_equal(Byte lhs, Byte rhs) -> Bool:
    return lhs == rhs

fun custom_equal(Float lhs, Float rhs) -> Bool:
    return lhs == rhs

fun custom_equal(StringLiteral lhs, StringLiteral rhs) -> Bool:
    return s(lhs) == rhs

fun<T, Int X> custom_equal(T[X] lhs, T[X] rhs) -> Bool:
    let counter = 0
    while counter < X:
        if !equal(lhs[counter], rhs[counter]):
            return false
        counter = counter + 1
    return true

fun<T> custom_equal(Vector<T> lhs, Vector<T> rhs) -> Bool:
    if lhs.size() != rhs.size():
        return false
    let counter = 0
    while counter < lhs.size():
        if !equal(lhs.get(counter), rhs.get(counter)):
            return false
        counter = counter + 1
    return true

# Whether two values are the same, comparing their fields, or using
# custom_equal for the types that implement Comparable. Two alternatives are
# the same if they hold the same type and the same value.
fun<T> equal(T lhs, T rhs) -> Bool:
    if lhs is Comparable:
        return custom_equal(lhs, rhs)
    else if lhs is Alternative:
        for field of lhs:
            using Type = type(field)
            if lhs is Type:
                if rhs is Type:
                    return equal(lhs, rhs)
                return false
        return false
    else:
        for left, right of lhs, rhs:
            using Type = type(left)
            if right is Type:
                if !equal(left, right):
                    return false
        return true
