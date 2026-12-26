# string

```rlc
import string
```

It also imports `collections.vector`, `enum_utils`.

[Source](https://github.com/rl-language/rlc/blob/master/stdlib/string.rl)

## String

```rlc
cls String
```

A sequence of characters terminated by a zero byte. A change to the string
can reallocate its storage and invalidate references to its characters.

### Methods of String

```rlc
fun init()
```

```rlc
fun append(Byte b)
```

append the byte b, interpreted as a ascii
character to the string

```rlc
fun get(Int index) -> ref Byte
```

returns a reference to the character
at the `index` location

```rlc
fun substring_matches(StringLiteral lit, Int pos) -> Bool
```

returns true if the current string contains the
string `lit` starting from the character at `pos`

```rlc
fun size() -> Int
```

returns the size of the string, excluding
the null terminator

```rlc
fun count(Byte b) -> Int
```

returns the number of occurences
a certain character appears in the string

```rlc
fun append(StringLiteral str)
```

appens `str` to the current string

```rlc
fun append(String str)
```

appens `str` to the current string

```rlc
fun append_quoted(String str)
```

```rlc
fun add(String other) -> String
```

returns the concatenation of this
string and `other`, without modifying
this string.

```rlc
fun equal(StringLiteral other) -> Bool
```

returns true if every character of this
string is equal to every character of
the `other` string

```rlc
fun equal(String other) -> Bool
```

returns true if every character of this
string is equal to every character of
the `other` string

```rlc
fun not_equal(String other) -> Bool
fun not_equal(StringLiteral other) -> Bool
```

```rlc
fun drop_back(Int quantity)
```

removes `quantity` characters from the
end of the string
removes the last quantity characters, keeping the null terminator

```rlc
fun back() -> ref Byte
```

returns a reference the last character before
the null terminator of the string

```rlc
fun reverse()
```

reverses inplace the string

```rlc
fun to_indented_lines() -> String
```

returns a string such that every parantesys
in this string generates a new line indented
as many times as the number of
parentesys not yet closed

## StringSerializable

```rlc
trait<T> StringSerializable:
    fun append_to_string(T to_add, String output)
```

Trait that can be implemented by a type to override
the regular conversion to string for that type.

## CustomGetTypeName

```rlc
trait<T> CustomGetTypeName:
    fun get_type_name(T to_add) -> StringLiteral
```

Trait that can be implemented by a type to override
which name is displayed in serialization of alternative
types

## Formattable

```rlc
trait<T> Formattable:
    fun append_formatted(T value, String output)
```

Trait that a type can implement to choose the text that format strings
insert for it. Types that do not implement it are inserted with the text
of append_to_string, as to_string would write them.

## StringParsable

```rlc
trait<T> StringParsable:
    fun parse_string(T result, String buffer, Int index) -> Bool
```

Trait that must be implemented to allow to convert
string into a type when StringSerializable has been
overwritten as well.

## Functions

```rlc
fun s(StringLiteral literal) -> String
```

transforms a string literal into a String
ex: let str = "hey"s.add(" bye")

```rlc
fun append_to_string(StringLiteral x, String output)
```

```rlc
ext fun load_file(String file_name, String out) -> Bool
```

loads the file at path `file_name`, placing its contents
inside `out`. returns false if the file could not be read

```rlc
ext fun append_to_string(Int x, String output)
ext fun append_to_string(Byte x, String output)
ext fun append_to_string(Float x, String output)
fun append_to_string(String x, String output)
fun append_to_string(Bool x, String output)
fun<T, Int X> append_to_string(T[X] to_add, String output)
fun<T> append_to_string(Vector<T> to_add, String output)
fun<T, Int dim> append_to_string(BoundedVector<T, dim> to_add, String output)
fun<Enum T> append_to_string(T to_add, String output)
fun<T> to_string(T to_stringyfi, String output)
```

```rlc
fun<T> to_string(T to_stringyfi) -> String
```

convert a object type into a string

```rlc
fun append_formatted(String value, String output)
fun append_formatted(StringLiteral value, String output)
```

strings are inserted in format strings as they are, without quotes

```rlc
fun<T> insert_formatted(T value, String output)
```

Inserts `value` in `output` the way a format string does.

```rlc
fun drop_trailing_newline(String output)
```

Removes the last character of `output` if it is a newline. Format strings
call it once they are built.

```rlc
fun<T> join(Vector<T> values, StringLiteral separator) -> String
fun<T, Int N> join(T[N] values, StringLiteral separator) -> String
```

Concatenates the elements of `values`, written as format strings insert
them, with `separator` between them.

```rlc
fun is_space(Byte b) -> Bool
ext fun is_alphanumeric(Byte b) -> Bool
fun is_open_paren(Byte b) -> Bool
fun is_close_paren(Byte b) -> Bool
ext fun parse_string(Int result, String buffer, Int index) -> Bool
ext fun parse_string(Byte result, String buffer, Int index) -> Bool
ext fun parse_string(Float result, String buffer, Int index) -> Bool
```

```rlc
fun length(StringLiteral literal) -> Int
```

returns the length of a string literal

```rlc
fun parse_string(String result, String buffer, Int index) -> Bool
fun parse_string(Bool result, String buffer, Int index) -> Bool
fun<T, Int X> parse_string(T[X] result, String buffer, Int index) -> Bool
fun<T> parse_string(Vector<T> result, String buffer, Int index) -> Bool
fun<T, Int x> parse_string(BoundedVector<T, x> result, String buffer, Int index) -> Bool
fun<Enum T> parse_string(T result, String buffer, Int index) -> Bool
fun<T> from_string(T result, String buffer) -> Bool
```

```rlc
fun<T> from_string(T result, String buffer, Int index) -> Bool
```

given a String \*buffer\* and a offset into that string index,
parses buffer starting from \*index\* and uses those information
to set the value of \*result\*.
