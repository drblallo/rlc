#
#Copyright 2024 Massimo Fioravanti
#
#Licensed under the Apache License, Version 2.0 (the "License");
#you may not use this file except in compliance with the License.
#You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
#Unless required by applicable law or agreed to in writing, software
#distributed under the License is distributed on an "AS IS" BASIS,
#WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#See the License for the specific language governing permissions and
#limitations under the License.
#

# What is needed to play a game from the outside: listing its actions, telling
# which are legal, applying them, reading them from texts and bytes, and
# showing the state to machine learning.
#
# An action marked with `@classes` has a type for each of its actions, and an
# alternative of all of them, as `AnyGameAction` for a game named `Game`. The
# functions of this module take that alternative to know what to read or list.
#
#     let any : AnyGameAction
#     let choices = enumerate(any)
#     let legal = make_valid_actions_vector(choices, game)
#     get_valid_actions(legal, choices, game)

import collections.vector
import serialization.to_byte_vector
import serialization.print
import bounded_arg
import math.numeric
import algorithms.equal
import enum_utils

# An action that can be applied to a game of type `FrameType`. `@classes`
# makes one for each action of a game, as `GameMove`, and `AnyGameAction`,
# which holds any of them. `can apply(action, game)` tells whether the game
# allows it.
trait<FrameType, ActionType> ApplicableTo:
  fun apply(ActionType action, FrameType frame)

# Applies the actions one after the other, and stops at the first that the
# game does not allow. Returns whether all of them were applied.
fun<FrameType, ActionType> apply(Vector<ActionType> action, FrameType frame) -> Bool:
  for current in action:
    if current is ApplicableTo<FrameType>:
      if !can apply(current, frame):
        return false
      apply(current, frame)

  return true

# Reads actions from `input`, from the byte at `read_bytes` on, and applies to
# `state` those that it allows. The others are skipped. `variant` tells the
# type of the actions, as `AnyGameAction`, and holds the last one that was
# read.
fun<FrameType, AllActionsVariant> parse_and_execute(FrameType state, AllActionsVariant variant, Vector<Byte> input, Int read_bytes):
  while read_bytes + 8 <= input.size():
    if from_byte_vector(variant, input, read_bytes):
      if variant is ApplicableTo<FrameType>:
        if can apply(variant, state):
          apply(variant, state)

# Returns the actions written in `input` from the byte at `read_bytes` on.
# `variant` tells their type, as `AnyGameAction`.
fun<AllActionsVariant> parse_actions(AllActionsVariant variant, Vector<Byte> input, Int read_bytes) -> Vector<AllActionsVariant>:
  let to_return : Vector<AllActionsVariant>
  # an action without arguments is only the 8 bytes that say which one it is
  while read_bytes + 8 <= input.size():
    if from_byte_vector(variant, input, read_bytes):
      to_return.append(variant)

  return to_return

# Moves `current` after the spaces and the lines that start with `#`.
fun _consume_comments(String input, Int current):
  while current < input.size():
    if input[current] == '#':
      while current < input.size() and input[current] != '\n':
        current = current + 1
    else if is_space(input[current]):
      current = current + 1
    else:
      return

# Returns the actions written in a text, as `print` writes them, up to the
# first that cannot be read. Lines that start with `#` can come before each of
# them.
fun<AllActionsVariant> parse_actions(AllActionsVariant variant, String input) -> Vector<AllActionsVariant>:
  let to_return : Vector<AllActionsVariant>
  let counter = 0
  _consume_comments(input, counter)
  while from_string(variant, input, counter):
    _consume_comments(input, counter)
    to_return.append(variant)
  return to_return

# Parses an action whose kind takes a single byte. The kind is the remainder of
# that byte divided by the number of kinds, so that every byte is valid.
fun<AllActionsVariant> parse_action_optimized(AllActionsVariant variant, Vector<Byte> input, Int read_bytes) -> Bool:
  let num_actions = 0
  for field of variant:
    num_actions = num_actions + 1

  let kind : Byte
  if !from_byte_vector(kind, input, read_bytes):
    return false

  let counter = (int(kind) & 255) % num_actions

  for field of variant:
    if counter == 0:
      using Type = type(field)
      let to_parse : Type
      if !from_byte_vector(to_parse, input, read_bytes):
        return false
      variant = to_parse
      return true
    counter = counter - 1

  return false

# The same as with `read_bytes`, from the first byte.
fun<AllActionsVariant> parse_actions(AllActionsVariant variant, Vector<Byte> input) -> Vector<AllActionsVariant>:
  return parse_actions(variant, input, 0)

# The same, from the first byte.
fun<FrameType, AllActionsVariant> parse_and_execute(FrameType state, AllActionsVariant variant, Vector<Byte> input):
  parse_and_execute(state, variant, input, 0)

# Returns the vector that `get_valid_actions` writes to, with an element for
# each of `all_actions`.
fun<FrameType, ActionType> make_valid_actions_vector(Vector<ActionType> all_actions, FrameType state) -> Vector<Byte>:
  let valid_actions : Vector<Byte>
  let i = 0
  while i != all_actions.size():
    valid_actions.append(byte(1))
    i = i + 1
  return valid_actions

# How many candidates of the same kind `get_valid_actions` checks together.
const VALID_ACTIONS_CHUNK = 64

# Writes in `valid_actions` a 1 for each of `all_actions` that can be applied
# to `state`, and a 0 for the others.
#
# The candidates of a kind follow each other in what `enumerate` returns, and
# are checked together by a loop that knows their type. What a precondition
# asks of the state alone, such as whether a nested action is the one that
# waits, is then the same in the whole loop, and optimized builds ask it once.
fun<FrameType, ActionType> get_valid_actions(Vector<Byte> valid_actions, Vector<ActionType> all_actions, FrameType state):
  let i = 0
  let kinds : ActionType
  if kinds is Alternative:
    let before = -1
    while i != before:
      before = i
      for kind of kinds:
        using Kind = type(kind)
        let known : Kind
        if known is ApplicableTo<FrameType>:
          while _is_kind(all_actions, i, known):
            i = _check_valid_chunk(valid_actions, all_actions, state, i, known)
  while i != all_actions.size():
    ref action = all_actions[i]
    if action is ApplicableTo<FrameType>:
      if can apply(action, state):
        valid_actions[i] = byte(1)
      else:
        valid_actions[i] = byte(0)
    i = i + 1

fun<ActionType, Kind> _is_kind(Vector<ActionType> all_actions, Int i, Kind kind) -> Bool:
  if i >= all_actions.size():
    return false
  ref action = all_actions[i]
  return action is Kind

# Checks the candidates from the one at first, up to a chunk of them or to the
# next kind, and returns the position after them. The answers are written to a
# local array, which cannot be a part of the state: otherwise the state would
# have to be read again after each of them.
fun<FrameType, ActionType, Kind> _check_valid_chunk(Vector<Byte> valid_actions, Vector<ActionType> all_actions, FrameType state, Int first, Kind kind) -> Int:
  let chunk : Kind[VALID_ACTIONS_CHUNK]
  let legal : Bool[VALID_ACTIONS_CHUNK]
  let count = 0
  while count != VALID_ACTIONS_CHUNK and _is_kind(all_actions, first + count, kind):
    ref action = all_actions[first + count]
    if action is Kind:
      chunk[count] = action
    count = count + 1
  if kind is ApplicableTo<FrameType>:
    let i = 0
    while i != count:
      legal[i] = can apply(chunk[i], state)
      i = i + 1
  let written = 0
  while written != count:
    valid_actions[first + written] = byte(int(legal[written]))
    written = written + 1
  return first + count

# Uses every function that `rlc-learn` needs, so that they are part of the
# program and Python can call them. It is not meant to run.
fun<FrameType, AllActionsVariant> gen_python_methods(FrameType state_var, AllActionsVariant variant):
  let state : FrameType
  let serialized = as_byte_vector(state)
  from_byte_vector(state, serialized)
  let x : AllActionsVariant
  to_string(state)
  to_string(x)
  from_string(x, ""s)
  from_string(state, ""s)
  parse_actions(x, serialized)
  from_byte_vector(x, serialized)
  parse_action_optimized(x, serialized, 0)
  enumerate(x).size()
  equal(variant, variant)
  # the type of each action, which python can build on its own
  for field of variant:
    using ActionType = type(field)
    let action : ActionType
    to_string(action)
    print(action)
  let v : Vector<Float>
  to_observation_tensor(state, 0, v)
  print(variant)
  print(state)
  v.resize(10)
  v.size()
  observation_tensor_size(state)
  let vector : Vector<AllActionsVariant>
  load_action_vector_file("dc"s, vector)
  apply(vector, state)

  let v_byte : Vector<Byte>
  get_valid_actions(v_byte, vector, state)
  make_valid_actions_vector(vector, state)
  emit_observation_tensor_warnings(state)
  print_enumeration_errors(variant)

# Reads the actions written in a file, as `parse_actions` does with a text.
# Returns false if the file cannot be read.
fun<ActionType> load_action_vector_file(String file_name, Vector<ActionType> out) -> Bool:
  let content : String
  if !load_file(file_name, content):
    return false
  let variant : ActionType
  out = parse_actions(variant, content)
  return true

# A type that lists its own values: `enumerate` appends all of them to
# `output`. A Bool appends true and false.
#
# Types that are made only of enumerable ones do not need it. They are listed
# by `enumerate(value)`.
trait<T> Enumerable:
  fun enumerate(T obj, Vector<T> output)

# Appends true and false.
fun enumerate(Bool b, Vector<Bool> output):
  output.append(true)
  output.append(false)

fun<T> _enumerate_impl(T obj, Int current_argument, Vector<T> out, Int num_args):
  let counter = 0
  for field of obj:
    if counter == current_argument:
      let vec = enumerate(field)

      let next_current_argument = current_argument + 1
      let is_last_one = next_current_argument == num_args
      let counter_2 = 0
      while counter_2 != vec.size():
        field = vec.get(counter_2)
        if is_last_one:
          out.append(obj)
        else:
          _enumerate_impl(obj, next_current_argument, out, num_args)
        counter_2 = counter_2 + 1
      return
    counter = counter + 1

# A type that explains why it cannot be enumerated, or that looks for the
# reason in its elements. `context` has the names of the fields that lead to
# `x`.
trait<T> CustomEnumerationError:
  fun enumeration_error(T x, String out, Vector<String> context)

# Appends to `out` why the type has no list of values. Those of an array would
# be too many, since they are the combinations of the values of its elements.
fun enumeration_error(Int x, String out, Vector<String> context):
  out.append("ERROR: ")
  write_tensor_warning_context(out, context)
  out.append(" is of type Int, which is not enumerable. Replace it instead with a BInt with appropriate bounds or specify yourself how to enumerate it.
")

fun enumeration_error(Byte x, String out, Vector<String> context):
  out.append("ERROR: ")
  write_tensor_warning_context(out, context)
  out.append(" is of type Byte, which is not enumerable. Replace it instead with a BInt with appropriate bounds or specify yourself how to enumerate it.
")

fun enumeration_error(Float x, String out, Vector<String> context):
  out.append("ERROR: ")
  write_tensor_warning_context(out, context)
  out.append(" is of type Float, which is not enumerable. Specify yourself how to enumerate it.
")

fun<T> enumeration_error(OwningPtr<T> x, String out, Vector<String> context):
  out.append("ERROR: ")
  write_tensor_warning_context(out, context)
  out.append(" is of type OwningPtr, which is not enumerable.
")

fun<T, Int size> enumeration_error(T[size] x, String out, Vector<String> context):
  out.append("ERROR: ")
  write_tensor_warning_context(out, context)
  out.append(" is an array, which is not enumerable. Use a separate argument or action for each element, or specify yourself how to enumerate the type that contains it.
")

fun<T> enumeration_error(Vector<T> x, String out, Vector<String> context):
  out.append("ERROR: ")
  write_tensor_warning_context(out, context)
  out.append(" is of type Vector, which is not enumerable. Use a separate argument or action for each element, or specify yourself how to enumerate the type that contains it.
")

# Appends to `out` what `get_enumeration_errors` returns. `context` has the
# names of the fields that lead to `obj`.
fun<T> get_enumeration_errors_impl(T obj, String out, Vector<String> context):
  if obj is CustomEnumerationError:
    obj.enumeration_error(out, context)
    return
  if obj is Enumerable:
    return
  if obj is Alternative:
    let current = 0
    for name, field of obj:
      using Type = type(field)
      let t : Type
      context.append(s(name))
      get_enumeration_errors_impl(t, out, context)
      context.pop()
      current = current + 1
    return
  for name, field of obj:
    context.append(s(name))
    get_enumeration_errors_impl(field, out, context)
    context.pop()

# Returns the fields of a type that prevent it from being enumerated, and why,
# or an empty string if there are none.
fun<T> get_enumeration_errors(T obj) -> String:
  let to_return : String
  let context : Vector<String>
  get_enumeration_errors_impl(obj, to_return, context)

  return to_return

# Prints what `get_enumeration_errors` returns. Returns true if there was
# nothing to print.
fun<T> print_enumeration_errors(T obj) -> Bool:
  let s = get_enumeration_errors(obj)
  if s.size() == 0:
    return true
  print(s)
  return false

# Appends the members of an enum, in order.
fun<Enum T> enumerate(T b, Vector<T> output):
  let i = 0
  while i != b.max() + 1:
    let b : T
    b.from_int(i)
    output.append(b)
    i = i + 1

# Returns every value of the type of `obj`. Those of a type that is not
# `Enumerable` are the combinations of the values of its fields, and those of
# an alternative are the values of each of its types.
#
#     let choice : BInt<0, 3>
#     enumerate(choice).size() # 3
fun<T> enumerate(T obj) -> Vector<T>:
  let to_return : Vector<T>
  if obj is Enumerable:
    obj.enumerate(to_return)
  else if obj is Alternative:
    for field of obj:
      using Type = type(field)
      let new_field : Type
      let alternatives = enumerate(new_field)
      let counter = 0
      while counter < alternatives.size():
        obj = alternatives.get(counter)
        to_return.append(obj)
        counter = counter + 1
  else:
    let num_fields = 0
    for field of obj:
      num_fields = num_fields + 1
    if num_fields == 0:
      to_return.append(obj)
      return to_return
    _enumerate_impl(obj, 0, to_return, num_fields)

  return to_return

# Appends every value of every action in a resumption group to out,
# converted to the variant type of out.
fun<Group, AllActionsVariant> append_group_actions(Group group, Vector<AllActionsVariant> out):
  for field of group:
    using Action = type(field)
    let action : Action
    let values = enumerate(action)
    let counter = 0
    while counter < values.size():
      let choice : AllActionsVariant
      choice = values.get(counter)
      out.append(choice)
      counter = counter + 1

# Number of distinct resumption groups of a Resumption*Action alternative.
fun<Groups> count_action_groups(Groups groups) -> Int:
  let count = 0
  for group of groups:
    count = count + 1
  return count

# Appends to out the candidate actions of the group at position target
# of a Resumption*Action alternative.
fun<Groups, AllActionsVariant> append_group_actions(Groups groups, Int target, Vector<AllActionsVariant> out):
  let current = 0
  for group of groups:
    if current == target:
      append_group_actions(group, out)
    current = current + 1

# Implemented by every Resumption*Action alternative generated by @classes.
trait<T> ResumptionGroups:
  fun resumption_group(T groups, Int resume_index) -> Int

# Candidate actions of a game, enumerated one resumption group at a time
# the first time the game waits on that group. Groups is the
# Resumption*Action alternative and AllActionsVariant the Any*Action one
# generated by @classes.
cls<Groups, AllActionsVariant> ActionGroupCache:
  Vector<Vector<AllActionsVariant>> _tables
  Vector<Bool> _filled
  Vector<AllActionsVariant> _none

  # Returns the candidates of the group the game waits on at resume_index,
  # or an empty vector when it waits on nothing. Candidates still need
  # can apply to check their preconditions against the state.
  fun get(Int resume_index) -> ref Vector<AllActionsVariant>:
    let groups : Groups
    let group = -1
    if groups is ResumptionGroups:
      group = resumption_group(groups, resume_index)
    if group == -1:
      return self._none
    if self._filled.size() == 0:
      # Size the tables once, while they are all still empty.
      let count = count_action_groups(groups)
      self._tables.resize(count)
      self._filled.resize(count)
    if !self._filled.get(group):
      append_group_actions(groups, group, self._tables.get(group))
      self._filled.set(group, true)
    return self._tables.get(group)

# A type that chooses how machine learning observes it.
# `size_as_observation_tensor` returns how many numbers it takes, which must
# not depend on the value. `write_in_observation_tensor` writes that many from
# `counter` on, and moves `counter` after them. They should be from -1 to 1,
# and one-hot when they stand for a choice. `observer_id` is the player that
# observes, for what is not shown to everyone.
#
# Types that do not implement it are observed through their fields.
trait<T> Tensorable:
  fun write_in_observation_tensor(T obj, Int observer_id, Vector<Float> output, Int counter)
  fun size_as_observation_tensor(T obj) -> Int

# Writes `count` zeros from `index` on and moves `index` after them. Whatever
# has nothing to show must still fill the room that size_as_observation_tensor
# declares: the tensor can hold the observation of another player.
fun write_zeros_in_observation_tensor(Int count, Vector<Float> output, Int index):
  let written = 0
  while written < count:
    output.get(index) = 0.0
    index = index + 1
    written = written + 1

# Writes `value` as a one-hot vector: a number for each value from `min` to
# `max - 1`, all of them 0 but that of `value`, which is 1.
fun write_in_observation_tensor(Int value, Int min, Int max, Vector<Float> output, Int index):
  let counter = min
  while counter < max:
    if counter == value:
      output.get(index) = 1.0
    else:
      output.get(index) = 0.0
    index = index + 1
    counter = counter + 1

# Writes nothing. What an Int without bounds means is not known, so it is not
# observed, and `tensorable_warning` tells it.
fun write_in_observation_tensor(Int obj, Int observer_id, Vector<Float> output, Int index):
  return

# An Int is not observed.
fun size_as_observation_tensor(Int obj) -> Int:
  return 0

# Writes nothing, as for an Int.
fun write_in_observation_tensor(Float obj, Int observer_id, Vector<Float> output, Int index):
  return

# A Float is not observed.
fun size_as_observation_tensor(Float obj) -> Int:
  return 0

# Writes 1 for true and 0 for false.
fun write_in_observation_tensor(Bool obj, Int observer_id, Vector<Float> output, Int index):
  if obj:
    output.get(index) = 1.0
  else:
    output.get(index) = 0.0
  index = index + 1

# A Bool is a number.
fun size_as_observation_tensor(Bool obj) -> Int:
  return 1

# Writes a one-hot vector.
fun write_in_observation_tensor(Byte obj, Int observer_id, Vector<Float> output, Int index):
  write_in_observation_tensor(int(obj), -128, 128, output, index)

# A Byte has 256 values.
fun size_as_observation_tensor(Byte obj) -> Int:
  return 256

# Writes the elements one after the other.
fun<T, Int X> write_in_observation_tensor(T[X] obj, Int observer_id, Vector<Float> output, Int index):
  let counter = 0
  while counter < X:
    _to_observation_tensor(obj[counter], observer_id, output, index)
    counter = counter + 1

# An array takes the room of all of its elements.
fun<T, Int X> size_as_observation_tensor(T[X] obj) -> Int:
  return _size_as_observation_tensor_impl(obj[0]) * X

# Writes nothing, because a Vector can have any size. Use a `BoundedVector`
# for what must be observed.
fun<T> write_in_observation_tensor(Vector<T> obj, Int observer_id, Vector<Float> output, Int index):
  return

# A Vector is not observed.
fun<T> size_as_observation_tensor(Vector<T> obj) -> Int:
  return 0

# Writes the elements one after the other, and zeros for those that are
# missing up to `max_size`.
fun<T, Int max_size> write_in_observation_tensor(BoundedVector<T, max_size> obj, Int observer_id, Vector<Float> output, Int index):
  let counter = 0
  while counter < obj.size():
    _to_observation_tensor(obj.get(counter), observer_id, output, index)
    counter = counter + 1
  # the elements that are missing keep their place, so that what follows is
  # always at the same position
  let missing : T
  write_zeros_in_observation_tensor((max_size - obj.size()) * _size_as_observation_tensor_impl(missing), output, index)

# A BoundedVector always takes the room of `max_size` elements.
fun<T, Int max_size> size_as_observation_tensor(BoundedVector<T, max_size> obj) -> Int:
  let t : T
  return _size_as_observation_tensor_impl(t) * max_size

# Writes a one-hot vector.
fun<Int min, Int max> write_in_observation_tensor(BInt<min, max> obj, Int observer_id, Vector<Float> output, Int index):
  write_in_observation_tensor(obj.value, min, max, output, index)

# A BInt has a number for each of its values.
fun<Int min, Int max> size_as_observation_tensor(BInt<min, max> obj) -> Int:
  return max - min

# Writes a number, which is -0.5 for `min` and less than 0.5 for all the
# others.
fun<Int min, Int max> write_in_observation_tensor(LinearlyDistributedInt<min, max> obj, Int observer_id, Vector<Float> output, Int index):
  output[index] = (float(obj.value - min) - (float(max - min) / 2.0)) / float(max - min)
  index = index + 1

# A LinearlyDistributedInt is a single number.
fun<Int min, Int max> size_as_observation_tensor(LinearlyDistributedInt<min, max> obj) -> Int:
  return 1

fun<T> _size_as_observation_tensor_impl(T obj) -> Int:
  if obj is Tensorable:
    return obj.size_as_observation_tensor()
  else if obj is Enum:
    return obj.max() + 1
  else if obj is Alternative:
    let alternative_count = 0
    for field of obj:
      alternative_count = alternative_count + 1
    let max_size = 0
    for field of obj:
      using Type = type(field)
      let fake : Type
      max_size = max(_size_as_observation_tensor_impl(fake), max_size)
    return max_size + alternative_count
  else:
    let to_return = 0
    for field of obj:
      to_return = to_return + _size_as_observation_tensor_impl(field)
    return to_return

fun<T> _to_observation_tensor(T obj, Int observer_id, Vector<Float> output, Int index):
  if obj is Tensorable:
    obj.write_in_observation_tensor(observer_id, output, index)
    return
  else if obj is Enum:
    write_in_observation_tensor(obj.as_int(), 0, obj.max() + 1, output, index)
    return
  else if obj is Alternative:
    let alternative_count = 0
    for field of obj:
      alternative_count = alternative_count + 1
    let current = 0
    let largest_field = _size_as_observation_tensor_impl(obj) - alternative_count
    for field of obj:
      using Type = type(field)
      if obj is Type:
        let zeros_to_add = largest_field - _size_as_observation_tensor_impl(obj)
        write_in_observation_tensor(current, 0, alternative_count, output, index)
        _to_observation_tensor(field, observer_id, output, index)
        write_zeros_in_observation_tensor(zeros_to_add, output, index)
        return
      current = current + 1
  else:
    for field of obj:
      _to_observation_tensor(field, observer_id, output, index)

# Writes in `output` what the player `observer_id` sees of `obj`. `output`
# must already have room for the `observation_tensor_size` of `obj`.
fun<T> to_observation_tensor(T obj, Int observer_id, Vector<Float> output):
  _to_observation_tensor(obj, observer_id, output, 0)

# The same, from the position `written_bytes` on, which is moved after what is
# written. In spite of its name it counts numbers.
fun<T> to_observation_tensor(T obj, Int observer_id, Vector<Float> output, Int written_bytes):
  _to_observation_tensor(obj, observer_id, output, written_bytes)

# Returns what the player `observer_id` sees of `obj`.
fun<T> to_observation_tensor(T obj, Int observer_id) -> Vector<Float>:
  let output : Vector<Float>
  let x = _size_as_observation_tensor_impl(obj)
  while x != 0:
    x = x - 1
    output.append(0.0)
  _to_observation_tensor(obj, observer_id, output, 0)
  return output

# How many numbers the observation of `obj` takes. It does not depend on its
# value.
fun<T> observation_tensor_size(T obj) -> Int:
  return _size_as_observation_tensor_impl(obj)

# A type that warns when machine learning would not observe it, or that looks
# for such types in its elements. `context` has the names of the fields that
# lead to `x`.
trait<T> CustomTensorWarnings:
  fun tensorable_warning(T x, String out, Vector<String> context)

# Appends to `out` the names of the fields in `context`, separated by dots.
fun write_tensor_warning_context(String out, Vector<String> context):
  let i = 0
  while i != context.size():
    out.append(context[i])
    if i + 1 != context.size():
      out.append(".")
    i = i + 1

# Appends to `out` that values of this type are not observed. The elements of
# arrays and bounded vectors are checked instead of them.
fun tensorable_warning(Int x, String out, Vector<String> context):
  out.append("WARNING: ")
  write_tensor_warning_context(out, context)
  out.append(" is of type Int, which is not tensorable. Replace it instead with a BInt with appropriate bounds or specify yourself how to serialize it, or wrap it in a Hidden object. It will be ignored by machine learning.
")

fun tensorable_warning(Float x, String out, Vector<String> context):
  out.append("WARNING: ")
  write_tensor_warning_context(out, context)
  out.append(" is of type Float, which is not tensorable. Specify yourself how to serialize it, or wrap it in a Hidden object. It will be ignored by machine learning
")

fun<T> tensorable_warning(OwningPtr<T> x, String out, Vector<String> context):
  out.append("WARNING: ")
  write_tensor_warning_context(out, context)
  out.append(" is of type OwningPtr, which is not tensorable. Specify yourself how to serialize it, or wrap it in a Hidden object. It will be ignored by machine learning.
")

fun<T, Int size> tensorable_warning(T[size] x, String out, Vector<String> context):
  let t : T
  context.append("[0]"s)
  _observation_tensor_warnings(t, out, context)
  context.pop()

fun<T, Int max_size> tensorable_warning(BoundedVector<T, max_size> x, String out, Vector<String> context):
  let t : T
  context.append("[0]"s)
  _observation_tensor_warnings(t, out, context)
  context.pop()

fun<T> tensorable_warning(Vector<T> x, String out, Vector<String> context):
  out.append("WARNING: ")
  write_tensor_warning_context(out, context)
  out.append(" is of type Vector, which is not tensorable. Replace it instead with a BoundedVector or specify yourself how to serialize it, or wrap it in a Hidden object. It will be ignored by machine learning.
")

fun<T> _observation_tensor_warnings(T obj, String out, Vector<String> context):
  if obj is CustomTensorWarnings:
    obj.tensorable_warning(out, context)
    return
  if obj is Tensorable:
    return
  if obj is Enum:
    return
  if obj is Alternative:
    let current = 0
    for field of obj:
      using Type = type(field)
      let t : Type
      _observation_tensor_warnings(t, out, context)
      current = current + 1
    return
  for name, field of obj:
    if s(name) != "resume_index":
      context.append(s(name))
      _observation_tensor_warnings(field, out, context)
      context.pop()

# Returns the fields of `obj` that machine learning does not observe, and why,
# or an empty string if there are none. Wrap in `Hidden` what is left out on
# purpose.
fun<T> to_observation_tensor_warnings(T obj) -> String:
  let x : Vector<String>
  x.append("obj"s)
  let s : String
  _observation_tensor_warnings(obj, s, x)
  return s

# Prints what `to_observation_tensor_warnings` returns, if there is something.
fun<T> emit_observation_tensor_warnings(T obj):
  let errors = to_observation_tensor_warnings(obj)
  if errors.size() != 0:
    print(errors)

