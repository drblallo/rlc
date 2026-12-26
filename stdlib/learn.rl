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

# What Python and JavaScript need of a game, to train on it and to show it.
# `rlc-learn`, `rlc-play` and the other tools compile it with the game by
# themselves. A program that is compiled by hand can import it, or name it
# among the files to compile. The program must declare `Game`.

import action
import algorithms.equal
import observation
import serialization.print
import serialization.to_byte_vector

# Uses every function that Python and JavaScript need, so that they are part
# of the program and can be called. It is not meant to run.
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
  # python/rlc/program.py calls it by its mangled name, to train
  get_valid_actions(v_byte, vector, state)
  make_valid_actions_vector(vector, state)
  emit_observation_tensor_warnings(state)
  print_enumeration_errors(variant)

# Uses the functions that Python needs of the game, so that they are part of
# the program.
fun gen_printer_parser():
    let state : Game
    let any_action :  AnyGameAction
    gen_python_methods(state, any_action)
    let groups : ResumptionGameAction
    let tables = policy_action_tables(groups, any_action)
    if tables.size() > 0:
        tables.get(0)

# Returns the candidate actions of each resumption group, which are the
# choices that a network has when the game waits there. The actions are those
# that `enumerate` returns for `AnyGameAction`.
fun<Groups, Any> policy_action_tables(Groups groups, Any variant) -> Vector<Vector<Any>>:
  let tables : Vector<Vector<Any>>
  # Size the outer vector up front so growing it never copies full tables.
  tables.resize(count_action_groups(groups))
  let i = 0
  for group of groups:
    append_group_actions(group, tables.get(i))
    i = i + 1
  return tables
