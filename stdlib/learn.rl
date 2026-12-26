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

# What `rlc-learn` adds to a game to train on it. It is not imported: the tool
# compiles it with the game, which declares `Game`.

import action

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
