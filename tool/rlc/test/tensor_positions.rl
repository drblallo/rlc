# RUN: rlc %s -o %t -i %stdlib
# RUN: %t%exeext

# Whatever a type has nothing to show for keeps its place in the observation
# tensor, so that each field is always at the same position.

import action
import observation
import hidden

cls Hand:
  BoundedVector<BInt<0, 2>, 3> cards
  Bool after

cls Secret:
  HiddenInformation<BInt<0, 3>> card
  Bool after

cls Small:
  Byte byte
  Bool after

cls Real:
  Float real
  Bool after

fun last_is_set(Vector<Float> tensor) -> Bool:
  return tensor.back() == 1.0

fun ones(Vector<Float> tensor) -> Int:
  let count = 0
  for value in tensor:
    if value == 1.0:
      count = count + 1
  return count

fun main() -> Int:
  let hand : Hand
  hand.after = true
  let card : BInt<0, 2>
  while hand.cards.size() != 3:
    let tensor = to_observation_tensor(hand, 0)
    if tensor.size() != 7 or !last_is_set(tensor):
      return 1
    if ones(tensor) != hand.cards.size() + 1:
      return 2
    hand.cards.append(card)

  let secret : Secret
  secret.after = true
  secret.card.owner = 1
  if !last_is_set(to_observation_tensor(secret, 0)):
    return 3
  if !last_is_set(to_observation_tensor(secret, 1)):
    return 4

  # what a player sees is not left in a tensor that another one reuses
  let shared : Vector<Float>
  shared.resize(observation_tensor_size(secret))
  to_observation_tensor(secret, 1, shared)
  if ones(shared) != 2:
    return 5
  to_observation_tensor(secret, 0, shared)
  if ones(shared) != 1:
    return 6

  let small : Small
  small.after = true
  let i = -128
  while i != 128:
    small.byte = byte(i)
    let tensor = to_observation_tensor(small, 0)
    if tensor.size() != 257 or ones(tensor) != 2 or !last_is_set(tensor):
      return 7
    if tensor.get(i + 128) != 1.0:
      return 8
    i = i + 1

  # ignored, as emit_observation_tensor_warnings says
  let real : Real
  real.after = true
  if to_observation_tensor(real, 0).size() != 1:
    return 9

  let low : LinearlyDistributedInt<100, 110>
  if to_observation_tensor(low, 0).get(0) != -0.5:
    return 10
  return 0
