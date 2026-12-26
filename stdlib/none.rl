#
# Part of the RLC Project, under the MIT license. 
# See stdlib/LICENSE.TXT for license information.
# SPDX-License-Identifier: MIT
#

# Results that can be missing.

# The absence of a value, for functions that do not always have one to return:
#
#     fun maybe_int() -> Int | Nothing
cls Nothing:
	Bool _dont_care

# Returns a `Nothing`.
fun none() -> Nothing:
	let to_return : Nothing
	return to_return
