# The files of the Claude skill that teaches how to write rules.
# RUN: rlc %S/../../../.claude/skills/rulebook-rules/assets/over_the_top_test.rl -o %t -i %stdlib && %t%exeext
# RUN: rlc %S/../../../.claude/skills/rulebook-rules/assets/over_the_top.rl %S/../../../.claude/skills/rulebook-rules/assets/check_rules.rl -o %t -i %stdlib && %t%exeext
