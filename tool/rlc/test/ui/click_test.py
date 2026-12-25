"""Generate and run a real UI and deliver clicks to the rendered rectangles:
tic-tac-toe, whose squares mark with a left click, or action_from.rl,
whose squares do it with a right click on the action a function returns."""
import os
import sys
from pathlib import Path

os.environ["SDL_VIDEODRIVER"] = "dummy"
sys.path.insert(0, sys.argv[1])

import pygame
from command_line import load_program_from_args, make_rlc_argparse
from play_ui import build_ui
from rlc.pygame_ui import Context, Theme, dispatch, draw
from rlc.pygame_ui.base import active_action

source, stdlib, includes = sys.argv[2:]
args = make_rlc_argparse("test", description="click test").parse_args(
    [source, "-i", includes, "--stdlib", stdlib, "--rlc", "rlc"]
)
root = build_ui(args)
with load_program_from_args(args, optimize=True) as program:
    state = program.start()
    pygame.font.init()
    ctx = Context(Theme())
    surface = pygame.Surface((800, 800))
    draw(surface, root, state.state, ctx, state)
    assert len(ctx.targets) == 9
    returned = Path(source).name == "action_from.rl"
    button = 3 if returned else 1
    applied = []
    state.before_step = applied.append
    for i, node in enumerate(ctx.targets):
        y, x = divmod(i, 3)
        assert node.indices == (y, x)
        assert node.buttons == (button,)
        action = active_action(node.action(state, button))
        assert (action.x.value, action.y.value) == (x, y)
    rect = ctx.targets[5].rect  # column 2, row 1
    click = pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=rect.center, button=button)
    pixel = (rect.centerx, rect.top + (2 if returned else 0))
    cue = ctx.theme.secondary if returned else ctx.theme.active
    assert surface.get_at(pixel)[:3] == cue
    assert dispatch(ctx, state, click)
    draw(surface, root, state.state, ctx, state)
    assert surface.get_at(pixel)[:3] != cue
    assert state.state.board.slots[1][2].value == 1
    assert state.state.score == 9
    # drawing asks for the actions and applies none
    assert len(applied) == 1
    assert not dispatch(ctx, state, click)
    state.reset()
    draw(surface, root, state.state, ctx, state)
    assert surface.get_at(pixel)[:3] == cue
    assert dispatch(ctx, state, click)
print("click test passed")
