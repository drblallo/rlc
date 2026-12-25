import os
from concurrent.futures import ThreadPoolExecutor

from command_line import load_program_from_args, make_rlc_argparse
from play_ui import build_module


def main():
    parser = make_rlc_argparse(
        "rlc-tts",
        description="writes the board and the pieces of a game at its start as a saved object of Tabletop Simulator, without scripts",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=".",
        metavar="DIRECTORY",
        help="where to write GAME.json, its preview GAME.png and the directory GAME_pictures (default the current one). "
        "It can be the directory Saves/Saved Objects of Tabletop Simulator",
    )
    parser.add_argument("--name", default=None, help="the name of the object (default that of the source file)")
    parser.add_argument(
        "--width", type=float, default=20.0, help="the longer side of the board, in units of Tabletop Simulator (default 20)"
    )
    parser.add_argument(
        "--pictures-url",
        default=None,
        metavar="URL",
        help="the address where the files of GAME_pictures will be, when they are not read from the directory they "
        "are written in",
    )
    parser.add_argument("--assets", default=None, help="the directory of the pictures (default that of the source file)")
    args = parser.parse_args()
    if args.width <= 0:
        parser.error("--width must be positive")

    try:
        from rlc.pygame_ui import tts
    except ModuleNotFoundError as error:
        if error.name != "pygame":
            raise
        parser.exit(1, "rlc-tts draws with pygame, install it with: pip install pygame\n")

    with ThreadPoolExecutor(max_workers=1) as pool:
        interface = pool.submit(build_module, args)
        program = load_program_from_args(args, optimize=False, parallel=True)
        root = interface.result().build()
    with program:
        assets = args.assets or os.path.dirname(os.path.abspath(args.source_file))
        name = args.name or os.path.splitext(os.path.basename(args.source_file))[0]
        print(tts.export(root, program.start(), name, args.output, assets, args.width, args.pictures_url))


if __name__ == "__main__":
    main()
