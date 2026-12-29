"""
Runs the steps of build.py that build rlc-lsp for WebAssembly, with an LLVM and
an rlc-tblgen that were already built.
  python rlc/.github/wasm_lsp.py LLVM_DIR RLC_TBLGEN
from the parent of the checkout.
"""
import os
import sys
from os import path

sys.path.insert(0, path.join(path.dirname(path.abspath(__file__)), ".."))
import build

llvm_dir, rlc_tblgen = map(path.abspath, sys.argv[1:])
root = path.abspath(".")
windows = os.name == "nt"
cmake, ninja, git, python = map(
    build.assert_in_path, ["cmake", "ninja", "git", "python"]
)

if not path.exists("llvm-project"):
    build.assert_run_program(
        root,
        git,
        "clone",
        "https://github.com/llvm/llvm-project.git",
        "--quiet",
        "--depth",
        "1",
        "-b",
        "release/23.x",
    )
emcmake = build.get_emcmake(root, git, python)
llvm_wasm = build.try_make_dir(path.join(root, "llvm-wasm"))
build.build_wasm_llvm(
    execution_dir=llvm_wasm,
    emcmake=emcmake,
    cmake_path=cmake,
    ninja_path=ninja,
    llvm_source_dir=path.join(root, "llvm-project"),
    native_llvm_dir=llvm_dir,
    is_windows=windows,
)
rlc_wasm = build.try_make_dir(path.join(root, "rlc-wasm"))
build.build_wasm_lsp(
    execution_dir=rlc_wasm,
    emcmake=emcmake,
    cmake_path=cmake,
    rlc_source_dir=path.join(root, "rlc"),
    install_dir=path.join(root, "install"),
    wasm_llvm_dir=llvm_wasm,
    rlc_tblgen=rlc_tblgen,
)
build.install(rlc_wasm, ninja, run_tests=True)
