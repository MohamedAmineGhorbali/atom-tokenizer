"""Setuptools build hook to compile native/atom_dp.c into atom_tokenizer/segmentation/."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py


def _target_filename() -> str:
    if sys.platform == "win32":
        return "atom_dp.dll"
    if sys.platform == "darwin":
        return "libatom_dp.dylib"
    return "libatom_dp.so"


def _compile_native(out_dir: Path) -> None:
    src = Path(__file__).resolve().parent / "native" / "atom_dp.c"
    if not src.exists():
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / _target_filename()

    cc = shutil.which("gcc") or shutil.which("clang")
    if cc is not None:
        shared_flag = "-dynamiclib" if sys.platform == "darwin" else "-shared"
        cmd = [cc, "-O3", "-std=c11", shared_flag]
        if sys.platform != "win32":
            cmd.append("-fPIC")
        cmd.extend([str(src), "-o", str(out_file), "-lm"])
        subprocess.check_call(cmd)
        return

    if sys.platform == "win32":
        cl = shutil.which("cl")
        if cl is not None:
            with tempfile.TemporaryDirectory() as tmp:
                obj_file = Path(tmp) / "atom_dp.obj"
                cmd = [
                    cl,
                    "/O2",
                    "/std:c11",
                    "/LD",
                    f"/Fo:{obj_file}",
                    str(src),
                    "/link",
                    f"/OUT:{out_file}",
                ]
                subprocess.check_call(cmd)
                return

    print(
        "[atom-tokenizer] Warning: No C compiler (gcc/clang/cl) found; "
        "using pure-Python DP fallback.",
        file=sys.stderr,
    )


class BuildPyWithNative(build_py):
    """Compile native C11 DP library during build_py / editable install."""

    def run(self) -> None:
        super().run()
        if self.editable_mode:
            target_dir = Path(__file__).resolve().parent / "src" / "atom_tokenizer" / "segmentation"
        else:
            target_dir = Path(self.build_lib) / "atom_tokenizer" / "segmentation"

        try:
            _compile_native(target_dir)
        except Exception as exc:
            print(
                f"[atom-tokenizer] Warning: Native C11 build failed ({exc}); using Python fallback.",
                file=sys.stderr,
            )


setup(cmdclass={"build_py": BuildPyWithNative}, zip_safe=False)
