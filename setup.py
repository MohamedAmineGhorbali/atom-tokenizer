"""Setuptools build hook to compile native/atom_dp.c into atom_tokenizer/segmentation/."""

from __future__ import annotations

import shutil
import subprocess
import sys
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
        cmd = [cc, "-O3", "-std=c11", "-shared"]
        if sys.platform != "win32":
            cmd.append("-fPIC")
        cmd.extend([str(src), "-o", str(out_file), "-lm"])
        subprocess.check_call(cmd)
        return

    if sys.platform == "win32":
        cl = shutil.which("cl")
        if cl is not None:
            cmd = [cl, "/O2", "/LD", str(src), f"/Fe:{out_file}"]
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
        # Compile into source tree (for editable installs) and build_lib (for wheels)
        src_pkg_dir = Path(__file__).resolve().parent / "src" / "atom_tokenizer" / "segmentation"
        try:
            _compile_native(src_pkg_dir)
        except Exception as exc:
            print(f"[atom-tokenizer] Warning: Native C11 build failed ({exc}); using Python fallback.", file=sys.stderr)

        if not self.editable_mode:
            build_pkg_dir = Path(self.build_lib) / "atom_tokenizer" / "segmentation"
            built_bin = src_pkg_dir / _target_filename()
            if built_bin.exists():
                build_pkg_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(built_bin, build_pkg_dir / _target_filename())


setup(cmdclass={"build_py": BuildPyWithNative})
