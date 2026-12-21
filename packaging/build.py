"""Build a release file for this OS.

    python packaging/build.py exe        Windows: one .exe
    python packaging/build.py macapp     macOS: Llama Launcher.app, zipped
    python packaging/build.py appimage   Linux: the PyInstaller part of the AppImage (see build-appimage.sh)

Run from the project folder with the packages in requirements-build.txt installed.
Output goes to dist/release/.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "llama_launcher"
PACKAGING = ROOT / "packaging"
DIST = ROOT / "dist"
RELEASE = DIST / "release"


def version() -> str:
    ns: dict = {}
    exec((PKG / "__init__.py").read_text(), ns)
    return ns["__version__"]


def arch() -> str:
    m = platform.machine().lower()
    return "arm64" if m in ("arm64", "aarch64") else "x64"


def pyinstaller(kind: str, name: str, extra: list[str]) -> None:
    sep = os.pathsep
    build_file = PKG / "_build.json"
    build_file.write_text(json.dumps({"kind": kind, "version": version()}))
    try:
        cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--windowed",
               "--name", name,
               "--distpath", str(DIST), "--workpath", str(ROOT / "build"), "--specpath", str(ROOT / "build"),
               "--paths", str(ROOT),
               "--collect-submodules", "llama_launcher",
               "--add-data", f"{PKG / 'web'}{sep}llama_launcher/web",
               "--add-data", f"{PKG / 'examples'}{sep}llama_launcher/examples",
               "--add-data", f"{PKG / 'icon.svg'}{sep}llama_launcher",
               "--add-data", f"{build_file}{sep}llama_launcher",
               "--exclude-module", "tkinter",
               *extra, str(PACKAGING / "entry.py")]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, check=True, cwd=ROOT)
    finally:
        build_file.unlink(missing_ok=True)


def main() -> None:
    kind = sys.argv[1] if len(sys.argv) > 1 else ""
    v = version()
    RELEASE.mkdir(parents=True, exist_ok=True)
    if kind == "exe":
        pyinstaller("exe", "LlamaLauncher", ["--onefile", "--icon", str(PACKAGING / "icon.ico")])
        out = RELEASE / f"LlamaLauncher-{v}-windows-{arch()}.exe"
        shutil.move(DIST / "LlamaLauncher.exe", out)
    elif kind == "macapp":
        pyinstaller("macapp", "Llama Launcher", [
            "--onedir", "--icon", str(PACKAGING / "icon.icns"),
            "--osx-bundle-identifier", "io.github.ago19pc.llamalauncher"])
        app = DIST / "Llama Launcher.app"
        plist = app / "Contents" / "Info.plist"
        subprocess.run(["plutil", "-replace", "CFBundleShortVersionString", "-string", v, str(plist)], check=True)
        subprocess.run(["plutil", "-replace", "CFBundleVersion", "-string", v, str(plist)], check=True)
        subprocess.run(["plutil", "-replace", "NSHighResolutionCapable", "-bool", "true", str(plist)], check=True)
        # ad-hoc signature so Apple Silicon runs it after the plist edit
        subprocess.run(["codesign", "--force", "--deep", "--sign", "-", str(app)], check=True)
        out = RELEASE / f"LlamaLauncher-{v}-macos-{arch()}.zip"
        out.unlink(missing_ok=True)
        subprocess.run(["ditto", "-c", "-k", "--sequential-rsrc", "--keepParent", str(app), str(out)], check=True)
    elif kind == "appimage":
        pyinstaller("appimage", "llama-launcher", [
            "--onedir", "--hidden-import", "webview.platforms.qt",
            "--exclude-module", "gi", "--exclude-module", "PyQt5", "--exclude-module", "PySide6"])
        out = DIST / "llama-launcher"
    else:
        sys.exit(__doc__)
    print(f"Built {out}")


if __name__ == "__main__":
    main()
