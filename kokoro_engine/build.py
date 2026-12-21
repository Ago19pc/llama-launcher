"""Freeze kokoro_engine.py into one folder with PyInstaller, then archive it.

    python kokoro_engine/build.py      -> dist/kokoro/kokoro-engine-<ver>-<os>-<arch>.(tar.gz|zip)
"""
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "dist" / "kokoro"
VERSION = re.search(r'VERSION = "(.+?)"', (HERE / "kokoro_engine.py").read_text())[1]


def target() -> str:
    os_ = {"win32": "windows", "darwin": "macos"}.get(sys.platform, "linux")
    m = platform.machine().lower()
    return f"{os_}-{'arm64' if m in ('arm64', 'aarch64') else 'x64'}"


def main() -> None:
    work = ROOT / "build" / "kokoro"
    shutil.rmtree(work, ignore_errors=True)
    subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--console",
                    "--name", "kokoro-engine", "--distpath", str(work / "dist"),
                    "--workpath", str(work / "build"), "--specpath", str(work),
                    "--collect-all", "kokoro_onnx", "--collect-all", "espeakng_loader",
                    "--collect-all", "phonemizer", "--collect-all", "onnxruntime",
                    "--exclude-module", "tkinter", str(HERE / "kokoro_engine.py")], check=True)
    folder = work / "dist" / "kokoro-engine"
    # licences of what is inside: Kokoro model Apache-2.0, kokoro-onnx MIT, phonemizer and espeak-ng GPL-3.0
    (folder / "NOTICE.txt").write_text(
        "kokoro-engine: Kokoro text-to-speech for Llama Launcher\n"
        "Source: https://github.com/Ago19pc/llama-launcher/tree/main/kokoro_engine\n\n"
        "Includes kokoro-onnx (MIT, https://github.com/thewh1teagle/kokoro-onnx),\n"
        "onnxruntime (MIT), numpy (BSD), phonemizer (GPL-3.0, https://github.com/bootphon/phonemizer)\n"
        "and espeak-ng (GPL-3.0, https://github.com/espeak-ng/espeak-ng) through espeakng-loader.\n"
        "Because of the GPL parts, this program as a whole is distributed under GPL-3.0.\n")
    OUT.mkdir(parents=True, exist_ok=True)
    name = f"kokoro-engine-{VERSION}-{target()}"
    if sys.platform == "win32":
        out = OUT / f"{name}.zip"
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for f in folder.rglob("*"):
                z.write(f, Path("kokoro-engine") / f.relative_to(folder))
    else:
        out = OUT / f"{name}.tar.gz"
        with tarfile.open(out, "w:gz") as t:
            t.add(folder, arcname="kokoro-engine")
    print(f"Built {out} ({out.stat().st_size / 2**20:.0f} MB)")


if __name__ == "__main__":
    main()
