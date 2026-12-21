"""Open a command in a new terminal window, on Linux, macOS and Windows."""

from __future__ import annotations

import os
import shlex
import shutil
import re
import subprocess
import sys
from pathlib import Path

# (executable, how to build its argv from a command list)
LINUX_TERMINALS = [
    ("ptyxis", lambda c, d: ["ptyxis", "--new-window", "-d", d, "--", *c]),
    ("gnome-terminal", lambda c, d: ["gnome-terminal", f"--working-directory={d}", "--", *c]),
    ("kgx", lambda c, d: ["kgx", f"--working-directory={d}", "--", *c]),
    ("konsole", lambda c, d: ["konsole", "--workdir", d, "-e", *c]),
    ("xfce4-terminal", lambda c, d: ["xfce4-terminal", f"--working-directory={d}", "-x", *c]),
    ("tilix", lambda c, d: ["tilix", f"--working-directory={d}", "-e", shlex.join(c)]),
    ("wezterm", lambda c, d: ["wezterm", "start", "--cwd", d, "--", *c]),
    ("kitty", lambda c, d: ["kitty", "--directory", d, *c]),
    ("alacritty", lambda c, d: ["alacritty", "--working-directory", d, "-e", *c]),
    ("foot", lambda c, d: ["foot", f"--working-directory={d}", *c]),
    ("x-terminal-emulator", lambda c, d: ["x-terminal-emulator", "-e", *c]),
    ("xterm", lambda c, d: ["xterm", "-e", *c]),
]


def find_linux_terminal() -> str | None:
    preferred = os.environ.get("LLAMA_LAUNCHER_TERMINAL") or os.environ.get("TERMINAL")
    names = [preferred] if preferred else []
    names += [n for n, _ in LINUX_TERMINALS]
    for n in names:
        if n and shutil.which(n) and any(n == t for t, _ in LINUX_TERMINALS):
            return n
    return None


def open_in_terminal(cmd: list[str], cwd: str | None = None) -> None:
    """Run cmd in a new terminal window. Raises RuntimeError if none is found."""
    cwd = str(Path(cwd or Path.home()).expanduser())

    if sys.platform == "win32":
        exe = shutil.which("wt")
        if exe:
            subprocess.Popen([exe, "-d", cwd, *cmd])
        else:
            subprocess.Popen(cmd, cwd=cwd, creationflags=subprocess.CREATE_NEW_CONSOLE)
        return

    if sys.platform == "darwin":
        script = f"cd {shlex.quote(cwd)} && {shlex.join(cmd)}"
        script = script.replace("\\", "\\\\").replace('"', '\\"')
        subprocess.Popen(["osascript", "-e", f'tell application "Terminal" to do script "{script}"',
                          "-e", 'tell application "Terminal" to activate'])
        return

    name = find_linux_terminal()
    if not name:
        raise RuntimeError("No terminal emulator found. Set LLAMA_LAUNCHER_TERMINAL to your terminal's command.")
    builder = dict(LINUX_TERMINALS)[name]
    # Terminals without a working-directory option still get the right folder via cwd
    subprocess.Popen(builder(cmd, cwd), cwd=cwd, start_new_session=True,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def follow_file_command(path: str) -> list[str]:
    """A command that shows a log file and keeps following it."""
    if sys.platform == "win32":
        return ["powershell", "-NoExit", "-Command", f"Get-Content -Wait -Tail 300 -Path '{path}'"]
    return ["tail", "-n", "300", "-F", path]


def appimage_path() -> Path:
    """Where Llama Launcher puts the OpenCode desktop AppImage on Linux."""
    return Path.home() / "Applications" / "OpenCode.AppImage"


def find_opencode_desktop() -> list[str] | None:
    """Command that starts the OpenCode desktop app, or None."""
    if sys.platform == "darwin":
        for p in (Path("/Applications/OpenCode.app"), Path.home() / "Applications" / "OpenCode.app"):
            if p.exists():
                return ["open", "-a", str(p)]
        return None
    if sys.platform == "win32":
        for base in (os.environ.get("LOCALAPPDATA", ""), os.environ.get("ProgramFiles", "")):
            for sub in ("Programs/OpenCode/OpenCode.exe", "OpenCode/OpenCode.exe"):
                p = Path(base) / sub
                if base and p.is_file():
                    return [str(p)]
        return None
    if appimage_path().is_file():
        return [str(appimage_path())]
    dirs = [Path.home() / ".local/share/applications", Path("/usr/share/applications"),
            Path("/var/lib/flatpak/exports/share/applications"),
            Path.home() / ".local/share/flatpak/exports/share/applications"]
    for d in dirs:
        for f in sorted(d.glob("*opencode*.desktop")):
            try:
                text = f.read_text(errors="ignore")
            except OSError:
                continue
            if "x-scheme-handler/opencode" not in text and "desktop" not in f.name.lower():
                continue
            m = re.search(r"^Exec=(.+)$", text, re.M)
            if m:
                argv = [a for a in shlex.split(m[1]) if not re.fullmatch(r"%[a-zA-Z]", a)]
                if argv:
                    return argv
    return None


def find_opencode() -> str | None:
    """The terminal (CLI) version of OpenCode. The desktop app may also be called opencode, so skip it."""
    for p in (Path.home() / ".opencode" / "bin" / "opencode",
              Path.home() / ".opencode" / "bin" / "opencode.exe"):
        if p.is_file():
            return str(p)
    exe = shutil.which("opencode")
    desktop = find_opencode_desktop()
    if exe and not (desktop and Path(desktop[0]).resolve() == Path(exe).resolve()):
        return exe
    return None


def launch_opencode_desktop(folder: str | None) -> None:
    argv = find_opencode_desktop()
    if not argv:
        raise RuntimeError("The OpenCode desktop app is not installed")
    cwd = folder if folder and Path(folder).is_dir() else str(Path.home())
    kw = {"cwd": cwd, "stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    if os.name == "nt":
        kw["creationflags"] = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    else:
        kw["start_new_session"] = True
    subprocess.Popen(argv, **kw)


def opencode_config_mentions_port(port: int) -> bool | None:
    """Whether the user's global OpenCode config points at this port. None if no config found."""
    if sys.platform == "win32":
        base = Path(os.environ.get("USERPROFILE", Path.home())) / ".config" / "opencode"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "opencode"
    texts = []
    for name in ("opencode.json", "opencode.jsonc", "config.json"):
        p = base / name
        if p.is_file():
            try:
                texts.append(p.read_text(encoding="utf-8"))
            except OSError:
                pass
    if not texts:
        return None
    return any(f":{port}" in t for t in texts)
