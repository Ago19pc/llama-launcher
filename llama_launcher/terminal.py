"""Open a command in a new terminal window, on Linux, macOS and Windows."""

from __future__ import annotations

import os
import shlex
import shutil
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


def find_opencode() -> str | None:
    exe = shutil.which("opencode")
    if exe:
        return exe
    # default location of opencode's install script
    for p in (Path.home() / ".opencode" / "bin" / "opencode",
              Path.home() / ".opencode" / "bin" / "opencode.exe"):
        if p.is_file():
            return str(p)
    return None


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
