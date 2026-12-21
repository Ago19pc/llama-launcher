"""Let a system keyboard shortcut drive the running app: `llama-launcher --ptt`.

On Wayland (and without extra permissions on macOS) an app can't watch keys pressed in
other windows. So the user binds a system shortcut to `llama-launcher --ptt`, which tells
the running Llama Launcher to start or stop push-to-talk.

The app listens on 127.0.0.1 only, on a random port, and accepts a command only with the
secret written to control.json (readable by this user only).
"""

from __future__ import annotations

import json
import os
import secrets
import socket
import socketserver
import sys
import threading
from pathlib import Path

from . import config

COMMANDS = ("ptt-toggle", "ptt-down", "ptt-up", "voice-start", "voice-stop")


def _file() -> Path:
    return config.data_dir() / "control.json"


def serve(handler) -> socketserver.TCPServer:
    """Start the listener; handler(command) -> short reply text."""
    token = secrets.token_hex(16)

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            try:
                line = self.rfile.readline(512).decode("utf-8", "replace").split()
                if len(line) != 2 or not secrets.compare_digest(line[0], token) or line[1] not in COMMANDS:
                    self.wfile.write(b"refused\n")
                    return
                self.wfile.write((handler(line[1]) + "\n").encode())
            except OSError:
                pass

    srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
    srv.daemon_threads = True
    f = _file()
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        json.dump({"port": srv.server_address[1], "token": token, "pid": os.getpid()}, fh)
    os.replace(tmp, f)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def close(srv) -> None:
    try:
        srv.shutdown()
        d = json.loads(_file().read_text())
        if d.get("pid") == os.getpid():
            _file().unlink(missing_ok=True)
    except Exception:
        pass


def send(command: str) -> str:
    try:
        d = json.loads(_file().read_text())
    except (OSError, ValueError):
        return "Llama Launcher isn't running"
    try:
        with socket.create_connection(("127.0.0.1", int(d["port"])), timeout=3) as s:
            s.sendall(f"{d['token']} {command}\n".encode())
            return s.makefile().readline().strip() or "no answer"
    except OSError:
        return "Llama Launcher isn't running"


def main(argv: list[str]) -> int:
    """llama-launcher --ptt [toggle|down|up]   ·   llama-launcher --voice-start / --voice-stop"""
    if "--ptt" in argv:
        i = argv.index("--ptt")
        action = argv[i + 1] if i + 1 < len(argv) and argv[i + 1] in ("toggle", "down", "up") else "toggle"
        cmd = f"ptt-{action}"
    else:
        cmd = "voice-start" if "--voice-start" in argv else "voice-stop"
    reply = send(cmd)
    print(reply)
    return 0 if reply in ("ok", "starting") else 1


def command_line() -> str:
    """How a system shortcut should call this app."""
    if getattr(sys, "frozen", False):
        exe = os.environ.get("APPIMAGE") or sys.executable
        return f'"{exe}" --ptt' if " " in exe else f"{exe} --ptt"
    launcher = Path(__file__).resolve().parent.parent / ("llama-launcher.bat" if os.name == "nt" else "llama-launcher")
    if not launcher.is_file():                       # .deb: /usr/bin/llama-launcher
        import shutil
        return f"{shutil.which('llama-launcher') or 'llama-launcher'} --ptt"
    return f'"{launcher}" --ptt' if " " in str(launcher) else f"{launcher} --ptt"


# ------------------------------------------------------- GNOME keyboard shortcut

GNOME_BINDING = "<Control><Alt>space"
_KEYS = "org.gnome.settings-daemon.plugins.media-keys"
_PATH = "/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/llama-launcher-ptt/"


def _gs(*args) -> str:
    import subprocess
    return subprocess.run(["gsettings", *args], capture_output=True, text=True, timeout=10, check=True).stdout.strip()


def _clash(binding: str) -> str | None:
    """Name of another GNOME shortcut that already uses this key, if any."""
    import ast
    out = _gs("list-recursively")
    for line in out.splitlines():
        parts = line.split(" ", 2)
        norm = lambda x: x.lower().replace("<primary>", "<control>").replace("<ctrl>", "<control>")  # noqa: E731
        if len(parts) == 3 and norm(binding) in norm(parts[2]) and "llama-launcher-ptt" not in line:
            return f"{parts[0]} {parts[1]}"
    for p in ast.literal_eval(_gs("get", _KEYS, "custom-keybindings").replace("@as ", "")):
        if p != _PATH and _gs("get", f"{_KEYS}.custom-keybinding:{p}", "binding").strip("'").lower() == binding.lower():
            return _gs("get", f"{_KEYS}.custom-keybinding:{p}", "name").strip("'")
    return None


def gnome_shortcut_state() -> dict:
    import ast
    try:
        paths = ast.literal_eval(_gs("get", _KEYS, "custom-keybindings").replace("@as ", ""))
        if _PATH in paths:
            return {"set": True, "binding": _gs("get", f"{_KEYS}.custom-keybinding:{_PATH}", "binding").strip("'")}
    except Exception:
        pass
    return {"set": False, "binding": GNOME_BINDING}


def set_gnome_shortcut(binding: str = GNOME_BINDING) -> dict:
    """Add (or update) a GNOME custom shortcut that runs `llama-launcher --ptt`."""
    import ast
    clash = _clash(binding)
    if clash:
        raise RuntimeError(f"{binding} is already used by {clash}")
    paths = ast.literal_eval(_gs("get", _KEYS, "custom-keybindings").replace("@as ", ""))
    schema = f"{_KEYS}.custom-keybinding:{_PATH}"
    _gs("set", schema, "name", "Llama Launcher: push to talk")
    _gs("set", schema, "command", command_line())
    _gs("set", schema, "binding", binding)
    if _PATH not in paths:
        _gs("set", _KEYS, "custom-keybindings", str(paths + [_PATH]))
    return gnome_shortcut_state()


def remove_gnome_shortcut() -> dict:
    import ast
    paths = ast.literal_eval(_gs("get", _KEYS, "custom-keybindings").replace("@as ", ""))
    if _PATH in paths:
        paths.remove(_PATH)
        _gs("set", _KEYS, "custom-keybindings", str(paths) if paths else "@as []")
    _gs("reset-recursively", f"{_KEYS}.custom-keybinding:{_PATH}")
    return gnome_shortcut_state()
