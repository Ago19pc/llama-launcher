"""Check for and install new Llama Launcher releases from GitHub.

Each kind of install updates differently:
  appimage  replace the AppImage file in place
  exe       Windows single-file exe: move the running exe aside, put the new one in its place
  macapp    unzip the new .app next to the old one and swap them
  deb       install the new .deb with apt (asks for your password)
  git       git pull in the project folder
  source    a ZIP copy: only point to the download page
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from . import __version__, config, installer

REPO = "Ago19pc/llama-launcher"
RELEASES_PAGE = f"https://github.com/{REPO}/releases/latest"


def _ver(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", v)[:3]) or (0,)


def install_kind() -> str:
    kind = config.build_info().get("kind")
    if kind == "appimage" and os.environ.get("APPIMAGE"):
        return "appimage"
    if kind in ("exe", "macapp", "deb"):
        return kind
    if not kind and (config.PROJECT_DIR / ".git").exists() and shutil.which("git"):
        return "git"
    return "source"


def _arch() -> str:
    m = platform.machine().lower()
    return "arm64" if m in ("arm64", "aarch64") else "x64"


def _asset_name_matches(kind: str, name: str) -> bool:
    n = name.lower()
    if kind == "appimage":
        return n.endswith(".appimage") and ("aarch64" in n) == (_arch() == "arm64")
    if kind == "exe":
        return n.endswith(".exe") and "windows" in n
    if kind == "macapp":
        return n.endswith(".zip") and "macos" in n and _arch() in n
    if kind == "deb":
        return n.endswith(".deb")
    return False


def latest() -> dict:
    rel = installer._gh(f"repos/{REPO}/releases/latest")
    return {"tag": rel["tag_name"], "version": rel["tag_name"].lstrip("v"),
            "url": rel.get("html_url") or RELEASES_PAGE, "notes": rel.get("body") or "",
            "assets": [{"name": a["name"], "url": a["browser_download_url"], "size": a["size"]}
                       for a in rel.get("assets", [])]}


def check() -> dict:
    """{current, kind, latest, newer, asset, page, can_update, how}."""
    kind = install_kind()
    out = {"current": __version__, "kind": kind, "latest": None, "newer": False,
           "asset": None, "page": RELEASES_PAGE, "can_update": False}
    rel = latest()
    out["latest"] = rel["version"]
    out["page"] = rel["url"]
    out["newer"] = _ver(rel["version"]) > _ver(__version__)
    asset = next((a for a in rel["assets"] if _asset_name_matches(kind, a["name"])), None)
    out["asset"] = asset
    out["can_update"] = kind == "git" or (asset is not None and _writable_target(kind))
    return out


def _target(kind: str) -> Path | None:
    if kind == "appimage":
        return Path(os.environ["APPIMAGE"])
    if kind == "exe":
        return Path(sys.executable)
    if kind == "macapp":
        # .../Llama Launcher.app/Contents/MacOS/Llama Launcher
        return Path(sys.executable).resolve().parents[2]
    return None


def _writable_target(kind: str) -> bool:
    if kind == "deb":
        return bool(shutil.which("pkexec") and shutil.which("apt-get"))
    t = _target(kind)
    return bool(t and os.access(t.parent, os.W_OK))


# ------------------------------------------------------------------ install

def git_pull() -> str:
    r = subprocess.run(["git", "-C", str(config.PROJECT_DIR), "pull", "--ff-only"],
                       capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout).strip() or "git pull failed")
    return r.stdout.strip()


def apply(kind: str, file: Path) -> str:
    """Put the downloaded release in place. The running app keeps working until it restarts."""
    if kind == "appimage":
        target = _target(kind)
        tmp = target.with_name(target.name + ".new")
        shutil.copyfile(file, tmp)
        tmp.chmod(0o755)
        os.replace(tmp, target)
        file.unlink(missing_ok=True)
        return str(target)
    if kind == "exe":
        target = _target(kind)
        old = target.with_name(target.stem + ".old.exe")
        old.unlink(missing_ok=True)
        os.replace(target, old)          # Windows lets you rename a running exe, not overwrite it
        try:
            shutil.move(str(file), target)
        except Exception:
            os.replace(old, target)
            raise
        return str(target)
    if kind == "macapp":
        target = _target(kind)
        staging = target.parent / ".llama-launcher-update"
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir()
        # ditto keeps the symlinks and permissions an app bundle needs
        subprocess.run(["ditto", "-x", "-k", str(file), str(staging)], check=True)
        new_app = next(staging.glob("*.app"))
        subprocess.run(["xattr", "-dr", "com.apple.quarantine", str(new_app)], capture_output=True)
        old = target.with_name(target.stem + ".old.app")
        shutil.rmtree(old, ignore_errors=True)
        os.replace(target, old)
        os.replace(new_app, target)
        shutil.rmtree(old, ignore_errors=True)
        shutil.rmtree(staging, ignore_errors=True)
        file.unlink(missing_ok=True)
        return str(target)
    if kind == "deb":
        r = subprocess.run(["pkexec", "apt-get", "install", "-y", str(file.resolve())],
                           capture_output=True, text=True)
        if r.returncode in (126, 127):
            raise RuntimeError("The password prompt was cancelled")
        if r.returncode != 0:
            lines = (r.stderr or r.stdout).strip().splitlines()
            raise RuntimeError(lines[-1] if lines else "apt-get failed")
        file.unlink(missing_ok=True)
        return "/usr/bin/llama-launcher"
    raise RuntimeError("This copy can't update itself; download the new version from GitHub")


def cleanup_old() -> None:
    """Remove what a previous update left behind (the old Windows exe)."""
    if install_kind() == "exe":
        old = Path(sys.executable).with_name(Path(sys.executable).stem + ".old.exe")
        try:
            old.unlink(missing_ok=True)
        except OSError:
            pass


def restart_command() -> list[str]:
    kind = install_kind()
    if kind == "appimage":
        return [os.environ["APPIMAGE"]]
    if kind == "exe":
        return [sys.executable]
    if kind == "macapp":
        return ["open", "-n", str(_target(kind))]
    if kind == "deb":
        return ["/usr/bin/llama-launcher"]
    return [sys.executable, "-m", "llama_launcher"]


def restart() -> None:
    """Start a fresh copy of the app (the caller then closes this window)."""
    cmd = restart_command()
    env = child_env()
    env["PYINSTALLER_RESET_ENVIRONMENT"] = "1"   # a onefile exe must unpack itself again
    kw = {"env": env, "cwd": str(Path.home()), "stdin": subprocess.DEVNULL,
          "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    if os.name == "nt":
        kw["creationflags"] = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    else:
        kw["start_new_session"] = True
        if install_kind() in ("git", "source"):
            kw["cwd"] = str(config.PROJECT_DIR)
        # let this window close first so two copies don't overlap
        cmd = ["sh", "-c", 'sleep 1; exec "$@"', "sh", *cmd]
    subprocess.Popen(cmd, **kw)


# ------------------------------------------------- environment for children

_BUNDLE_VARS = ("QT_PLUGIN_PATH", "QML2_IMPORT_PATH", "QTWEBENGINEPROCESS_PATH",
                "QTWEBENGINE_RESOURCES_PATH", "QTWEBENGINE_LOCALES_PATH", "QTWEBENGINE_DISABLE_SANDBOX",
                "QT_QPA_PLATFORM_PLUGIN_PATH", "GTK_PATH", "GDK_PIXBUF_MODULE_FILE", "GIO_MODULE_DIR",
                "TCL_LIBRARY", "TK_LIBRARY", "SSL_CERT_FILE")


def child_env(env: dict | None = None) -> dict:
    """The environment a program started from a packaged build should get.

    PyInstaller points LD_LIBRARY_PATH (and Qt's variables) at the app's bundled
    libraries; llama-server, OpenCode or a terminal must not load those.
    """
    env = dict(os.environ if env is None else env)
    if not getattr(sys, "frozen", False):
        return env
    for var in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"):
        orig = env.pop(var + "_ORIG", None)
        if orig is not None:
            env[var] = orig
        else:
            env.pop(var, None)
    for var in _BUNDLE_VARS:
        env.pop(var, None)
    return env


def patch_subprocess() -> None:
    """In a packaged Linux/macOS build, give every child process a clean environment."""
    if not getattr(sys, "frozen", False) or os.name == "nt":
        return
    original = subprocess.Popen.__init__

    def __init__(self, *args, **kwargs):
        kwargs["env"] = child_env(kwargs.get("env"))
        original(self, *args, **kwargs)

    subprocess.Popen.__init__ = __init__


def bundled_extract_ok(file: Path) -> bool:
    """Quick sanity check that a download is what it claims to be."""
    head = file.read_bytes()[:4] if file.stat().st_size >= 4 else b""
    name = file.name.lower()
    if name.endswith(".zip"):
        return zipfile.is_zipfile(file)
    if name.endswith(".exe"):
        return head[:2] == b"MZ"
    if name.endswith(".appimage"):
        return head == b"\x7fELF"
    if name.endswith(".deb"):
        return head == b"!<ar"
    return False
