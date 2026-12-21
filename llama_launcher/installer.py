"""Install prebuilt llama.cpp and OpenCode from their GitHub releases."""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

LLAMA_REPO = "ggml-org/llama.cpp"
OPENCODE_REPO = "anomalyco/opencode"
UA = {"User-Agent": "llama-launcher", "Accept": "application/vnd.github+json"}
EXE = ".exe" if os.name == "nt" else ""


GH_TTL = 15 * 60          # reuse a GitHub answer this long without asking again
_gh_lock = threading.Lock()


def _gh_cache_file() -> Path:
    from . import config
    return config.data_dir() / "cache" / "github.json"


def _gh_cache() -> dict:
    try:
        return json.loads(_gh_cache_file().read_text())
    except (OSError, ValueError):
        return {}


def _gh_save(cache: dict) -> None:
    f = _gh_cache_file()
    try:
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(cache))
        tmp.replace(f)
    except OSError:
        pass


def _gh(path: str):
    """GET from GitHub's API, gently: without signing in GitHub allows 60 requests an hour.

    Answers are cached on disk. For 15 minutes they are reused as they are; after that GitHub
    is asked "has it changed?" (ETag), and a "no" doesn't count against the limit. If the limit
    is reached anyway, the last answer is used.
    """
    with _gh_lock:
        cache = _gh_cache()
    hit = cache.get(path)
    if hit and time.time() - hit.get("time", 0) < GH_TTL:
        return hit["data"]
    headers = dict(UA, Accept="application/vnd.github+json")
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if hit and hit.get("etag"):
        headers["If-None-Match"] = hit["etag"]
    req = urllib.request.Request(f"https://api.github.com/{path}", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            data = json.loads(r.read())
            etag = r.headers.get("ETag")
    except urllib.error.HTTPError as e:
        if e.code == 304 and hit:
            data, etag = hit["data"], hit.get("etag")
        elif e.code in (403, 429) and e.headers.get("X-RateLimit-Remaining") == "0":
            if hit:
                return hit["data"]                   # stale but fine for a while
            reset = e.headers.get("X-RateLimit-Reset")
            when = time.strftime("%H:%M", time.localtime(int(reset))) if reset and reset.isdigit() else None
            raise RuntimeError("GitHub limits how often it can be asked without signing in (60 times an hour)"
                               + (f". Try again after {when}." if when else ". Try again later.")) from None
        else:
            if hit:
                return hit["data"]
            raise RuntimeError(f"GitHub answered {e.code}") from None
    except urllib.error.URLError as e:
        if hit:
            return hit["data"]
        raise RuntimeError(f"Can't reach GitHub: {e.reason}") from None
    with _gh_lock:
        cache = _gh_cache()
        cache[path] = {"time": time.time(), "etag": etag, "data": data}
        _gh_save(cache)
    return data


# ------------------------------------------------------------------ hardware

def _arch() -> str:
    m = platform.machine().lower()
    return "arm64" if m in ("arm64", "aarch64") else "x64" if m in ("x86_64", "amd64") else m


def _nvidia_cuda() -> tuple[int, int] | None:
    """Highest CUDA version the installed NVIDIA driver supports."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        out = subprocess.run([smi], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", out)
    return (int(m[1]), int(m[2])) if m else None


def _gpu_vendors() -> set[str]:
    vendors = set()
    if sys.platform.startswith("linux"):
        for v in Path("/sys/class/drm").glob("card[0-9]*/device/vendor"):
            try:
                vendors.add({"0x10de": "nvidia", "0x1002": "amd", "0x8086": "intel"}.get(v.read_text().strip(), "other"))
            except OSError:
                pass
    elif sys.platform == "win32":
        try:
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "(Get-CimInstance Win32_VideoController).Name"],
                                 capture_output=True, text=True, timeout=10).stdout.lower()
            for name, key in (("nvidia", "nvidia"), ("amd", "amd"), ("radeon", "amd"), ("intel", "intel")):
                if name in out:
                    vendors.add(key)
        except (OSError, subprocess.SubprocessError):
            pass
    return vendors


def hardware() -> dict:
    return {"os": sys.platform, "arch": _arch(), "cuda": _nvidia_cuda(), "gpus": sorted(_gpu_vendors())}


# ------------------------------------------------------------------ llama.cpp

def latest_llama_release() -> dict:
    for rel in _gh(f"repos/{LLAMA_REPO}/releases?per_page=8"):
        assets = {a["name"]: {"url": a["browser_download_url"], "size": a["size"]} for a in rel.get("assets", [])}
        if any("-bin-" in n for n in assets):
            return {"tag": rel["tag_name"], "date": rel.get("published_at"), "assets": assets}
    raise RuntimeError("No llama.cpp release with prebuilt binaries found")


def _cuda_note(ver: str, cuda: tuple | None) -> str:
    """Why a CUDA build can't run here, without sounding like the user must update anything."""
    if not cuda:
        return "for NVIDIA GPUs (no NVIDIA driver found)"
    return (f"not for this computer: your NVIDIA driver goes up to CUDA {cuda[0]}.{cuda[1]}. "
            "No need to update anything: the recommended build works with it")


def llama_options(rel: dict | None = None) -> dict:
    """Builds that run on this machine, best first, with one marked recommended."""
    rel = rel or latest_llama_release()
    tag, assets, hw = rel["tag"], rel["assets"], hardware()
    os_, arch, cuda, gpus = hw["os"], hw["arch"], hw["cuda"], set(hw["gpus"])
    opts = []

    def add(backend, label, name, note="", extra=None, ok=True):
        if name not in assets:
            return
        files = [name] + ([extra] if extra and extra in assets else [])
        opts.append({"id": backend, "label": label, "files": files, "note": note, "usable": ok,
                     "size": sum(assets[f]["size"] for f in files)})

    def cuda_ok(ver: str) -> bool:
        if not cuda:
            return False
        want = tuple(int(x) for x in ver.split("."))
        return cuda >= want

    if os_.startswith("linux"):
        plat = "ubuntu"
        for ver in ("13.5", "12.8"):
            add(f"cuda-{ver}", f"NVIDIA CUDA {ver}", f"llama-{tag}-bin-{plat}-cuda-{ver}-{arch}.tar.gz",
                "fastest on NVIDIA GPUs" if cuda_ok(ver) else _cuda_note(ver, cuda),
                f"cudart-llama-{tag}-bin-{plat}-cuda-{ver}-{arch}.tar.gz", ok=cuda_ok(ver))
        add("vulkan", "Vulkan (any GPU)", f"llama-{tag}-bin-{plat}-vulkan-{arch}.tar.gz", "AMD, Intel and NVIDIA GPUs")
        add("cpu", "CPU only", f"llama-{tag}-bin-{plat}-{arch}.tar.gz", "no GPU acceleration")
        add("sycl", "Intel GPU (SYCL)", f"llama-{tag}-bin-{plat}-sycl-fp16-{arch}.tar.gz", "Intel Arc, needs oneAPI")
    elif os_ == "win32":
        for ver, cudart in (("13.5", "cudart-llama-bin-win-cuda-13.5-x64.zip"),
                            ("12.4", "cudart-llama-bin-win-cuda-12.4-x64.zip")):
            add(f"cuda-{ver}", f"NVIDIA CUDA {ver}", f"llama-{tag}-bin-win-cuda-{ver}-{arch}.zip",
                "fastest on NVIDIA GPUs" if cuda_ok(ver) else _cuda_note(ver, cuda),
                cudart if arch == "x64" else None, ok=cuda_ok(ver))
        add("vulkan", "Vulkan (any GPU)", f"llama-{tag}-bin-win-vulkan-{arch}.zip", "AMD, Intel and NVIDIA GPUs")
        add("rocm", "AMD ROCm", f"llama-{tag}-bin-win-rocm-10.0-{arch}.zip", "recent AMD Radeon GPUs")
        add("cpu", "CPU only", f"llama-{tag}-bin-win-cpu-{arch}.zip", "no GPU acceleration")
    elif os_ == "darwin":
        add("metal", "Apple Metal", f"llama-{tag}-bin-macos-{arch}.tar.gz", "Apple Silicon GPU")

    opts.sort(key=lambda o: not o["usable"])     # what can't run here goes to the bottom
    # recommendation: CUDA on NVIDIA, Metal on Mac, Vulkan for other GPUs, else CPU
    rec = None
    for o in opts:
        if o["id"].startswith("cuda") and o["usable"]:
            rec = rec or o
    if not rec:
        pick = ("metal",) if os_ == "darwin" else ("vulkan",) if gpus & {"amd", "intel", "nvidia"} else ("cpu",)
        rec = next((o for o in opts if o["id"] in pick), opts[0] if opts else None)
    for o in opts:
        o["recommended"] = o is rec
        o["urls"] = [{"url": assets[f]["url"], "name": f, "size": assets[f]["size"]} for f in o["files"]]
    return {"tag": tag, "date": rel["date"], "hardware": hw, "options": opts}


def _safe_extract(archive: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            for m in z.infolist():
                dest = (target / m.filename).resolve()
                if not str(dest).startswith(str(target.resolve())):
                    raise RuntimeError(f"Unsafe path in archive: {m.filename}")
            z.extractall(target)
    else:
        with tarfile.open(archive) as t:
            if hasattr(tarfile, "data_filter"):
                t.extractall(target, filter="data")
            else:
                for m in t.getmembers():
                    dest = (target / m.name).resolve()
                    if not str(dest).startswith(str(target.resolve())) or m.issym() or m.islnk() and \
                            not str((target / m.linkname).resolve()).startswith(str(target.resolve())):
                        raise RuntimeError(f"Unsafe path in archive: {m.name}")
                t.extractall(target)


def install_llama(download_dir: Path, files: list[str], engines_dir: Path, name: str) -> Path:
    """Extract downloaded archives into engines_dir/name; return the folder holding llama-server."""
    final = engines_dir / name
    tmp = engines_dir / (name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    for f in files:
        _safe_extract(download_dir / f, tmp)
    servers = list(tmp.rglob("llama-server" + EXE))
    if not servers:
        raise RuntimeError("llama-server was not found in the download")
    bin_dir = servers[0].parent
    # CUDA runtime libraries must sit next to llama-server
    for lib in tmp.rglob("*"):
        if lib.is_file() and lib.parent != bin_dir and re.match(r"(lib)?(cudart|cublas|cublasLt)", lib.name):
            shutil.move(str(lib), bin_dir / lib.name)
    for exe in bin_dir.iterdir():
        if exe.is_file() and (exe.name.startswith("llama-") or exe.suffix in (".so", "")) and os.name != "nt":
            exe.chmod(exe.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    shutil.rmtree(final, ignore_errors=True)
    final.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(bin_dir), final)
    shutil.rmtree(tmp, ignore_errors=True)
    for f in files:
        (download_dir / f).unlink(missing_ok=True)
    return final


def server_version(server_path: str) -> str | None:
    try:
        out = subprocess.run([server_path, "--version"], capture_output=True, text=True, timeout=20)
        text = (out.stdout + out.stderr)
        m = re.search(r"version:\s*(.+)", text)
        return m.group(1).strip() if m else None
    except (OSError, subprocess.SubprocessError):
        return None


# ------------------------------------------------------------------- OpenCode

def opencode_home_bin() -> Path:
    """Where OpenCode's own installer puts it, so other tools find it too."""
    return Path.home() / ".opencode" / "bin" / ("opencode" + EXE)


def opencode_release(desktop: bool = False) -> dict:
    rel = _gh(f"repos/{OPENCODE_REPO}/releases/latest")
    assets = {a["name"]: {"url": a["browser_download_url"], "size": a["size"]} for a in rel.get("assets", [])}
    os_, arch = sys.platform, _arch()
    if desktop:
        name = {"linux": f"opencode-desktop-linux-{'x86_64' if arch == 'x64' else arch}.AppImage",
                "darwin": f"opencode-desktop-mac-{arch}.zip",
                "win32": f"opencode-desktop-win-{arch}.exe"}.get("linux" if os_.startswith("linux") else os_)
    elif os_.startswith("linux"):
        baseline = "avx2" not in Path("/proc/cpuinfo").read_text() if arch == "x64" and Path("/proc/cpuinfo").exists() else False
        musl = not Path("/lib/x86_64-linux-gnu/libc.so.6").exists() and not Path("/lib64/libc.so.6").exists() \
            and not Path("/lib/aarch64-linux-gnu/libc.so.6").exists()
        name = f"opencode-linux-{arch}{'-baseline' if baseline else ''}{'-musl' if musl else ''}.tar.gz"
    elif os_ == "darwin":
        name = f"opencode-darwin-{arch}.zip"
    elif os_ == "win32":
        name = f"opencode-windows-{arch}.zip"
    else:
        name = None
    if not name:
        raise RuntimeError(f"No OpenCode build for {os_}")
    if name not in assets:
        raise RuntimeError(f"OpenCode release {rel['tag_name']} has no {name}")
    return {"tag": rel["tag_name"], "name": name, **assets[name]}


def install_opencode_desktop(download_dir: Path, archive: str) -> str:
    """Install the desktop app without admin rights. Returns where it went."""
    src = download_dir / archive
    if archive.endswith(".AppImage"):
        from .terminal import appimage_path
        target = appimage_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), target)
        target.chmod(0o755)
        apps = Path.home() / ".local/share/applications"
        apps.mkdir(parents=True, exist_ok=True)
        (apps / "opencode-desktop-appimage.desktop").write_text(
            "[Desktop Entry]\nType=Application\nName=OpenCode\nComment=AI coding agent\n"
            f"Exec=\"{target}\" %u\nIcon=utilities-terminal\nTerminal=false\nCategories=Development;\n"
            "MimeType=x-scheme-handler/opencode;\n", encoding="utf-8")
        return str(target)
    if archive.endswith(".zip"):  # macOS: OpenCode.app into ~/Applications
        tmp = download_dir / "opencode-desktop.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        _safe_extract(src, tmp)
        app = next(iter(tmp.rglob("*.app")), None)
        if not app:
            raise RuntimeError("No .app found in the download")
        target = Path.home() / "Applications" / "OpenCode.app"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.rmtree(target, ignore_errors=True)
        shutil.move(str(app), target)
        subprocess.run(["chmod", "-R", "u+x", str(target / "Contents" / "MacOS")], check=False)
        shutil.rmtree(tmp, ignore_errors=True)
        src.unlink(missing_ok=True)
        return str(target)
    # Windows: run the vendor's installer
    subprocess.Popen([str(src)])
    return "the OpenCode installer was started"


def install_opencode(download_dir: Path, archive: str) -> Path:
    tmp = download_dir / "opencode.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    _safe_extract(download_dir / archive, tmp)
    found = next(iter(tmp.rglob("opencode" + EXE)), None)
    if not found:
        raise RuntimeError("opencode was not found in the download")
    target = opencode_home_bin()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.replace(target.with_name(target.name + ".old"))
    shutil.move(str(found), target)
    if os.name != "nt":
        target.chmod(target.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    target.with_name(target.name + ".old").unlink(missing_ok=True)
    shutil.rmtree(tmp, ignore_errors=True)
    (download_dir / archive).unlink(missing_ok=True)
    return target


def opencode_version(path: str) -> str | None:
    try:
        out = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=20)
        return (out.stdout or out.stderr).strip().splitlines()[0] if (out.stdout or out.stderr).strip() else None
    except (OSError, subprocess.SubprocessError):
        return None


def opencode_config_path() -> Path:
    base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) if os.name != "nt" \
        else Path(os.environ.get("USERPROFILE", Path.home())) / ".config"
    return base / "opencode" / "opencode.json"


def connect_opencode(port: int, alias: str) -> str:
    """Add a "llama-launcher" provider to OpenCode's config. Returns what was done."""
    path = opencode_config_path()
    provider = {"npm": "@ai-sdk/openai-compatible", "name": "Llama Launcher (llama.cpp)",
                "options": {"baseURL": f"http://localhost:{port}/v1", "apiKey": "sk-local"},
                "models": {alias: {"name": alias}}}
    if path.exists():
        text = path.read_text(encoding="utf-8")
        try:
            data = json.loads(text)
        except ValueError as e:
            raise RuntimeError(f"{path} has comments or isn't plain JSON, so it wasn't changed. "
                               "Add the provider by hand (see the snippet).") from e
        backup = path.with_name(path.name + ".bak")
        backup.write_text(text, encoding="utf-8")
        data.setdefault("$schema", "https://opencode.ai/config.json")
        data.setdefault("provider", {})["llama-launcher"] = provider
        data.setdefault("model", f"llama-launcher/{alias}")
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        return f"Added the provider to {path} (backup: {backup.name})"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"$schema": "https://opencode.ai/config.json",
                                "provider": {"llama-launcher": provider},
                                "model": f"llama-launcher/{alias}"}, indent=2) + "\n", encoding="utf-8")
    return f"Created {path}"
