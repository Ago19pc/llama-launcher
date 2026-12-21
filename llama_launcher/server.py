"""Building the llama-server command line and managing the server process."""

from __future__ import annotations

import os
import platform
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

# Generic defaults. A model's "defaults" in models.json and the UI override these.
DEFAULT_SETTINGS = {
    "ctx": 8192,
    "ngl": "auto",
    "fit": "on",
    "fit_target": 1024,
    "fit_ctx": 4096,
    "flash_attn": "auto",
    "cache_type_k": "f16",
    "cache_type_v": "f16",
    "no_kv_offload": False,
    "parallel": 1,
    "temp": 0.8,
    "top_p": 0.95,
    "top_k": 40,
    "min_p": 0.05,
    "jinja": True,
    "host": "127.0.0.1",
    "port": 8080,
    "alias": "local",
    "use_assistant": False,
    "use_vision": True,
    "mmproj_offload": True,
    "spec_type": "draft-mtp",
    "draft_n_max": 4,
    "draft_p_min": 0.75,
    "ngld": "auto",
    "extra_args": "",
}


def merged_settings(settings: dict | None) -> dict:
    s = dict(DEFAULT_SETTINGS)
    s.update({k: v for k, v in (settings or {}).items() if v is not None and v != ""})
    return s


def build_command(server_path: str, model: dict, assistant: dict | None, settings: dict) -> list[str]:
    s = merged_settings(settings)
    cmd = [server_path, "-m", model["path"]]
    cmd += ["-ngl", str(s["ngl"])]
    if s["no_kv_offload"] and not apple_silicon():   # unified memory: it would only slow attention down
        cmd.append("-nkvo")
    cmd += ["-fa", str(s["flash_attn"])]
    # ctx 0 = "Auto": leave -c out so --fit can choose the largest context that fits
    # (passing -c 0 would tell llama-server to use the full trained context instead)
    if int(s["ctx"]) > 0:
        cmd += ["-c", str(int(s["ctx"]))]
    cmd += ["-fit", str(s["fit"])]
    if s["fit"] == "on":
        cmd += ["-fitt", str(int(s["fit_target"]))]
        if int(s["ctx"]) <= 0:
            cmd += ["-fitc", str(int(s["fit_ctx"]))]
    cmd += ["-ctk", str(s["cache_type_k"]), "-ctv", str(s["cache_type_v"])]
    cmd += ["-np", str(int(s["parallel"]))]
    if s["jinja"]:
        cmd.append("--jinja")
    cmd += ["--temp", str(s["temp"]), "--top-p", str(s["top_p"]),
            "--top-k", str(int(s["top_k"])), "--min-p", str(s["min_p"])]
    cmd += ["--host", str(s["host"]), "--port", str(int(s["port"]))]
    if s["alias"]:
        cmd += ["--alias", str(s["alias"])]
    if assistant and s["use_assistant"]:
        cmd += ["-md", assistant["path"],
                "--spec-type", str(assistant.get("spec_type") or s["spec_type"]),
                "--spec-draft-n-max", str(int(s["draft_n_max"])),
                "--spec-draft-p-min", str(s["draft_p_min"]),
                "-ngld", str(s["ngld"])]
    if model.get("mmproj_path") and s["use_vision"]:
        cmd += ["--mmproj", model["mmproj_path"]]
        if not s["mmproj_offload"] and not apple_silicon():   # same RAM either way on a Mac
            cmd.append("--no-mmproj-offload")
    if s["extra_args"].strip():
        cmd += shlex.split(s["extra_args"], posix=os.name != "nt")
    return cmd


def format_command(cmd: list[str]) -> str:
    if os.name == "nt":
        return subprocess.list2cmdline(cmd)
    return shlex.join(cmd)


def _sysctl(name: str) -> str:
    try:
        return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=3).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64")


# ------------------------------------------------- Apple Silicon GPU memory limit
# macOS lets Metal wire only part of the unified memory: about 2/3 of the RAM up to 36 GB,
# 3/4 above. "sudo sysctl iogpu.wired_limit_mb=N" raises it until the next restart;
# a LaunchDaemon that runs the same command at boot makes it stick.

WIRED_KEY = "iogpu.wired_limit_mb"
MAC_MIN_FREE_MIB = 2048          # never leave macOS less than this
MAC_LIMIT_LABEL = "io.github.ago19pc.llamalauncher.gpu-memory"
MAC_LIMIT_PLIST = Path("/Library/LaunchDaemons") / f"{MAC_LIMIT_LABEL}.plist"


def mac_default_gpu_mib(ram_mib: int) -> int:
    return int(ram_mib * (0.75 if ram_mib > 36 * 1024 else 2 / 3))


def mac_suggested_gpu_mib(ram_mib: int) -> int:
    """Leave macOS and a few apps 20% of the RAM, at least 4 GB."""
    return max(mac_default_gpu_mib(ram_mib), ram_mib - max(4096, int(ram_mib * 0.2)))


def _applescript_quote(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def set_mac_gpu_limit(mib: int, persist: bool) -> None:
    """Set iogpu.wired_limit_mb (0 = back to the macOS default). macOS asks for the password."""
    if not apple_silicon():
        raise RuntimeError("This only applies to Macs with Apple Silicon")
    if _sysctl(WIRED_KEY) == "":
        raise RuntimeError("This macOS has no iogpu.wired_limit_mb setting (it needs macOS 14 Sonoma or later)")
    ram = int(_sysctl("hw.memsize")) // 2 ** 20
    mib = int(mib)
    if mib and not 1024 <= mib <= ram - MAC_MIN_FREE_MIB:
        raise RuntimeError(f"Choose between 1 and {(ram - MAC_MIN_FREE_MIB) // 1024} GB: "
                           f"macOS needs at least {MAC_MIN_FREE_MIB // 1024} GB for itself")
    steps = [f"/usr/sbin/sysctl {WIRED_KEY}={mib}"]
    tmp = None
    if persist and mib:
        import plistlib
        import tempfile
        fd, tmp = tempfile.mkstemp(suffix=".plist")
        with os.fdopen(fd, "wb") as f:
            plistlib.dump({"Label": MAC_LIMIT_LABEL, "RunAtLoad": True,
                           "ProgramArguments": ["/usr/sbin/sysctl", f"{WIRED_KEY}={mib}"]}, f)
        steps.append(f"/usr/bin/install -m 644 -o root -g wheel {shlex.quote(tmp)} {shlex.quote(str(MAC_LIMIT_PLIST))}")
    else:
        steps.append(f"/bin/rm -f {shlex.quote(str(MAC_LIMIT_PLIST))}")
    script = f"do shell script {_applescript_quote(' && '.join(steps))} with administrator privileges"
    try:
        r = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=300)
    finally:
        if tmp:
            Path(tmp).unlink(missing_ok=True)
    if r.returncode != 0:
        if "-128" in r.stderr:
            raise RuntimeError("The password prompt was cancelled")
        raise RuntimeError(r.stderr.strip() or "Changing the limit failed")


def detect_gpu() -> dict | None:
    """The GPU llama-server will use and how much memory it can take, in MiB.

    NVIDIA: the card's own VRAM. Apple Silicon: the GPU is part of the chip and shares
    the Mac's RAM ("unified memory"); macOS lets Metal wire only part of it, so mem_mib
    is that budget (what llama.cpp calls recommendedMaxWorkingSetSize), and ram_mib the whole RAM.
    llama-server reads the budget when it starts, so a new limit needs a server restart.
    """
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.run([smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5).stdout
            rows = [r.rsplit(",", 1) for r in out.strip().splitlines() if "," in r]
            rows = [(n.strip(), int(v)) for n, v in rows if v.strip().isdigit()]
            if rows:
                name, mib = max(rows, key=lambda r: r[1])
                return {"kind": "nvidia", "name": name, "mem_mib": mib, "unified": False}
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    if apple_silicon():
        try:
            ram = int(_sysctl("hw.memsize")) // 2 ** 20
        except ValueError:
            return None
        wired = _sysctl(WIRED_KEY)     # set with sudo sysctl; 0 = macOS default
        default = mac_default_gpu_mib(ram)
        limit = int(wired) if wired.isdigit() else 0
        budget = min(limit, ram) if limit > 0 else default
        chip = _sysctl("machdep.cpu.brand_string") or "Apple Silicon"
        return {"kind": "apple", "name": chip, "mem_mib": budget, "ram_mib": ram, "unified": True,
                "default_mib": default, "custom_limit": limit > 0, "limit_supported": wired != "",
                "suggest_mib": mac_suggested_gpu_mib(ram), "max_mib": ram - MAC_MIN_FREE_MIB,
                "limit_persisted": MAC_LIMIT_PLIST.is_file()}
    return None


def detect_vram_mib() -> int | None:
    """Memory the GPU can use, in MiB (VRAM, or the unified-memory budget on a Mac)."""
    g = detect_gpu()
    return g["mem_mib"] if g else None


class ServerManager:
    """Runs one llama-server at a time and keeps its output."""

    MAX_LINES = 5000

    def __init__(self, log_file: Path):
        self.log_file = log_file
        self.proc: subprocess.Popen | None = None
        self.lines: list[str] = []
        self.first_line = 0          # absolute index of self.lines[0]
        self.lock = threading.Lock()
        self.info: dict = {}         # model name, port, command... of the current run
        self.exit_code: int | None = None
        self.on_line = None          # callback(line) for every output line (used by metrics)

    # ------------------------------------------------------------- lifecycle
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, cmd: list[str], cwd: str | None, info: dict) -> None:
        if self.running():
            raise RuntimeError("A server is already running. Stop it first.")
        if not Path(cmd[0]).is_file():
            raise RuntimeError(f"llama-server not found at {cmd[0]}")
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        with self.lock:
            self.lines, self.first_line = [], 0
        self.exit_code = None
        self.info = dict(info, started=time.time())

        kwargs = {}
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        else:
            kwargs["start_new_session"] = True
        self.proc = subprocess.Popen(
            cmd, cwd=cwd or None, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
            bufsize=1, **kwargs)
        self._append(f"$ {format_command(cmd)}\n")
        threading.Thread(target=self._reader, args=(self.proc,), daemon=True).start()

    def stop(self, timeout: float = 10.0) -> None:
        proc = self.proc
        if proc is None or proc.poll() is not None:
            return
        try:
            if os.name == "nt":
                proc.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                os.killpg(proc.pid, signal.SIGINT)
            proc.wait(timeout=timeout)
        except (subprocess.TimeoutExpired, OSError):
            try:
                if os.name == "nt":
                    proc.kill()
                else:
                    os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                pass
            proc.wait(timeout=5)

    # ------------------------------------------------------------------- log
    def _append(self, line: str) -> None:
        if self.on_line:
            try:
                self.on_line(line)
            except Exception:
                pass
        with self.lock:
            self.lines.append(line)
            overflow = len(self.lines) - self.MAX_LINES
            if overflow > 0:
                del self.lines[:overflow]
                self.first_line += overflow
        try:
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(line)
        except OSError:
            pass

    def _reader(self, proc: subprocess.Popen) -> None:
        # truncate the log file for this run (the command line was written first)
        assert proc.stdout is not None
        for line in proc.stdout:
            self._append(line)
        code = proc.wait()
        self.exit_code = code
        self._append(f"\n[llama-launcher] server exited with code {code}\n")

    def reset_log_file(self) -> None:
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self.log_file.write_text("", encoding="utf-8")

    def log_since(self, offset: int) -> tuple[str, int]:
        with self.lock:
            start = max(offset - self.first_line, 0)
            chunk = "".join(self.lines[start:])
            return chunk, self.first_line + len(self.lines)

    # ---------------------------------------------------------------- status
    def health(self) -> str:
        port = self.info.get("port")
        if not port:
            return "unknown"
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                return "ready" if r.status == 200 else "loading"
        except urllib.error.HTTPError as e:
            return "loading" if e.code == 503 else "error"
        except (urllib.error.URLError, OSError):
            return "starting"

    def status(self) -> dict:
        if self.running():
            return {"state": self.health(), "pid": self.proc.pid, **self.info}
        if self.proc is not None and self.exit_code not in (None, 0) and self.exit_code != -signal.SIGINT:
            return {"state": "crashed", "exit_code": self.exit_code, **self.info}
        return {"state": "stopped"}
