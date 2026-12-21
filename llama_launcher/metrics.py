"""System and llama-server metrics: CPU, memory, disk, GPU, tokens per second."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

try:
    import psutil
except ImportError:  # the app still runs, just without system metrics
    psutil = None


# ------------------------------------------------------------------------ GPU

class NvidiaGpu:
    FIELDS = ["name", "utilization.gpu", "memory.used", "memory.total", "temperature.gpu",
              "power.draw", "power.limit", "clocks.sm", "fan.speed"]

    def __init__(self):
        self.smi = shutil.which("nvidia-smi")

    def available(self) -> bool:
        return bool(self.smi)

    def sample(self) -> list[dict]:
        try:
            out = subprocess.run([self.smi, f"--query-gpu={','.join(self.FIELDS)}",
                                  "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=3).stdout
        except (OSError, subprocess.SubprocessError):
            return []
        gpus = []
        for line in out.strip().splitlines():
            vals = [v.strip() for v in line.split(",")]
            if len(vals) != len(self.FIELDS):
                continue
            num = lambda v: float(v) if re.fullmatch(r"[\d.]+", v) else None  # noqa: E731
            gpus.append({
                "name": vals[0], "util": num(vals[1]),
                "mem_used": num(vals[2]), "mem_total": num(vals[3]),  # MiB
                "temp": num(vals[4]), "power": num(vals[5]), "power_limit": num(vals[6]),
                "clock": num(vals[7]), "fan": num(vals[8]),
            })
        return gpus


class AppleGpu:
    """The GPU inside an Apple Silicon chip. Reads IOAccelerator's statistics (no sudo needed).

    It has no VRAM of its own: mem_used is the RAM it holds right now, mem_total the share
    of RAM macOS lets it use. Temperature and power need sudo (powermetrics), so they're left out.
    """

    def __init__(self):
        from .server import apple_silicon, detect_gpu
        self.info = detect_gpu() if apple_silicon() and shutil.which("ioreg") else None

    def available(self) -> bool:
        return bool(self.info)

    def sample(self) -> list[dict]:
        try:
            out = subprocess.run(["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"],
                                 capture_output=True, text=True, timeout=3).stdout
        except (OSError, subprocess.SubprocessError):
            return []

        def stat(key):
            m = re.search(r'"' + re.escape(key) + r'"\s*=\s*(\d+)', out)
            return float(m[1]) if m else None

        used = stat("In use system memory")
        cores = stat("gpu-core-count")
        return [{
            "name": f"{self.info['name']} GPU", "util": stat("Device Utilization %"),
            "mem_used": used / 2 ** 20 if used is not None else None,
            "mem_total": float(self.info["mem_mib"]), "ram_total": float(self.info["ram_mib"]),
            "unified": True, "cores": int(cores) if cores else None,
        }]


class AmdGpu:
    """AMD GPUs on Linux, read from sysfs (amdgpu driver)."""

    def __init__(self):
        self.cards = []
        for dev in sorted(Path("/sys/class/drm").glob("card[0-9]*/device")):
            if (dev / "gpu_busy_percent").exists() and (dev / "mem_info_vram_total").exists():
                self.cards.append(dev)

    def available(self) -> bool:
        return bool(self.cards)

    @staticmethod
    def _read(p: Path) -> float | None:
        try:
            return float(p.read_text().strip())
        except (OSError, ValueError):
            return None

    def sample(self) -> list[dict]:
        gpus = []
        for dev in self.cards:
            hw = next(iter(sorted((dev / "hwmon").glob("hwmon*"))), None)
            temp = self._read(hw / "temp1_input") if hw else None
            power = self._read(hw / "power1_average") if hw else None
            if power is None and hw:
                power = self._read(hw / "power1_input")
            mem_used = self._read(dev / "mem_info_vram_used")
            mem_total = self._read(dev / "mem_info_vram_total")
            gpus.append({
                "name": "AMD GPU", "util": self._read(dev / "gpu_busy_percent"),
                "mem_used": mem_used / 2**20 if mem_used else None,
                "mem_total": mem_total / 2**20 if mem_total else None,
                "temp": temp / 1000 if temp else None,
                "power": power / 1e6 if power else None, "power_limit": None,
                "clock": None, "fan": None,
            })
        return gpus


# ------------------------------------------------------------- token speeds

LOG_PROMPT = re.compile(r"prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens.*?([\d.]+) tokens per second")
LOG_EVAL = re.compile(r"(?<!prompt )eval time =\s*([\d.]+) ms /\s*(\d+) tokens.*?([\d.]+) tokens per second")
LOG_DRAFT = re.compile(r"draft acceptance = ([\d.]+) \(\s*(\d+) accepted /\s*(\d+) generated\), mean len =\s*([\d.]+)")


class TokenStats:
    """Speeds of finished requests, read from llama-server's log lines."""

    def __init__(self):
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        with self.lock:
            self.last = {}
            self.requests = 0
            self.prompt_tokens = 0
            self.gen_tokens = 0
            self.gen_ms = 0.0
            self.draft_accepted = 0
            self.draft_generated = 0

    def feed(self, line: str) -> None:
        if "eval time" in line:
            m = LOG_PROMPT.search(line)
            if m:
                with self.lock:
                    self.last = {"prompt_ms": float(m[1]), "prompt_tokens": int(m[2]),
                                 "prompt_tps": float(m[3]), "time": time.time()}
                    self.prompt_tokens += int(m[2])
                return
            m = LOG_EVAL.search(line)
            if m:
                with self.lock:
                    self.last.update(gen_ms=float(m[1]), gen_tokens=int(m[2]), gen_tps=float(m[3]),
                                     time=time.time())
                    self.requests += 1
                    self.gen_tokens += int(m[2])
                    self.gen_ms += float(m[1])
            return
        if "draft acceptance" in line:
            m = LOG_DRAFT.search(line)
            if m:
                with self.lock:
                    self.last.update(draft_rate=float(m[1]), draft_mean_len=float(m[4]))
                    self.draft_accepted += int(m[2])
                    self.draft_generated += int(m[3])

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "last": dict(self.last),
                "requests": self.requests,
                "prompt_tokens": self.prompt_tokens,
                "gen_tokens": self.gen_tokens,
                "avg_gen_tps": self.gen_tokens / (self.gen_ms / 1000) if self.gen_ms else None,
                "draft_rate": self.draft_accepted / self.draft_generated if self.draft_generated else None,
            }


# ----------------------------------------------------------------- monitor

class Monitor:
    """Samples everything once a second in a background thread."""

    def __init__(self, get_server):
        """get_server() -> (pid | None, port | None, models_dir | None)"""
        self.get_server = get_server
        self.tokens = TokenStats()
        self.gpu = NvidiaGpu()
        if not self.gpu.available():
            self.gpu = AppleGpu()
        if not self.gpu.available():
            self.gpu = AmdGpu()
        self.latest: dict = {}
        self._prev_disk = None
        self._prev_net = None
        self._prev_time = None
        self._proc = None
        self._slot_prev: dict = {}
        self._live_tps = 0.0
        if psutil:
            psutil.cpu_percent(percpu=True)  # first call primes the counters
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            t0 = time.time()
            try:
                self.latest = self._sample()
            except Exception as e:  # never kill the thread
                self.latest = {"error": str(e), "time": time.time()}
            time.sleep(max(0.2, 1.0 - (time.time() - t0)))

    # ----------------------------------------------------------- sampling
    def _sample(self) -> dict:
        now = time.time()
        dt = (now - self._prev_time) if self._prev_time else None
        self._prev_time = now
        pid, port, models_dir = self.get_server()
        out = {"time": now, "psutil": psutil is not None}

        if psutil:
            per_core = psutil.cpu_percent(percpu=True)
            freq = psutil.cpu_freq()
            vm = psutil.virtual_memory()
            sw = psutil.swap_memory()
            out["cpu"] = {
                "percent": sum(per_core) / len(per_core) if per_core else 0,
                "per_core": per_core,
                "freq_mhz": freq.current if freq else None,
                "load": os.getloadavg() if hasattr(os, "getloadavg") else None,
                "cores": psutil.cpu_count(logical=True),
            }
            temp = self._cpu_temp()
            if temp is not None:
                out["cpu"]["temp"] = temp
            out["mem"] = {"used": vm.total - vm.available, "total": vm.total, "percent": vm.percent,
                          "swap_used": sw.used, "swap_total": sw.total}

            disk = psutil.disk_io_counters()
            if disk and self._prev_disk and dt:
                out["disk"] = {"read_bps": (disk.read_bytes - self._prev_disk.read_bytes) / dt,
                               "write_bps": (disk.write_bytes - self._prev_disk.write_bytes) / dt}
            self._prev_disk = disk
            if models_dir and Path(models_dir).exists():
                u = shutil.disk_usage(models_dir)
                out.setdefault("disk", {}).update(free=u.free, total=u.total)

            net = psutil.net_io_counters()
            if net and self._prev_net and dt:
                out["net"] = {"recv_bps": (net.bytes_recv - self._prev_net.bytes_recv) / dt,
                              "sent_bps": (net.bytes_sent - self._prev_net.bytes_sent) / dt}
            self._prev_net = net

            out["process"] = self._process(pid)
            if out["process"] and isinstance(self.gpu, NvidiaGpu):
                from .memory import process_vram_mib
                out["process"]["vram_mib"] = process_vram_mib().get(pid)

        if self.gpu.available():
            out["gpus"] = self.gpu.sample()

        out["tokens"] = self.tokens.snapshot()
        out["live"] = self._slots(port, dt) if pid and port else None
        return out

    @staticmethod
    def _cpu_temp():
        if not hasattr(psutil, "sensors_temperatures"):
            return None
        try:
            temps = psutil.sensors_temperatures()
        except Exception:
            return None
        for key in ("coretemp", "k10temp", "zenpower", "cpu_thermal", "acpitz"):
            for t in temps.get(key, []):
                if t.current:
                    return t.current
        return None

    def _process(self, pid):
        if not pid:
            self._proc = None
            return None
        try:
            if self._proc is None or self._proc.pid != pid:
                self._proc = psutil.Process(pid)
                self._proc.cpu_percent()  # prime
            with self._proc.oneshot():
                return {"cpu": self._proc.cpu_percent() / (psutil.cpu_count() or 1),
                        "rss": self._proc.memory_info().rss,
                        "threads": self._proc.num_threads()}
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            self._proc = None
            return None

    def _slots(self, port, dt):
        """Live state from llama-server's /slots endpoint."""
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/slots", timeout=0.8) as r:
                slots = json.loads(r.read())
        except Exception:
            return None
        busy = 0
        gen_delta = 0
        ctx_used = ctx_total = 0
        for s in slots if isinstance(slots, list) else []:
            sid = s.get("id")
            nt = (s.get("next_token") or [{}])[0]
            decoded = nt.get("n_decoded", 0) or 0
            prompt = s.get("n_prompt_tokens", 0) or 0
            ctx_total += s.get("n_ctx", 0) or 0
            ctx_used += prompt + decoded
            if s.get("is_processing"):
                busy += 1
                prev = self._slot_prev.get(sid)
                if prev is not None and prev[0] == s.get("id_task") and decoded >= prev[1]:
                    gen_delta += decoded - prev[1]
            self._slot_prev[sid] = (s.get("id_task"), decoded)
        tps = gen_delta / dt if dt and busy else 0.0
        # smooth it a little so the number doesn't jump around
        self._live_tps = tps if not busy else (0.5 * self._live_tps + 0.5 * tps if self._live_tps else tps)
        if not busy:
            self._live_tps = 0.0
        return {"busy": busy, "slots": len(slots) if isinstance(slots, list) else 0,
                "gen_tps": self._live_tps, "ctx_used": ctx_used, "ctx_total": ctx_total}
