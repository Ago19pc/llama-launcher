"""Voice engines and models: whisper.cpp (speech to text) and Kokoro (text to speech).

Everything here is optional and downloaded from 🧰 Tools:
  engines/whisper.cpp-<tag>-<backend>/   whisper-server, from ggml-org/whisper.cpp releases
  engines/kokoro-engine-<version>/        kokoro-engine, built by this repo's kokoro-engine workflow
  voice/                                  models: Whisper (ggml), Silero VAD, Kokoro model and voices
Every download is checked against the sha256 its host publishes.
"""

from __future__ import annotations

import hashlib
import os
import re
import shlex
import shutil
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

from . import config, installer

WHISPER_REPO = "ggml-org/whisper.cpp"
APP_REPO = "Ago19pc/llama-launcher"
EXE = installer.EXE
HF = "https://huggingface.co"

WHISPER_MODELS = {   # id -> (file in ggerganov/whisper.cpp, label)
    "base": ("ggml-base-q5_1.bin", "Base: fastest, less accurate"),
    "small": ("ggml-small-q5_1.bin", "Small: good balance (recommended)"),
    "medium": ("ggml-medium-q5_0.bin", "Medium: more accurate, slower"),
    "large-v3-turbo": ("ggml-large-v3-turbo-q5_0.bin", "Large v3 Turbo: best, needs a fast CPU or GPU"),
}
VAD = ("ggml-org/whisper-vad", "ggml-silero-v6.2.0.bin")
KOKORO_FILES = ("kokoro-v1.0.int8.onnx", "voices-v1.0.bin")
KOKORO_MODEL_REPO, KOKORO_MODEL_TAG = "thewh1teagle/kokoro-onnx", "model-files-v1.0"

# languages: what Whisper listens for, how Kokoro speaks, and its voices (best first)
LANGUAGES = {
    "en": {"name": "English", "whisper": "en", "kokoro": "en-us",
           "voices": ["af_heart", "af_bella", "am_michael", "am_fenrir", "bf_emma", "bm_george"]},
    "it": {"name": "Italiano", "whisper": "it", "kokoro": "it", "voices": ["if_sara", "im_nicola"]},
}

DEFAULTS = {"whisper_model": "small", "languages": ["en"], "language": "en",
            "voices": {"en": "af_heart", "it": "if_sara"}, "stt_device": "auto", "mode": "auto",
            "barge_in": True}


# ------------------------------------------------------------------- places

def engines_dir() -> Path:
    return config.data_dir() / "engines"


def models_dir() -> Path:
    return config.data_dir() / "voice"


def settings() -> dict:
    st = config.load_state().get("voice") or {}
    out = {**DEFAULTS, **{k: v for k, v in st.items() if k in DEFAULTS}}
    out["voices"] = {**DEFAULTS["voices"], **(st.get("voices") or {})}
    out["languages"] = [l for l in out["languages"] if l in LANGUAGES] or ["en"]
    if out["language"] not in out["languages"]:
        out["language"] = out["languages"][0]
    return out


def save_settings(changes: dict) -> dict:
    st = config.load_state()
    v = st.get("voice") or {}
    for k, val in changes.items():
        if k in DEFAULTS:
            v[k] = val
    st["voice"] = v
    config.save_state(st)
    return settings()


def _engine(kind: str) -> dict | None:
    """Saved info about an installed engine ({tag/version, backend, path}), if it still exists."""
    e = (config.load_state().get("voice_engines") or {}).get(kind)
    if e and Path(e.get("path", "")).is_file():
        return e
    return None


def _save_engine(kind: str, info: dict) -> None:
    st = config.load_state()
    st.setdefault("voice_engines", {})[kind] = info
    config.save_state(st)


# ------------------------------------------------------------ whisper.cpp

def whisper_release() -> dict:
    """Newest whisper.cpp release that has prebuilt programs (the b#### tags; v1.x tags have none)."""
    for rel in installer._gh(f"repos/{WHISPER_REPO}/releases?per_page=10"):
        assets = {a["name"]: {"url": a["browser_download_url"], "size": a["size"],
                              "sha256": (a.get("digest") or "").removeprefix("sha256:") or None}
                  for a in rel.get("assets", [])}
        if any(n.startswith("whisper-bin-") for n in assets):
            return {"tag": rel["tag_name"], "date": rel.get("published_at"), "assets": assets}
    raise RuntimeError("No whisper.cpp release with prebuilt programs found")


def whisper_options(rel: dict | None = None) -> dict:
    rel = rel or whisper_release()
    tag, assets, hw = rel["tag"], rel["assets"], installer.hardware()
    os_, arch, cuda = hw["os"], hw["arch"], hw["cuda"]
    opts = []

    def add(bid, label, name, note, ok=True):
        if name in assets:
            a = assets[name]
            opts.append({"id": bid, "label": label, "note": note, "usable": ok, "size": a["size"],
                         "urls": [{"url": a["url"], "name": name, "size": a["size"], "sha256": a["sha256"]}]})

    if os_.startswith("linux"):
        add("cpu", "CPU", f"whisper-bin-ubuntu-{arch}.tar.gz",
            "Fast enough for voice: a 5-second sentence in about 2 s with the Small model")
    elif os_ == "win32":
        for ver in ("12.4.0", "11.8.0"):
            want = tuple(int(x) for x in ver.split(".")[:2])
            ok = bool(cuda and cuda >= want)
            add(f"cuda-{ver}", f"NVIDIA CUDA {ver.rsplit('.', 1)[0]}", f"whisper-bin-win-cuda-{ver}-{arch}.zip",
                "Runs on the GPU (large download)" if ok else f"Not for this computer (your NVIDIA driver is older than CUDA {ver[:4]})", ok)
        add("blas", "CPU (OpenBLAS)", f"whisper-blas-bin-{arch}.zip", "Faster on the CPU")
        add("cpu", "CPU", f"whisper-bin-{arch}.zip", "Smallest download")
    # macOS: whisper.cpp publishes no ready-made program for it yet
    rec = next((o for o in opts if o["usable"] and o["id"] in ("cpu", "blas")), None)
    for o in opts:
        o["recommended"] = o is rec
    note = None if opts else ("whisper.cpp has no ready-made program for this system yet; "
                              "Llama Launcher will build one in a later version.")
    return {"tag": tag, "options": opts, "note": note}


def _find_exe(root: Path, name: str) -> Path | None:
    hits = sorted((p for p in root.rglob(name + EXE) if p.is_file()), key=lambda p: len(p.parts))
    return hits[0] if hits else None


def install_whisper(download_dir: Path, file: str, name: str) -> Path:
    tmp = engines_dir() / (name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    installer._safe_extract(download_dir / file, tmp)
    exe = _find_exe(tmp, "whisper-server")
    if not exe:
        raise RuntimeError("whisper-server was not found in the download")
    final = engines_dir() / name
    shutil.rmtree(final, ignore_errors=True)
    shutil.move(str(exe.parent), final)
    shutil.rmtree(tmp, ignore_errors=True)
    (download_dir / file).unlink(missing_ok=True)
    server = final / ("whisper-server" + EXE)
    if os.name != "nt":
        for f in final.iterdir():
            if f.is_file() and (f.suffix == "" or ".so" in f.name):
                f.chmod(f.stat().st_mode | 0o111)
    return server


# ----------------------------------------------------------------- Kokoro

def kokoro_release() -> dict:
    """Newest kokoro-engine pre-release of this app, with the file for this computer."""
    hw = installer.hardware()
    os_ = {"win32": "windows", "darwin": "macos"}.get(hw["os"], "linux")
    want = f"-{os_}-{hw['arch']}."
    for rel in installer._gh(f"repos/{APP_REPO}/releases?per_page=30"):
        if not rel["tag_name"].startswith("kokoro-v"):
            continue
        for a in rel.get("assets", []):
            if want in a["name"]:
                return {"version": rel["tag_name"].removeprefix("kokoro-v"), "tag": rel["tag_name"],
                        "file": {"url": a["browser_download_url"], "name": a["name"], "size": a["size"],
                                 "sha256": (a.get("digest") or "").removeprefix("sha256:") or None}}
    raise RuntimeError("The Kokoro voice engine isn't available for this computer yet")


def install_kokoro(download_dir: Path, file: str, name: str) -> Path:
    tmp = engines_dir() / (name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    installer._safe_extract(download_dir / file, tmp)
    exe = _find_exe(tmp, "kokoro-engine")
    if not exe:
        raise RuntimeError("kokoro-engine was not found in the download")
    final = engines_dir() / name
    shutil.rmtree(final, ignore_errors=True)
    shutil.move(str(exe.parent), final)
    shutil.rmtree(tmp, ignore_errors=True)
    (download_dir / file).unlink(missing_ok=True)
    path = final / ("kokoro-engine" + EXE)
    if os.name != "nt":
        path.chmod(path.stat().st_mode | 0o111)
    return path


def kokoro_command() -> list[str] | None:
    """How to run kokoro-engine. LLAMA_LAUNCHER_KOKORO_CMD overrides it (for development)."""
    dev = os.environ.get("LLAMA_LAUNCHER_KOKORO_CMD")
    if dev:
        return shlex.split(dev)
    e = _engine("kokoro")
    return [e["path"]] if e else None


# ----------------------------------------------------------------- models

def _hf_files(repo: str) -> dict:
    """{path: {size, sha256}} of a Hugging Face repo's top folder."""
    import json
    req = urllib.request.Request(f"{HF}/api/models/{repo}/tree/main", headers={"User-Agent": "llama-launcher"})
    with urllib.request.urlopen(req, timeout=20) as r:
        items = json.loads(r.read())
    return {x["path"]: {"size": x.get("size") or 0, "sha256": (x.get("lfs") or {}).get("oid")} for x in items}


def model_items(whisper_model: str) -> list[dict]:
    """Download list for the voice models: Whisper, VAD, Kokoro model and voices."""
    if whisper_model not in WHISPER_MODELS:
        raise RuntimeError(f"Unknown Whisper model {whisper_model}")
    items = []
    wfile = WHISPER_MODELS[whisper_model][0]
    w = _hf_files("ggerganov/whisper.cpp")
    items.append({"url": f"{HF}/ggerganov/whisper.cpp/resolve/main/{wfile}", "name": wfile,
                  "size": w[wfile]["size"], "sha256": w[wfile]["sha256"]})
    v = _hf_files(VAD[0])
    items.append({"url": f"{HF}/{VAD[0]}/resolve/main/{VAD[1]}", "name": VAD[1],
                  "size": v[VAD[1]]["size"], "sha256": v[VAD[1]]["sha256"]})
    rel = installer._gh(f"repos/{KOKORO_MODEL_REPO}/releases/tags/{KOKORO_MODEL_TAG}")
    assets = {a["name"]: a for a in rel["assets"]}
    for f in KOKORO_FILES:
        a = assets[f]
        items.append({"url": a["browser_download_url"], "name": f, "size": a["size"],
                      "sha256": (a.get("digest") or "").removeprefix("sha256:") or None})
    # skip files already here and intact
    return [i for i in items if not _intact(models_dir() / i["name"], i)]


def _intact(path: Path, item: dict) -> bool:
    return path.is_file() and path.stat().st_size == item["size"]


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(download_dir: Path, items: list[dict]) -> None:
    """Check each downloaded file against its published sha256; delete and fail on a mismatch."""
    for i in items:
        p = download_dir / i["name"]
        if i.get("sha256") and p.is_file() and sha256_of(p) != i["sha256"]:
            p.unlink(missing_ok=True)
            raise RuntimeError(f"{i['name']} is damaged (checksum mismatch); download it again")


def models_state(whisper_model: str | None = None) -> dict:
    d = models_dir()
    wm = whisper_model or settings()["whisper_model"]
    have = {m: (d / f).is_file() for m, (f, _) in WHISPER_MODELS.items()}
    return {"whisper": have, "whisper_ready": have.get(wm, False), "vad": (d / VAD[1]).is_file(),
            "kokoro": all((d / f).is_file() for f in KOKORO_FILES), "dir": str(d)}


# ------------------------------------------------------------------ state

def state() -> dict:
    """What is installed, for 🧰 Tools."""
    s = settings()
    w, k = _engine("whisper"), _engine("kokoro")
    m = models_state(s["whisper_model"])
    return {"whisper": w, "kokoro": k, "kokoro_dev": bool(os.environ.get("LLAMA_LAUNCHER_KOKORO_CMD")),
            "models": m, "settings": s, "languages": LANGUAGES,
            "whisper_models": {k2: v[1] for k2, v in WHISPER_MODELS.items()},
            "ready": bool(w and (k or os.environ.get("LLAMA_LAUNCHER_KOKORO_CMD"))
                          and m["whisper_ready"] and m["vad"] and m["kokoro"])}


def check_updates() -> dict:
    out = {"whisper": None, "kokoro": None}
    w = _engine("whisper")
    if w:
        latest = whisper_release()["tag"]
        num = lambda t: int(re.sub(r"\D", "", t) or 0)  # noqa: E731
        if num(latest) > num(w.get("tag", "")):
            out["whisper"] = latest
    k = _engine("kokoro")
    if k:
        latest = kokoro_release()["version"]
        if tuple(map(int, re.findall(r"\d+", latest))) > tuple(map(int, re.findall(r"\d+", k.get("version", "0")))):
            out["kokoro"] = latest
    return out


# ------------------------------------------------------------ running them

def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait(url: str, proc: subprocess.Popen, timeout: float) -> None:
    t = time.time()
    while time.time() - t < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"it stopped while starting (exit code {proc.returncode})")
        try:
            with urllib.request.urlopen(url, timeout=1):
                return
        except Exception:
            time.sleep(0.3)
    raise RuntimeError("it didn't start in time")


def _popen(cmd: list[str]) -> subprocess.Popen:
    kw = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL, "stdin": subprocess.DEVNULL}
    if os.name == "nt":
        kw["creationflags"] = 0x08000000   # CREATE_NO_WINDOW
    return subprocess.Popen(cmd, **kw)


def whisper_threads() -> int:
    # more threads made it slower in tests (8 beat 14 on a 28-thread CPU)
    return max(2, min(8, (os.cpu_count() or 4) // 2))


def start_whisper(language: str, device: str = "auto") -> tuple[subprocess.Popen, str]:
    w = _engine("whisper")
    if not w:
        raise RuntimeError("Install whisper.cpp first")
    s = settings()
    d = models_dir()
    cmd = [w["path"], "-m", str(d / WHISPER_MODELS[s["whisper_model"]][0]), "-t", str(whisper_threads()),
           "--host", "127.0.0.1", "--port", str(port := _free_port()), "-l", language,
           "--vad", "-vm", str(d / VAD[1])]
    if device == "cpu":
        cmd.append("-ng")
    p = _popen(cmd)
    try:
        _wait(f"http://127.0.0.1:{port}/", p, 60)
    except Exception as e:
        p.kill()
        raise RuntimeError(f"whisper.cpp: {e}") from e
    return p, f"http://127.0.0.1:{port}"


def start_kokoro() -> tuple[subprocess.Popen, str]:
    cmd = kokoro_command()
    if not cmd:
        raise RuntimeError("Install the Kokoro voice engine first")
    d = models_dir()
    port = _free_port()
    p = _popen([*cmd, "--model", str(d / KOKORO_FILES[0]), "--voices", str(d / KOKORO_FILES[1]),
                "--port", str(port)])
    try:
        _wait(f"http://127.0.0.1:{port}/health", p, 60)
    except Exception as e:
        p.kill()
        raise RuntimeError(f"Kokoro: {e}") from e
    return p, f"http://127.0.0.1:{port}"


def speak(url: str, text: str, voice: str, lang: str) -> bytes:
    import json
    req = urllib.request.Request(f"{url}/tts", data=json.dumps({"text": text, "voice": voice, "lang": lang}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def transcribe(url: str, wav: bytes) -> str:
    import json
    import uuid
    boundary = uuid.uuid4().hex
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n"
            f"Content-Type: audio/wav\r\n\r\n").encode() + wav + \
        f"\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\njson\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(f"{url}/inference", data=body,
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read()).get("text", "").strip()


TEST_SENTENCES = {
    "en": "Hi! Voice mode is ready. I can hear you and answer out loud.",
    "it": "Ciao! La modalità vocale è pronta. Ti sento e ti rispondo a voce.",
}


def round_trip(language: str) -> dict:
    """Kokoro says a sentence, Whisper writes it back: proves both work, with timings."""
    s = settings()
    lang = LANGUAGES[language]
    voice = s["voices"].get(language) or lang["voices"][0]
    kp = wp = None
    try:
        t = time.time()
        kp, kurl = start_kokoro()
        wp, wurl = start_whisper(lang["whisper"], s["stt_device"])
        start_s = time.time() - t
        t = time.time()
        wav = speak(kurl, TEST_SENTENCES[language], voice, lang["kokoro"])
        tts_s = time.time() - t
        t = time.time()
        text = transcribe(wurl, wav)
        stt_s = time.time() - t
    finally:
        for p in (kp, wp):
            if p and p.poll() is None:
                p.terminate()
                try:
                    p.wait(5)
                except subprocess.TimeoutExpired:
                    p.kill()
    return {"said": TEST_SENTENCES[language], "heard": text, "voice": voice, "wav": wav,
            "start_s": round(start_s, 2), "tts_s": round(tts_s, 2), "stt_s": round(stt_s, 2)}


def remove_old(kind: str, keep: Path) -> None:
    prefix = {"whisper": "whisper.cpp-", "kokoro": "kokoro-engine-"}[kind]
    for d in engines_dir().glob(prefix + "*"):
        if d.is_dir() and d != keep:
            shutil.rmtree(d, ignore_errors=True)



# ------------------------------------------------------------- voice mode

class VoiceRunner:
    """Runs voice mode (voice_loop.py) as a child process and keeps what it reports."""

    def __init__(self):
        import threading
        self.proc: subprocess.Popen | None = None
        self.lock = threading.Lock()
        self.events: list[dict] = []
        self.info: dict = {}

    def command(self, session: str, language: str | None) -> list[str]:
        import sys
        base = [sys.executable] if getattr(sys, "frozen", False) else [sys.executable, "-m", "llama_launcher"]
        cmd = [*base, "--voice", "--session", session or "auto", "--mode", settings()["mode"],
               "--barge", "on" if settings()["barge_in"] else "off"]
        if language:
            cmd += ["--language", language]
        return cmd

    def start(self, session: str = "auto", language: str | None = None) -> None:
        import threading
        if self.running():
            return
        if not state()["ready"]:
            raise RuntimeError("Set up voice first in 🧰 Tools → Voice")
        kw = {}
        if os.name == "nt":
            kw["creationflags"] = 0x08000000
        self.events, self.info = [], {"state": "starting", "mode": settings()["mode"], "session": None, "heard": None, "reply": None,
                                      "said": None, "error": None, "pids": {}}
        self.proc = subprocess.Popen(self.command(session, language), stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                     encoding="utf-8", errors="replace", bufsize=1, **kw)
        threading.Thread(target=self._read, args=(self.proc,), daemon=True).start()
        threading.Thread(target=self._read_err, args=(self.proc,), daemon=True).start()

    def _read(self, proc: subprocess.Popen) -> None:
        import json
        for line in proc.stdout:
            try:
                e = json.loads(line)
            except ValueError:
                continue
            with self.lock:
                self.events = (self.events + [e])[-60:]
                kind = e.get("event")
                if kind == "state":
                    self.info["state"] = e["state"]
                    if e["state"] == "speaking":
                        self.info["said"] = e.get("text")
                elif kind == "heard":
                    self.info["heard"], self.info["reply"] = e["text"], None
                elif kind == "reply":
                    self.info["reply"] = e.get("text")
                elif kind == "session":
                    self.info["session"] = {k: e.get(k) for k in ("id", "title", "directory")}
                elif kind == "barge_in":
                    self.info["barged"] = self.info.get("barged", 0) + 1
                elif kind == "mode":
                    self.info["mode"] = e.get("mode")
                elif kind == "pids":
                    self.info["pids"] = {"whisper": e.get("whisper"), "kokoro": e.get("kokoro")}
                elif kind == "error":
                    self.info["error"] = e.get("message")
        proc.wait()
        with self.lock:
            if self.info.get("state") != "stopped" and not self.info.get("error"):
                self.info["error"] = f"Voice mode stopped unexpectedly (exit code {proc.returncode})"
            self.info["state"] = "stopped"

    def _read_err(self, proc: subprocess.Popen) -> None:
        tail = []
        for line in proc.stderr:
            tail = (tail + [line.rstrip()])[-20:]
        self.info["stderr"] = "\n".join(tail)

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def send(self, cmd: str) -> None:
        if self.running():
            try:
                self.proc.stdin.write(cmd + "\n")
                self.proc.stdin.flush()
            except OSError:
                pass

    def stop(self) -> None:
        if not self.running():
            return
        self.send("stop")
        try:
            self.proc.wait(8)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def status(self) -> dict:
        with self.lock:
            out = {**self.info, "running": self.running()}
            out["recent"] = [e for e in self.events if e.get("event") in ("heard", "reply", "ignored", "error")][-8:]
        return out
