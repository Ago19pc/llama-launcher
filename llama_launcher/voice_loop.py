"""Voice mode for OpenCode: microphone -> whisper.cpp -> OpenCode -> short summary -> Kokoro.

Runs as its own process (`llama-launcher --voice ...`) so an audio problem can't take the
app or llama-server down. It prints one JSON object per line on stdout (state changes,
what it heard, what it said) and stops on "stop" from stdin or when stdin closes.

The OpenCode service password is read from OpenCode's own file and never printed or logged.
"""

from __future__ import annotations

import argparse
import array
import base64
import io
import json
import math
import os
import queue
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path

RATE = 16000                 # what whisper.cpp wants
FRAME_MS = 30
FRAME = RATE * FRAME_MS // 1000


def emit(**kw) -> None:
    kw.setdefault("time", time.time())
    sys.stdout.write(json.dumps(kw, ensure_ascii=False) + "\n")
    sys.stdout.flush()


# ------------------------------------------------------------------ OpenCode

def service_info() -> dict | None:
    """URL and password of OpenCode's background service, from the files OpenCode writes."""
    home = Path.home()
    places = [home / ".local/state/opencode/service.json", home / ".config/opencode/service.json"]
    if os.environ.get("XDG_STATE_HOME"):
        places.insert(0, Path(os.environ["XDG_STATE_HOME"]) / "opencode/service.json")
    if sys.platform == "win32" and os.environ.get("LOCALAPPDATA"):
        places.append(Path(os.environ["LOCALAPPDATA"]) / "opencode/service.json")
    if sys.platform == "darwin":
        places.append(home / "Library/Application Support/opencode/service.json")
    for p in places:
        try:
            d = json.loads(p.read_text())
            if d.get("url") and d.get("password"):
                return {"url": d["url"].rstrip("/"), "password": d["password"]}
        except (OSError, ValueError):
            continue
    return None


class OpenCode:
    def __init__(self, info: dict):
        self.url = info["url"]
        self._auth = "Basic " + base64.b64encode(f"opencode:{info['password']}".encode()).decode()

    def call(self, method: str, path: str, body=None, timeout: float = 15):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.url + path, data=data, method=method,
                                     headers={"Authorization": self._auth, "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read()
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"OpenCode answered {e.code} to {method} {path.split('?')[0]}") from None
        except OSError as e:
            raise RuntimeError(f"OpenCode isn't reachable ({e.__class__.__name__}). Is its service running?") from None
        return json.loads(raw) if raw else None

    def sessions(self, limit: int = 15) -> list[dict]:
        out = []
        for s in self.call("GET", f"/api/session?limit={limit}")["data"]:
            if s.get("parentID"):
                continue    # subagent sessions
            t = s.get("time") or {}
            out.append({"id": s["id"], "title": s.get("title") or "Untitled",
                        "directory": (s.get("location") or {}).get("directory", ""),
                        "viewed": t.get("viewed") or 0, "updated": t.get("updated") or 0})
        out.sort(key=lambda s: max(s["viewed"], s["updated"]), reverse=True)
        return out

    def pick(self, wanted: str) -> dict:
        ss = self.sessions()
        if not ss:
            raise RuntimeError("OpenCode has no session yet: open OpenCode in a folder first")
        if wanted and wanted != "auto":
            for s in ss:
                if s["id"] == wanted:
                    return s
        return ss[0]   # the one looked at most recently

    def running(self, sid: str) -> bool:
        return sid in (self.call("GET", "/api/session/active")["data"] or {})

    def waiting_for_user(self, sid: str) -> bool:
        for kind in ("permission", "form"):
            try:
                if self.call("GET", f"/api/session/{sid}/{kind}")["data"]:
                    return True
            except RuntimeError:
                pass
        return False

    def send(self, sid: str, text: str) -> str:
        r = self.call("POST", f"/api/session/{sid}/prompt",
                      {"text": text, "metadata": {"source": "llama-launcher-voice"}})
        return (r or {}).get("data", {}).get("id", "")

    def interrupt(self, sid: str) -> None:
        self.call("POST", f"/api/session/{sid}/interrupt")

    def reply_after(self, sid: str, since_ms: float) -> tuple[str, str]:
        """(text of the final answer, outcome) for the turn that started after since_ms."""
        msgs = self.call("GET", f"/api/session/{sid}/message?limit=40&order=desc")["data"]
        outcome = ""
        for m in msgs:
            created = (m.get("time") or {}).get("created", 0)
            if created and created < since_ms - 2000:
                break
            if m.get("type") == "idle" and not outcome:
                outcome = m.get("outcome") or ""
            if m.get("type") == "assistant":
                text = "\n".join(c.get("text", "") for c in m.get("content") or [] if c.get("type") == "text").strip()
                if text:
                    return text, outcome
        return "", outcome


# --------------------------------------------------------- what to say aloud

_PATH = re.compile(r"(?:[A-Za-z]:)?(?:[\w.~-]*[/\\])+[\w.-]+")
_URL = re.compile(r"https?://\S+")


def spoken(text: str, limit: int = 320) -> str:
    """A short, speakable version of an answer: no code, diffs, tables, paths or links."""
    t = re.sub(r"```.*?(```|$)", " ", text, flags=re.S)            # code blocks
    lines = []
    for ln in t.splitlines():
        s = ln.strip()
        if not s or s.startswith(("|", "@@", "diff ", "$ ", ">")):
            continue                                                  # tables, diffs, shell, quotes
        if s[0] in "+-" and not s.startswith(("- ", "+ ")):
            continue                                                  # diff lines (+foo / -foo)
        s = re.sub(r"^#+\s*", "", s)                                  # headings
        s = re.sub(r"^[-*+]\s+|^\d+[.)]\s+", "", s)                   # list markers
        if s and s[-1] not in ".!?:;,":
            s += "."                                                  # headings and list items end a sentence
        lines.append(s)
    t = " ".join(lines)
    t = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", t)                    # links keep their words
    t = _URL.sub("", t)
    t = _PATH.sub(lambda m: Path(m[0].replace("\\", "/")).name, t)    # path -> file name
    t = re.sub(r"`([^`\n]{1,30})`", r"\1", t)                           # short inline code: keep the word
    t = re.sub(r"`[^`]*`", "", t)
    t = re.sub(r"\*+|~~|(?<!\w)_+|_+(?!\w)|#", "", t)                   # emphasis, not snake_case
    t = re.sub(r"\s+([,.;:!?])", r"\1", re.sub(r"\s+", " ", t)).strip()
    if len(t) <= limit:
        return t
    out = ""
    for sent in re.split(r"(?<=[.!?])\s+", t):
        if out and len(out) + len(sent) > limit:
            break
        out = (out + " " + sent).strip()
    return out if out else t[:limit].rsplit(" ", 1)[0] + "…"


PHRASES = {
    "en": {"done": "Done.", "failed": "Something went wrong, have a look at OpenCode.",
           "permission": "OpenCode is asking you something on screen.", "ready": "I'm listening.",
           "stopped": "Stopped."},
    "it": {"done": "Fatto.", "failed": "Qualcosa è andato storto, dai un'occhiata a OpenCode.",
           "permission": "OpenCode ti sta chiedendo qualcosa sullo schermo.", "ready": "Ti ascolto.",
           "stopped": "Fermato."},
}

# what Whisper writes for silence, noise or music; never sent to OpenCode
_NOISE = re.compile(r"^\W*(\[[^\]]*\]|\([^)]*\)|thank you\.?|thanks for watching\.?|grazie\.?|sottotitoli.*|"
                    r"you|bye\.?|\.+|…)\W*$", re.I)


def worth_sending(text: str) -> bool:
    t = text.strip()
    return len(t) >= 2 and not _NOISE.match(t) and any(ch.isalpha() for ch in t)


# ---------------------------------------------------------------- audio

def to_wav(pcm: bytes, rate: int = RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


def rms(frame: bytes) -> float:
    a = array.array("h", frame)
    if not a:
        return 0.0
    return math.sqrt(sum(x * x for x in a) / len(a))


def resample(pcm: bytes, src: int, dst: int = RATE) -> bytes:
    if src == dst:
        return pcm
    a = array.array("h", pcm)
    n = int(len(a) * dst / src)
    step = src / dst
    out = array.array("h", bytes(2 * n))
    for i in range(n):
        x = i * step
        j = int(x)
        f = x - j
        b = a[j + 1] if j + 1 < len(a) else a[j]
        out[i] = int(a[j] + (b - a[j]) * f)
    return out.tobytes()


class Endpointer:
    """Finds sentences in a stream of 30 ms frames with an adaptive energy threshold.

    Whisper's own VAD then trims what is left. Start: 3 loud frames in a row (90 ms).
    End: `silence_ms` of quiet. 300 ms before the start are kept so first syllables aren't cut.
    """

    def __init__(self, silence_ms: int = 800, min_ms: int = 450, max_s: int = 30):
        self.floor = 150.0
        self.silence_frames = silence_ms // FRAME_MS
        self.min_frames = min_ms // FRAME_MS
        self.max_frames = max_s * 1000 // FRAME_MS
        self.reset()

    def reset(self):
        self.pre: list[bytes] = []
        self.buf: list[bytes] = []
        self.loud = 0
        self.quiet = 0
        self.talking = False

    def feed(self, frame: bytes) -> bytes | None:
        """Returns a finished sentence (PCM) when one ends."""
        e = rms(frame)
        start_t = max(self.floor * 3.0, 400.0)
        if not self.talking:
            # follow the room's noise slowly, only while nobody talks
            self.floor = 0.95 * self.floor + 0.05 * min(e, self.floor * 4)
            self.pre = (self.pre + [frame])[-10:]
            self.loud = self.loud + 1 if e > start_t else 0
            if self.loud >= 3:
                self.talking, self.buf, self.quiet = True, list(self.pre), 0
            return None
        self.buf.append(frame)
        self.quiet = self.quiet + 1 if e < max(self.floor * 2.0, 250.0) else 0
        if self.quiet >= self.silence_frames or len(self.buf) >= self.max_frames:
            speech = self.buf[: len(self.buf) - self.quiet + 3]
            self.reset()
            if len(speech) - 10 >= self.min_frames:
                return b"".join(speech)
        return None


def _import_sounddevice():
    """sounddevice, finding the PortAudio copied into a packaged Linux build."""
    import ctypes.util
    base = getattr(sys, "_MEIPASS", None)
    if base and sys.platform.startswith("linux"):
        libs = sorted(Path(base).glob("libportaudio.so*"))
        if libs:
            orig = ctypes.util.find_library
            ctypes.util.find_library = lambda name: str(libs[0]) if name == "portaudio" else orig(name)
    try:
        import sounddevice
    except OSError as e:
        raise RuntimeError("No audio library (PortAudio) found. On Linux install it with: "
                           "sudo apt install libportaudio2") from e
    return sounddevice


class Mic:
    """16 kHz mono frames from the default microphone, through a queue."""

    def __init__(self, device=None):
        sd = _import_sounddevice()
        self.q: queue.Queue[bytes] = queue.Queue(maxsize=400)
        self.muted = threading.Event()
        rate = RATE
        try:
            sd.check_input_settings(device=device, samplerate=RATE, channels=1, dtype="int16")
        except Exception:
            rate = int(sd.query_devices(device, "input")["default_samplerate"])
        self.rate = rate
        self._carry = b""
        block = rate * FRAME_MS // 1000

        def cb(indata, frames, t, status):
            if self.muted.is_set():
                return
            data = bytes(indata)
            if rate != RATE:
                data = resample(data, rate)
            data = self._carry + data
            n = FRAME * 2
            while len(data) >= n:
                try:
                    self.q.put_nowait(data[:n])
                except queue.Full:
                    pass
                data = data[n:]
            self._carry = data

        self.stream = sd.RawInputStream(device=device, samplerate=rate, channels=1, dtype="int16",
                                        blocksize=block, callback=cb)
        self.stream.start()

    def drain(self):
        while not self.q.empty():
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        self._carry = b""

    def close(self):
        try:
            self.stream.stop()
            self.stream.close()
        except Exception:
            pass


def read_wav(wav_bytes: bytes) -> tuple[int, bytes]:
    with wave.open(io.BytesIO(wav_bytes)) as w:
        return w.getframerate(), w.readframes(w.getnframes())


def play(wav_bytes: bytes, stop: threading.Event, started: list | None = None) -> None:
    """Play a WAV; stop early when `stop` is set. Appends the start time to `started`."""
    sd = _import_sounddevice()
    rate, pcm = read_wav(wav_bytes)
    with sd.RawOutputStream(samplerate=rate, channels=1, dtype="int16") as out:
        if started is not None:
            started.append(time.time() + out.latency)
        chunk = rate // 20 * 2
        for i in range(0, len(pcm), chunk):
            if stop.is_set():
                break
            out.write(pcm[i:i + chunk])


class BargeIn:
    """Notices the user talking over the answer, without being fooled by our own voice.

    With speakers the microphone also hears Kokoro. We know what is playing, so in the first
    0.8 s of every answer we measure how late the echo arrives (comparing the two loudness
    curves) and how much of it comes back. After that, only sound clearly louder than the
    expected echo counts: 210 ms of it, out of the last 300 ms.
    """

    WARMUP = 0.8

    def __init__(self):
        self.coupling: float | None = None     # mic level / playback level of our own voice
        self.lag = 3                            # echo delay, in 30 ms frames

    def arm(self, wav: bytes, start: float) -> None:
        rate, pcm = read_wav(wav)
        n = rate * FRAME_MS // 1000 * 2
        self.env = [rms(pcm[i:i + n]) for i in range(0, len(pcm), n)]
        self.start = start
        self.seen: list[tuple[int, float]] = []
        self.ratios: list[float] = []
        self.hits: list[bool] = []
        self.recent: list[bytes] = []
        self.ready = False

    def _env(self, i: int) -> float:
        return self.env[i] if 0 <= i < len(self.env) else 0.0

    def _calibrate(self) -> None:
        best, best_lag = -1.0, self.lag
        for lag in range(0, 12):
            pairs = [(e, self._env(i - lag)) for i, e in self.seen]
            num = sum(e * r for e, r in pairs)
            den = math.sqrt(sum(e * e for e, _ in pairs) * sum(r * r for _, r in pairs)) or 1.0
            if num / den > best:
                best, best_lag = num / den, lag
        self.lag = best_lag
        ratios = sorted(e / self._env(i - self.lag) for i, e in self.seen if self._env(i - self.lag) > 800)
        if len(ratios) >= 6:
            self.coupling = ratios[len(ratios) // 2]
            self.ratios = ratios[-40:]
        self.ready = self.coupling is not None

    def feed(self, frame: bytes, now: float, floor: float) -> bool:
        e = rms(frame)
        i = int((now - self.start) / (FRAME_MS / 1000))
        self.recent = (self.recent + [frame])[-20:]
        if now - self.start < self.WARMUP:
            self.seen.append((i, e))
            return False
        if not self.ready:
            self._calibrate()
            if not self.ready:
                return False
        j = i - self.lag
        ref = max(self._env(j - 1), self._env(j), self._env(j + 1))
        talking = e > 2.0 * self.coupling * ref + max(floor * 3, 400)
        self.hits = (self.hits + [talking])[-10:]
        if ref > 800 and not talking:                       # keep following the volume
            self.ratios = (self.ratios + [e / ref])[-40:]
            self.coupling = sorted(self.ratios)[len(self.ratios) // 2]
        return sum(self.hits) >= 7


STOP_WORDS = {
    "en": {"stop", "stop it", "cancel", "abort", "never mind", "nevermind", "stop stop", "wait stop"},
    "it": {"stop", "fermati", "ferma", "basta", "annulla", "lascia stare", "fermo", "stop stop", "aspetta fermati"},
}


def is_stop(text: str, lang: str) -> bool:
    t = re.sub(r"[^\w\s]", " ", text.lower())
    t = " ".join(t.split())
    return t in STOP_WORDS.get(lang, set()) | STOP_WORDS["en"]


# ------------------------------------------------------------------ the loop

class Voice:
    def __init__(self, args):
        from . import voice
        self.v = voice
        self.args = args
        s = voice.settings()
        self.lang = args.language or s["language"]
        L = voice.LANGUAGES[self.lang]
        self.whisper_lang, self.kokoro_lang = L["whisper"], L["kokoro"]
        self.voice_name = s["voices"].get(self.lang) or L["voices"][0]
        self.say_txt = PHRASES.get(self.lang, PHRASES["en"])
        self.stop = threading.Event()
        self.hush = threading.Event()       # stops the current reply being read aloud
        self.ptt_on = threading.Event()     # push-to-talk button is down
        self.mode = args.mode
        self.barge = args.barge == "on"     # talk over the answer / while OpenCode works
        self.barger = BargeIn()
        self.floor = 150.0                  # room noise, from the endpointer
        self.procs = []
        self.state = ""

    def set_state(self, state: str, **kw):
        self.state = state
        emit(event="state", state=state, **kw)

    def say(self, text: str, mic: Mic | None) -> list[bytes] | None:
        """Read text aloud. With barge-in on, returns what the user said over it (to continue)."""
        if not text:
            return None
        self.set_state("speaking", text=text)
        wav = self.v.speak(self.kurl, text, self.voice_name, self.kokoro_lang)
        self.hush.clear()
        emit(event="spoken", seconds=round((len(wav) - 44) / 48000, 2))
        if self.args.mute and mic is None:
            return None
        listen = mic is not None and self.barge and self.mode == "auto"
        if mic and not listen:
            mic.muted.set()                  # don't hear ourselves
        if mic:
            mic.drain()
        started: list = []
        player = threading.Thread(target=lambda: None if self.args.mute else play(wav, self.hush, started), daemon=True)
        player.start()
        seed = None
        try:
            while player.is_alive() or (self.args.mute and not seed and self._mute_until(wav, started)):
                if not listen:
                    player.join(0.1)
                    continue
                try:
                    frame = mic.q.get(timeout=0.1)
                except queue.Empty:
                    continue
                if not started:
                    started.append(time.time())
                if not hasattr(self.barger, "env") or self.barger.start != started[0]:
                    self.barger.arm(wav, started[0])
                if self.barger.feed(frame, time.time(), self.floor):
                    self.hush.set()
                    seed = list(self.barger.recent)
                    emit(event="barge_in", coupling=round(self.barger.coupling or 0, 4))
                    break
            player.join(2)
        finally:
            if mic:
                if not seed:
                    time.sleep(0.25)         # room echo
                    mic.drain()
                mic.muted.clear()
        return seed

    def _mute_until(self, wav: bytes, started: list) -> bool:
        """--mute tests: pretend the answer is playing for as long as it lasts."""
        if not started:
            started.append(time.time())
        return time.time() - started[0] < (len(wav) - 44) / 48000

    def start_engines(self):
        self.set_state("starting")
        kp, self.kurl = self.v.start_kokoro()
        self.procs.append(kp)
        wp, self.wurl = self.v.start_whisper(self.whisper_lang, self.v.settings()["stt_device"])
        self.procs.append(wp)
        emit(event="pids", whisper=wp.pid, kokoro=kp.pid)

    def _listen_working(self, mic: Mic | None, ep: "Endpointer", rec: list, seconds: float) -> bytes | None:
        """While OpenCode works: collect what the user says (endpointing, or the PTT button)."""
        end = time.time() + seconds
        while time.time() < end and not self.stop.is_set():
            if mic is None:
                time.sleep(max(0.0, end - time.time()))
                return None
            try:
                frame = mic.q.get(timeout=0.1)
            except queue.Empty:
                frame = None
            if self.mode == "ptt":
                if self.ptt_on.is_set() and frame is not None:
                    rec.append(frame)
                elif not self.ptt_on.is_set() and rec:
                    pcm = b"".join(rec)
                    rec.clear()
                    if len(pcm) >= FRAME * 2 * 20:
                        return pcm
                continue
            if frame is not None and self.barge:
                pcm = ep.feed(frame)
                if pcm is not None:
                    return pcm
        return None

    def ask_opencode(self, text: str, mic: Mic | None = None) -> str:
        info = service_info()
        if not info:
            raise RuntimeError("OpenCode's service isn't running: start OpenCode first")
        oc = OpenCode(info)
        sess = oc.pick(self.args.session)
        emit(event="session", id=sess["id"], title=sess["title"], directory=sess["directory"])
        since = time.time() * 1000
        oc.send(sess["id"], text)
        self.set_state("working", session=sess["title"])
        started, told, stopped, t0 = False, False, False, time.time()
        ep, rec = Endpointer(), []
        ep.floor = self.floor
        while not self.stop.is_set():
            pcm = self._listen_working(mic, ep, rec, 0.7)
            if pcm is not None:
                said = self.v.transcribe(self.wurl, to_wav(pcm))
                if is_stop(said, self.lang):
                    emit(event="heard", text=said, action="interrupt")
                    oc.interrupt(sess["id"])
                    stopped = True
                elif worth_sending(said):
                    emit(event="heard", text=said, action="steer")
                    oc.send(sess["id"], said)         # OpenCode adds it to the work in progress
                else:
                    emit(event="ignored", text=said)
                if mic:
                    mic.drain()
                self.set_state("working", session=sess["title"])
            if oc.running(sess["id"]):
                started = True
                if not told and oc.waiting_for_user(sess["id"]):
                    told = True
                    if mic:
                        mic.muted.set()
                    self.say(self.say_txt["permission"], None)
                    if mic:
                        mic.drain()
                        mic.muted.clear()
                    self.set_state("working", session=sess["title"])
                continue
            if started or stopped or time.time() - t0 > 8:
                break
        if self.stop.is_set():
            return ""
        if stopped:
            return self.say_txt["stopped"]
        reply, outcome = oc.reply_after(sess["id"], since)
        emit(event="reply", text=reply, outcome=outcome)
        if outcome == "failed" and not reply:
            return self.say_txt["failed"]
        return spoken(reply) or self.say_txt["done"]

    def handle(self, pcm: bytes, mic: Mic | None) -> list[bytes] | None:
        """One turn. Returns what the user started saying over the answer, if anything."""
        self.set_state("transcribing")
        text = self.v.transcribe(self.wurl, to_wav(pcm))
        if mic:
            mic.drain()
        if not worth_sending(text):
            emit(event="ignored", text=text)
            return None
        emit(event="heard", text=text)
        answer = self.ask_opencode(text, mic)
        if answer and not self.stop.is_set():
            return self.say(answer, mic)
        return None

    # push-to-talk: "down"/"up" (hold) or "toggle" (press once to start, again to send)
    def ptt(self, action: str) -> None:
        if action == "toggle":
            action = "up" if self.ptt_on.is_set() else "down"
        if action == "down":
            if self.state == "speaking":
                self.hush.set()                  # talking over the answer stops it
            elif self.state not in ("listening", "speaking", "working"):
                emit(event="busy", state=self.state)
                return
            self.ptt_on.set()
            emit(event="state", state="recording")
        elif self.ptt_on.is_set():
            self.ptt_on.clear()

    def set_mode(self, mode: str) -> None:
        if mode in ("auto", "ptt") and mode != self.mode:
            self.mode = mode
            self.ptt_on.clear()
            emit(event="mode", mode=mode)

    def _turn(self, pcm: bytes, mic: Mic) -> list[bytes] | None:
        seed = None
        try:
            seed = self.handle(pcm, mic)
        except Exception as e:
            emit(event="error", message=str(e))
        finally:
            mic.muted.clear()
            if not seed:
                mic.drain()
        if seed:
            self.set_state("listening")
            return seed
        if not self.stop.is_set():
            self.set_state("listening")
            if self.ptt_on.is_set():             # pressed again while it was speaking
                emit(event="state", state="recording")
        return None

    def run_mic(self):
        mic = Mic(self.args.device)
        emit(event="mic", rate=mic.rate)
        ep = Endpointer()
        if self.mode == "auto":
            self.say(self.say_txt["ready"], mic)
        self.set_state("listening")
        pre: list[bytes] = []
        rec: list[bytes] | None = None
        max_frames = 60 * 1000 // FRAME_MS
        try:
            while not self.stop.is_set():
                try:
                    frame = mic.q.get(timeout=0.3)
                except queue.Empty:
                    frame = None
                if self.mode == "ptt":
                    if self.ptt_on.is_set() and frame is not None:
                        if rec is None:
                            rec = list(pre)      # keep 300 ms from before the press
                        rec.append(frame)
                        if len(rec) >= max_frames:
                            self.ptt_on.clear()
                    elif not self.ptt_on.is_set() and rec is not None:
                        pcm, rec = b"".join(rec), None
                        if len(pcm) >= FRAME * 2 * (400 // FRAME_MS + 10):
                            self._turn(pcm, mic)
                        else:
                            self.set_state("listening")
                    if frame is not None:
                        pre = (pre + [frame])[-10:]
                    continue
                rec = None
                if frame is None:
                    continue
                pcm = ep.feed(frame)
                self.floor = ep.floor
                if pcm is not None:
                    seed = self._turn(pcm, mic)
                    ep.reset()
                    if seed:                     # the user talked over the answer: keep listening to it
                        ep.talking, ep.buf, ep.quiet = True, list(seed), 0
        finally:
            mic.close()

    def run_file(self, path: str):
        """Test mode: feed a WAV file through the same endpointing instead of the microphone."""
        with wave.open(path) as w:
            pcm = resample(w.readframes(w.getnframes()), w.getframerate())
        pcm = bytes(FRAME * 2 * 20) + pcm + bytes(FRAME * 2 * 40)
        ep = Endpointer()
        for i in range(0, len(pcm) - FRAME * 2 + 1, FRAME * 2):
            out = ep.feed(pcm[i:i + FRAME * 2])
            if out:
                self.handle(out, None)

    def close(self):
        self.stop.set()
        self.hush.set()
        for p in self.procs:
            if p.poll() is None:
                p.terminate()
        for p in self.procs:
            try:
                p.wait(5)
            except Exception:
                p.kill()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="llama-launcher --voice")
    p.add_argument("--voice", action="store_true")
    p.add_argument("--session", default="auto")
    p.add_argument("--language")
    p.add_argument("--device", default=None)
    p.add_argument("--barge", choices=["on", "off"], default="on", help="talk over the answer to stop it")
    p.add_argument("--mode", choices=["auto", "ptt"], default="auto", help="auto: always listening; ptt: push to talk")
    p.add_argument("--from-wav", help="test: use this WAV instead of the microphone")
    p.add_argument("--no-opencode", action="store_true", help="test: answer by reading back what was heard")
    p.add_argument("--mute", action="store_true", help="test: make the speech but don't play it")
    a = p.parse_args(argv)
    if sys.stdout is None:          # windowed builds (pythonw, PyInstaller --windowed)
        sys.stdout = os.fdopen(1, "w", encoding="utf-8")
    if sys.stdin is None:
        sys.stdin = os.fdopen(0, "r", encoding="utf-8")
    v = Voice(a)
    if a.no_opencode:
        v.ask_opencode = lambda text, mic=None: text                  # type: ignore[method-assign]

    def watch_stdin():
        for line in sys.stdin:
            cmd = line.strip()
            if cmd == "stop":
                break
            if cmd == "hush":
                v.hush.set()
            elif cmd.startswith("ptt-"):
                v.ptt(cmd[4:])
            elif cmd.startswith("mode "):
                v.set_mode(cmd[5:])
            elif cmd.startswith("barge "):
                v.barge = cmd[6:] == "on"
                emit(event="barge", on=v.barge)
        v.stop.set()
        v.hush.set()

    if not a.from_wav:
        threading.Thread(target=watch_stdin, daemon=True).start()
    try:
        v.start_engines()
        if a.from_wav:
            v.run_file(a.from_wav)
        else:
            v.run_mic()
    except Exception as e:
        emit(event="error", message=str(e), fatal=True)
        return 1
    finally:
        v.close()
        emit(event="state", state="stopped")
    return 0
