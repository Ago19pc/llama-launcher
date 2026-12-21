"""Kokoro text-to-speech engine for Llama Launcher.

A small local HTTP server around kokoro-onnx, frozen into one program per OS by
.github/workflows/kokoro-engine.yml so users don't need Python.

    kokoro-engine --model kokoro-v1.0.int8.onnx --voices voices-v1.0.bin --port 8179
        GET  /health  -> {"ok": true, "version": ..., "voices": [...]}
        POST /tts     {"text": "...", "voice": "af_heart", "lang": "en-us", "speed": 1.0} -> audio/wav

    kokoro-engine --model ... --voices ... --say "Hello" --voice af_heart --lang en-us --out hello.wav

It listens on 127.0.0.1 only.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

VERSION = "1.0.0"
MAX_TEXT = 5000


def load(model: str, voices: str):
    from kokoro_onnx import Kokoro
    return Kokoro(model, voices)


def synth_wav(kokoro, lock, text: str, voice: str, lang: str, speed: float) -> bytes:
    import numpy as np
    with lock:   # onnxruntime sessions are not meant to be shared across threads
        samples, rate = kokoro.create(text, voice=voice, speed=speed, lang=lang)
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def serve(kokoro, host: str, port: int) -> None:
    lock = threading.Lock()
    voices = sorted(kokoro.get_voices())

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            sys.stderr.write("kokoro: " + (fmt % args) + "\n")

        def _json(self, code: int, obj) -> None:
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                return self._json(200, {"ok": True, "version": VERSION, "voices": voices})
            self._json(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/tts":
                return self._json(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(min(n, 1 << 20)) or b"{}")
                text = str(req.get("text") or "").strip()[:MAX_TEXT]
                voice = str(req.get("voice") or "af_heart")
                if not text:
                    raise ValueError("text is empty")
                if voice not in voices:
                    raise ValueError(f"unknown voice {voice}")
                t = time.time()
                data = synth_wav(kokoro, lock, text, voice, str(req.get("lang") or "en-us"),
                                 float(req.get("speed") or 1.0))
            except Exception as e:
                return self._json(400, {"error": str(e)})
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Synth-Seconds", f"{time.time() - t:.3f}")
            self.end_headers()
            self.wfile.write(data)

    httpd = ThreadingHTTPServer((host, port), Handler)
    print(f"kokoro-engine {VERSION} listening on http://{host}:{port}", flush=True)
    httpd.serve_forever()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="kokoro-engine", description="Kokoro text-to-speech for Llama Launcher")
    p.add_argument("--model", required=False)
    p.add_argument("--voices", required=False)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8179)
    p.add_argument("--say", help="speak this text once and exit (needs --out)")
    p.add_argument("--voice", default="af_heart")
    p.add_argument("--lang", default="en-us")
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--out")
    p.add_argument("--version", action="store_true")
    a = p.parse_args(argv)
    if a.version:
        print(f"kokoro-engine {VERSION}")
        return 0
    if not a.model or not a.voices:
        p.error("--model and --voices are required")
    if a.host not in ("127.0.0.1", "localhost", "::1"):
        p.error("kokoro-engine only listens on this computer (127.0.0.1)")
    kokoro = load(a.model, a.voices)
    if a.say:
        if not a.out:
            p.error("--say needs --out")
        with open(a.out, "wb") as f:
            f.write(synth_wav(kokoro, threading.Lock(), a.say, a.voice, a.lang, a.speed))
        return 0
    serve(kokoro, a.host, a.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
