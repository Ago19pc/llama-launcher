"""Streams chat replies from the running llama-server for the built-in chat."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
import uuid


class ChatStream:
    def __init__(self, port: int, messages: list, options: dict | None = None):
        self.id = uuid.uuid4().hex[:8]
        self.port = port
        self.messages = messages
        self.options = options or {}
        self.content = ""
        self.reasoning = ""
        self.done = False
        self.error: str | None = None
        self.timings: dict | None = None
        self.finish_reason: str | None = None
        self.started = time.time()
        self._stop = False
        self._resp = None
        threading.Thread(target=self._run, daemon=True).start()

    def stop(self):
        self._stop = True
        try:
            if self._resp is not None:
                self._resp.close()
        except Exception:
            pass

    def _run(self):
        body = {"messages": self.messages, "stream": True,
                "stream_options": {"include_usage": True}, **self.options}
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            data=json.dumps(body).encode(), method="POST",
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
        try:
            self._resp = urllib.request.urlopen(req, timeout=600)
            for raw in self._resp:
                if self._stop:
                    break
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except ValueError:
                    continue
                if "error" in chunk:
                    self.error = chunk["error"].get("message") if isinstance(chunk["error"], dict) else str(chunk["error"])
                    break
                if chunk.get("timings"):
                    self.timings = chunk["timings"]
                for ch in chunk.get("choices") or []:
                    delta = ch.get("delta") or {}
                    if delta.get("reasoning_content"):
                        self.reasoning += delta["reasoning_content"]
                    if delta.get("content"):
                        self.content += delta["content"]
                    if ch.get("finish_reason"):
                        self.finish_reason = ch["finish_reason"]
        except urllib.error.HTTPError as e:
            try:
                detail = json.loads(e.read()).get("error", {})
                self.error = detail.get("message") if isinstance(detail, dict) else str(detail)
            except Exception:
                self.error = f"HTTP {e.code}"
        except Exception as e:
            if not self._stop:
                self.error = str(e)
        finally:
            self.done = True

    def snapshot(self, content_from: int = 0, reasoning_from: int = 0) -> dict:
        return {
            "content": self.content[content_from:], "content_len": len(self.content),
            "reasoning": self.reasoning[reasoning_from:], "reasoning_len": len(self.reasoning),
            "done": self.done, "error": self.error, "timings": self.timings,
            "finish_reason": self.finish_reason, "stopped": self._stop,
        }


class ChatManager:
    def __init__(self):
        self.streams: dict[str, ChatStream] = {}

    def start(self, port: int, messages: list, options: dict | None = None) -> str:
        # only one reply at a time: stop anything still running
        for s in self.streams.values():
            if not s.done:
                s.stop()
        self.streams = {k: v for k, v in self.streams.items() if not v.done}
        s = ChatStream(port, messages, options)
        self.streams[s.id] = s
        return s.id

    def poll(self, sid: str, content_from: int, reasoning_from: int) -> dict | None:
        s = self.streams.get(sid)
        return s.snapshot(content_from, reasoning_from) if s else None

    def stop(self, sid: str) -> None:
        s = self.streams.get(sid)
        if s:
            s.stop()
