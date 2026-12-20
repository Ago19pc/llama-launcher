"""Search Hugging Face for GGUF models and download them (resumable, cancellable)."""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

from . import __version__
from .gguf import QUANT_IN_NAME

HF = "https://huggingface.co"
SPLIT = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
CHUNK = 1 << 20


def _token() -> str | None:
    """A Hugging Face token for gated/private repos, if the user has one."""
    for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if os.environ.get(var):
            return os.environ[var].strip()
    p = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "token"
    try:
        return p.read_text().strip() or None
    except OSError:
        return None


def _request(url: str, headers: dict | None = None) -> urllib.request.Request:
    h = {"User-Agent": f"llama-launcher/{__version__}"}
    host = urllib.parse.urlparse(url).hostname or ""
    tok = _token() if host == "huggingface.co" or host.endswith(".huggingface.co") else None
    if tok:  # the Hugging Face token is only ever sent to Hugging Face
        h["Authorization"] = f"Bearer {tok}"
    h.update(headers or {})
    return urllib.request.Request(url, headers=h)


def _get_json(url: str):
    try:
        with urllib.request.urlopen(_request(url), timeout=20) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise RuntimeError("This repository is gated or private. Accept its license on huggingface.co "
                               "and set HF_TOKEN (or log in with `hf auth login`).") from e
        if e.code == 404:
            raise RuntimeError("Repository not found") from e
        raise RuntimeError(f"Hugging Face answered {e.code}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"Can't reach Hugging Face: {e.reason}") from e


def search(query: str, limit: int = 30) -> list[dict]:
    query = query.strip()
    if "huggingface.co/" in query:  # pasted URL
        query = query.split("huggingface.co/", 1)[1].strip("/")
        query = "/".join(query.split("/")[:2])
    params = urllib.parse.urlencode({"search": query, "filter": "gguf", "sort": "downloads",
                                     "direction": -1, "limit": limit})
    data = _get_json(f"{HF}/api/models?{params}")
    return [{"id": m["id"], "downloads": m.get("downloads", 0), "likes": m.get("likes", 0),
             "pipeline": m.get("pipeline_tag")} for m in data]


def list_files(repo: str) -> dict:
    """GGUF files of a repo, with split files grouped into one entry."""
    data = _get_json(f"{HF}/api/models/{urllib.parse.quote(repo, safe='/')}/tree/main?recursive=true")
    groups: dict[str, dict] = {}
    projectors = []
    for item in data:
        if item.get("type") != "file" or not item["path"].lower().endswith(".gguf"):
            continue
        path = item["path"]
        size = (item.get("lfs") or {}).get("size") or item.get("size") or 0
        name = path.rsplit("/", 1)[-1]
        if "mmproj" in name.lower():
            projectors.append({"path": path, "size": size, "name": name})
            continue
        key = SPLIT.sub(".gguf", path)
        g = groups.setdefault(key, {"key": key, "files": [], "size": 0,
                                    "name": SPLIT.sub(".gguf", name)})
        g["files"].append(path)
        g["size"] += size
    out = []
    for g in groups.values():
        g["files"].sort()
        stem = g["name"].rsplit(".", 1)[0]
        m = QUANT_IN_NAME.search(stem) or QUANT_IN_NAME.search(g["key"].rsplit(".", 1)[0].replace("/", "-"))
        g["quant"] = m.group(1).upper() if m else None
        low = g["key"].lower()
        g["assistant"] = any(w in low for w in ("mtp", "assistant", "draft", "eagle"))
        g["parts"] = len(g["files"])
        out.append(g)
    out.sort(key=lambda g: g["size"])
    # preferred projector first: F16, then BF16, then the rest
    projectors.sort(key=lambda p: (0 if "f16" in p["name"].lower() and "bf16" not in p["name"].lower()
                                   else 1 if "bf16" in p["name"].lower() else 2, p["size"]))
    return {"repo": repo, "models": out, "projectors": projectors}


class DownloadManager:
    def __init__(self, on_complete=None):
        self.jobs: dict[str, dict] = {}
        self.lock = threading.Lock()
        self.on_complete = on_complete  # callback(job) after all files are in place

    def start(self, repo: str, files: list[str], dest: Path, extra: dict | None = None) -> str:
        """Download files of a Hugging Face repo into dest (folders inside the repo are flattened)."""
        sizes = list_files(repo)
        known = {p["path"]: p["size"] for p in sizes["projectors"]}
        for g in sizes["models"]:
            for f in g["files"]:
                known[f] = g["size"] / len(g["files"])  # parts are roughly equal; refined while downloading
        items = [{"url": f"{HF}/{repo}/resolve/main/{urllib.parse.quote(f)}",
                  "name": f.rsplit("/", 1)[-1], "size": known.get(f, 0)} for f in files]
        return self.start_urls(items, dest, dict(extra or {}, kind=(extra or {}).get("kind", "hf")), label=repo)

    def start_urls(self, items: list[dict], dest: Path, extra: dict | None = None, label: str = "") -> str:
        """Download [{url, name, size}] into dest. extra is handed to on_complete."""
        total = int(sum(i.get("size") or 0 for i in items))
        dest.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(dest).free
        already = sum((dest / i["name"]).stat().st_size for i in items if (dest / i["name"]).exists())
        if total - already > free - 512 * 2**20:
            raise RuntimeError(f"Not enough disk space: needs {(total - already) / 2**30:.1f} GB, "
                               f"{free / 2**30:.1f} GB free")
        job_id = uuid.uuid4().hex[:8]
        job = {"id": job_id, "repo": label, "items": items, "dest": str(dest), "total": total,
               "done": 0, "speed": 0.0, "state": "downloading", "error": None, "current": None,
               "cancel": False, "started": time.time(), "extra": extra or {}}
        with self.lock:
            self.jobs[job_id] = job
        threading.Thread(target=self._run, args=(job,), daemon=True).start()
        return job_id

    def cancel(self, job_id: str) -> None:
        job = self.jobs.get(job_id)
        if job:
            job["cancel"] = True

    def dismiss(self, job_id: str) -> None:
        with self.lock:
            job = self.jobs.get(job_id)
            if job and job["state"] in ("done", "error", "cancelled"):
                del self.jobs[job_id]

    def status(self) -> list[dict]:
        with self.lock:
            return [{k: v for k, v in j.items() if k != "cancel"} for j in self.jobs.values()]

    def active(self) -> bool:
        return any(j["state"] == "downloading" for j in self.jobs.values())

    # ------------------------------------------------------------- worker
    def _run(self, job: dict) -> None:
        dest = Path(job["dest"])
        done_before = 0
        try:
            for item in job["items"]:
                name = item["name"]
                job["current"] = name
                final = dest / name
                if final.exists():
                    done_before += final.stat().st_size
                    job["done"] = done_before
                    continue
                part = final.with_name(final.name + ".part")
                done_before += self._fetch(job, item["url"], part, done_before)
                os.replace(part, final)
            job["current"] = None
            if self.on_complete:
                job["state"] = "installing"
                try:
                    job["result"] = self.on_complete(job)
                except Exception as e:
                    job["state"] = "error"
                    job["error"] = str(e)
                    return
            job["state"] = "done"
        except _Cancelled:
            job["state"] = "cancelled"
        except Exception as e:
            job["state"] = "error"
            job["error"] = str(e)
        job["speed"] = 0.0

    def _fetch(self, job: dict, url: str, part: Path, done_before: int) -> int:
        have = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            resp = urllib.request.urlopen(_request(url, headers), timeout=30)
        except urllib.error.HTTPError as e:
            if e.code == 416:  # already complete
                return have
            if e.code in (401, 403):
                raise RuntimeError("Gated repository: accept its license on huggingface.co and set HF_TOKEN") from e
            raise RuntimeError(f"Download failed: HTTP {e.code}") from e
        with resp:
            if have and resp.status != 206:
                have = 0  # server ignored the range: start over
            length = resp.headers.get("Content-Length")
            if length:
                size = have + int(length)
                # refine the job total with the real size of this file
                job["total"] = max(job["total"], done_before + size)
            mode = "ab" if have else "wb"
            last_t, last_b = time.time(), done_before + have
            with open(part, mode) as out:
                written = have
                while True:
                    if job["cancel"]:
                        raise _Cancelled()
                    chunk = resp.read(CHUNK)
                    if not chunk:
                        break
                    out.write(chunk)
                    written += len(chunk)
                    job["done"] = done_before + written
                    now = time.time()
                    if now - last_t >= 0.5:
                        speed = (job["done"] - last_b) / (now - last_t)
                        job["speed"] = speed if not job["speed"] else 0.7 * job["speed"] + 0.3 * speed
                        last_t, last_b = now, job["done"]
        return written


class _Cancelled(Exception):
    pass
