"""How much RAM and VRAM a run will take, split by component.

The main model's numbers come from llama.cpp itself: `llama-fit-params --fit-print on`
loads only the file's header and prints, per device, the memory for the weights, the
KV cache (context) and the compute buffers, in MiB. It takes under a second.
The vision projector and the assistant model can't be measured that way, so they are
estimated from their file size. Without llama-fit-params (an old or custom build)
everything falls back to an estimate from the GGUF header.
"""

from __future__ import annotations

import os
import re
import subprocess
import threading
from pathlib import Path

from . import server

EXE = ".exe" if os.name == "nt" else ""
MIB = 2 ** 20
# compute buffers the vision encoder needs on top of its weights (measured on Gemma 4: ~200 MiB)
MMPROJ_EXTRA_MIB = 200
LINE = re.compile(r"^(\S+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$")

_cache: dict = {}
_lock = threading.Lock()


def fit_params_path(server_path: str) -> Path | None:
    p = Path(server_path).with_name("llama-fit-params" + EXE)
    return p if p.is_file() else None


def _fit_args(model: dict, s: dict) -> list[str]:
    """The llama-server arguments that change memory, in the form llama-fit-params takes."""
    args = ["-m", model["path"], "-ngl", str(s["ngl"]), "-fa", str(s["flash_attn"])]
    if s["no_kv_offload"] and not server.apple_silicon():
        args.append("-nkvo")
    if int(s["ctx"]) > 0:
        args += ["-c", str(int(s["ctx"]))]
    args += ["-fit", str(s["fit"])]
    if s["fit"] == "on":
        args += ["-fitt", str(int(s["fit_target"]))]
        if int(s["ctx"]) <= 0:
            args += ["-fitc", str(int(s["fit_ctx"]))]
    args += ["-ctk", str(s["cache_type_k"]), "-ctv", str(s["cache_type_v"]), "-np", str(int(s["parallel"]))]
    return args


def fit_print(tool: Path, model: dict, s: dict) -> list[dict]:
    """[{device, model, context, compute}] in MiB, as llama.cpp estimates them."""
    args = _fit_args(model, s)
    try:
        st = Path(model["path"]).stat()
        key = (str(tool), tuple(args), st.st_size, int(st.st_mtime))
    except OSError:
        key = None
    with _lock:
        if key in _cache:
            return _cache[key]
    r = subprocess.run([str(tool), *args, "-fitp", "on"], capture_output=True, text=True,
                       timeout=30, cwd=str(tool.parent))
    rows = []
    for line in r.stdout.splitlines():
        m = LINE.match(line.strip())
        if m:
            rows.append({"device": m[1], "model": int(m[2]), "context": int(m[3]), "compute": int(m[4])})
    if not rows:
        err = (r.stderr or "").strip().splitlines()
        raise RuntimeError(err[-1] if err else "llama-fit-params printed no estimate")
    with _lock:
        _cache[key] = rows
        if len(_cache) > 64:
            _cache.pop(next(iter(_cache)))
    return rows


def _approx_main(model: dict, s: dict) -> list[dict]:
    """Fallback without llama-fit-params: weights split by GPU layers, KV cache from the header."""
    meta = model.get("meta") or {}
    size = (model.get("size") or 0) / MIB
    layers = meta.get("layers") or 0
    ngl = str(s["ngl"]).strip().lower()
    if ngl in ("all", "auto", "", "-1", "-2") or not layers:
        gpu_share = 1.0
    else:
        try:
            gpu_share = max(0.0, min(1.0, int(ngl) / layers))
        except ValueError:
            gpu_share = 1.0
    ctx = int(s["ctx"]) if int(s["ctx"]) > 0 else (meta.get("context_length") or 4096)
    bytes_per = {"f32": 4, "f16": 2, "bf16": 2, "q8_0": 1.0625, "q5_1": 0.75, "q5_0": 0.6875,
                 "q4_1": 0.625, "q4_0": 0.5625}
    heads_kv = meta.get("heads_kv") or meta.get("heads") or 0
    head_dim = (meta.get("embedding") or 0) // (meta.get("heads") or 1) if meta.get("heads") else 0
    kv = 0.0
    if layers and heads_kv and head_dim:
        per_tok = layers * heads_kv * head_dim * (bytes_per.get(s["cache_type_k"], 2) + bytes_per.get(s["cache_type_v"], 2))
        kv = per_tok * ctx * int(s["parallel"] or 1) / MIB
    kv_on_gpu = not s["no_kv_offload"] and gpu_share > 0
    return [{"device": "GPU", "model": round(size * gpu_share), "context": round(kv if kv_on_gpu else 0), "compute": 500},
            {"device": "Host", "model": round(size * (1 - gpu_share)), "context": round(0 if kv_on_gpu else kv),
             "compute": 100}]


def estimate(server_path: str, model: dict, assistant: dict | None, settings: dict, gpu: dict | None) -> dict:
    """Segments for the RAM and VRAM bars: [{id, label, where: vram|ram, mib, how: llama.cpp|approx}]."""
    s = server.merged_settings(settings)
    unified = bool(gpu and gpu.get("unified"))
    has_gpu = bool(gpu)
    tool = fit_params_path(server_path)
    source, note = "llama.cpp", None
    rows = None
    if tool:
        try:
            rows = fit_print(tool, model, s)
        except Exception as e:
            note = f"llama-fit-params failed ({e}); showing a rougher estimate"
    if rows is None:
        rows = _approx_main(model, s)
        source = "approx"
        if not tool:
            note = "This llama.cpp build has no llama-fit-params; showing a rougher estimate"

    def where(device: str) -> str:
        if unified or not has_gpu:
            return "ram"
        return "ram" if device.lower() in ("host", "cpu") else "vram"

    segs = []
    for r in rows:
        w = where(r["device"])
        for part, label in (("model", "Model weights"), ("context", "KV cache"), ("compute", "Compute buffers")):
            if r[part] > 0:
                segs.append({"id": part, "label": label, "where": w, "mib": r[part], "how": source,
                             "device": r["device"]})

    if model.get("mmproj_path") and s["use_vision"]:
        size = (model.get("mmproj_size") or _file_size(model["mmproj_path"])) / MIB
        on_gpu = s["mmproj_offload"] and has_gpu and not unified
        segs.append({"id": "mmproj", "label": "Vision projector", "where": "vram" if on_gpu else "ram",
                     "mib": round(size + MMPROJ_EXTRA_MIB), "how": "approx"})
    if assistant and s["use_assistant"]:
        size = (assistant.get("size") or _file_size(assistant.get("path", ""))) / MIB
        on_gpu = str(s["ngld"]).strip() not in ("0",) and has_gpu and not unified
        segs.append({"id": "assistant", "label": "Assistant model", "where": "vram" if on_gpu else "ram",
                     "mib": round(size * 1.08), "how": "approx"})

    # llama-server's own code and GPU libraries in RAM (CUDA's are large: ~640 MiB measured on Linux)
    devices = " ".join(r["device"].lower() for r in rows)
    runtime = 640 if ("cuda" in devices or "rocm" in devices or "hip" in devices) else 160 if "vulkan" in devices else 60
    segs.append({"id": "runtime", "label": "Runtime libraries", "where": "ram", "mib": runtime, "how": "approx"})

    # merge same component on the same bar (several GPUs, or Host + Metal on a Mac)
    merged: dict = {}
    for sg in segs:
        k = (sg["id"], sg["where"])
        if k in merged:
            merged[k]["mib"] += sg["mib"]
        else:
            merged[k] = dict(sg)
    return {"segments": list(merged.values()), "source": source, "note": note,
            "fit": s["fit"] == "on", "unified": unified, "has_gpu": has_gpu}


def _file_size(path: str) -> int:
    try:
        return Path(path).stat().st_size
    except OSError:
        return 0


def process_vram_mib() -> dict[int, int]:
    """{pid: MiB of VRAM} for processes using an NVIDIA GPU."""
    import shutil
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {}
    try:
        out = subprocess.run([smi, "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=3).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    res: dict[int, int] = {}
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            res[int(parts[0])] = res.get(int(parts[0]), 0) + int(parts[1])
    return res


