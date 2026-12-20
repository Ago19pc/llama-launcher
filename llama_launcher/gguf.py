"""Read model details from a GGUF file header (no dependencies).

Only the header is read: metadata key/values and the tensor table. Large arrays
(the tokenizer vocabulary) are skipped, never loaded.
"""

from __future__ import annotations

import json
import re
import struct
import threading
from pathlib import Path

# value types
UINT8, INT8, UINT16, INT16, UINT32, INT32, FLOAT32, BOOL, STRING, ARRAY, UINT64, INT64, FLOAT64 = range(13)
SCALAR = {UINT8: "<B", INT8: "<b", UINT16: "<H", INT16: "<h", UINT32: "<I", INT32: "<i",
          FLOAT32: "<f", BOOL: "<?", UINT64: "<Q", INT64: "<q", FLOAT64: "<d"}
SIZE = {t: struct.calcsize(f) for t, f in SCALAR.items()}

# llama_ftype -> name, for files whose name doesn't say the quantization
FILE_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1", 10: "Q2_K",
    11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S",
    17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS",
    23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S",
    29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16", 36: "TQ1_0", 37: "TQ2_0", 38: "MXFP4",
}
QUANT_IN_NAME = re.compile(
    r"(?:^|[-_.])((?:UD-)?(?:I?Q\d(?:_[A-Z0-9]+)*|BF16|F16|F32|MXFP4(?:_MOE)?|TQ\d_\d))(?=[-_.]|$)",
    re.IGNORECASE)

# keys copied as they are (with "{arch}" replaced by the architecture)
WANTED = {
    "general.architecture", "general.name", "general.basename", "general.size_label",
    "general.finetune", "general.file_type", "general.quantized_by", "general.license",
    "{arch}.context_length", "{arch}.block_count", "{arch}.embedding_length",
    "{arch}.attention.head_count", "{arch}.attention.head_count_kv",
    "{arch}.attention.key_length", "{arch}.attention.value_length",
    "{arch}.attention.sliding_window", "{arch}.expert_count", "{arch}.expert_used_count",
    "clip.has_vision_encoder", "clip.has_audio_encoder", "clip.projector_type",
    "split.count",
}


class GGUFError(Exception):
    pass


class _Reader:
    def __init__(self, f):
        self.f = f

    def unpack(self, fmt):
        n = struct.calcsize(fmt)
        data = self.f.read(n)
        if len(data) != n:
            raise GGUFError("unexpected end of file")
        return struct.unpack(fmt, data)[0]

    def string(self, keep=True):
        n = self.unpack("<Q")
        if n > 1 << 30:
            raise GGUFError("corrupt string length")
        if not keep:
            self.f.seek(n, 1)
            return None
        return self.f.read(n).decode("utf-8", errors="replace")

    def value(self, vtype, keep=True):
        if vtype in SCALAR:
            return self.unpack(SCALAR[vtype])
        if vtype == STRING:
            return self.string(keep)
        if vtype == ARRAY:
            etype = self.unpack("<I")
            count = self.unpack("<Q")
            if etype in SIZE and not keep:
                self.f.seek(SIZE[etype] * count, 1)
                return None
            if not keep or count > 4096:
                for _ in range(count):
                    self.value(etype, keep=False)
                return None
            return [self.value(etype) for _ in range(count)]
        raise GGUFError(f"unknown value type {vtype}")


def read_gguf(path: str | Path) -> dict:
    """Return a small dict of model details. Raises GGUFError on bad files."""
    path = Path(path)
    kv: dict = {}
    has_template = False
    params = 0
    with open(path, "rb") as f:
        r = _Reader(f)
        if f.read(4) != b"GGUF":
            raise GGUFError("not a GGUF file")
        version = r.unpack("<I")
        if version < 2:
            raise GGUFError(f"GGUF version {version} is too old")
        n_tensors = r.unpack("<Q")
        n_kv = r.unpack("<Q")
        arch = None
        for _ in range(n_kv):
            key = r.string()
            vtype = r.unpack("<I")
            generic = key.replace(f"{arch}.", "{arch}.", 1) if arch else key
            if key == "tokenizer.chat_template":
                has_template = True
                r.value(vtype, keep=False)
                continue
            keep = key in WANTED or generic in WANTED or key.startswith("general.architecture")
            val = r.value(vtype, keep=keep)
            if keep:
                kv[generic] = val
                if key == "general.architecture":
                    arch = val
        # tensor table: count parameters
        for _ in range(n_tensors):
            r.string(keep=False)
            n_dims = r.unpack("<I")
            count = 1
            for _ in range(n_dims):
                count *= r.unpack("<Q")
            r.unpack("<I")  # type
            r.unpack("<Q")  # offset
            params += count

    g = lambda k: kv.get(k)  # noqa: E731
    head_kv = g("{arch}.attention.head_count_kv")
    if isinstance(head_kv, list):
        head_kv = max(head_kv) if head_kv else None
    quant = None
    m = QUANT_IN_NAME.search(path.stem.split("-00001-of-")[0])
    if m:
        quant = m.group(1).upper().replace("UD-", "UD-")
    elif g("general.file_type") in FILE_TYPES:
        quant = FILE_TYPES[g("general.file_type")]
    is_projector = g("general.architecture") == "clip"
    return {
        "arch": g("general.architecture"),
        "name": g("general.name"),
        "basename": g("general.basename"),
        "finetune": g("general.finetune"),
        "size_label": g("general.size_label"),
        "quant": quant,
        "quantized_by": g("general.quantized_by"),
        "license": g("general.license"),
        "context_length": g("{arch}.context_length"),
        "layers": g("{arch}.block_count"),
        "embedding": g("{arch}.embedding_length"),
        "heads": g("{arch}.attention.head_count") if not isinstance(g("{arch}.attention.head_count"), list) else None,
        "heads_kv": head_kv,
        "sliding_window": g("{arch}.attention.sliding_window"),
        "experts": g("{arch}.expert_count"),
        "experts_used": g("{arch}.expert_used_count"),
        "params": params if not g("split.count") or g("split.count") == 1 else None,
        "split_count": g("split.count"),
        "chat_template": has_template,
        "projector": is_projector,
        "vision": bool(g("clip.has_vision_encoder")),
        "audio": bool(g("clip.has_audio_encoder")),
    }


class MetaCache:
    """Caches read_gguf results on disk, keyed by path + size + mtime."""

    def __init__(self, cache_file: Path):
        self.cache_file = cache_file
        self.lock = threading.Lock()
        try:
            self.data = json.loads(cache_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.data = {}

    def get(self, path: str) -> dict | None:
        p = Path(path)
        try:
            st = p.stat()
        except OSError:
            return None
        stamp = f"{st.st_size}:{int(st.st_mtime)}"
        with self.lock:
            hit = self.data.get(str(p))
            if hit and hit.get("stamp") == stamp:
                return hit["meta"]
        try:
            meta = read_gguf(p)
        except (GGUFError, OSError) as e:
            meta = {"error": str(e)}
        with self.lock:
            self.data[str(p)] = {"stamp": stamp, "meta": meta}
            # forget files that no longer exist
            self.data = {k: v for k, v in self.data.items() if Path(k).exists()}
            try:
                self.cache_file.parent.mkdir(parents=True, exist_ok=True)
                self.cache_file.write_text(json.dumps(self.data), encoding="utf-8")
            except OSError:
                pass
        return meta


def human_params(n: int | None) -> str | None:
    if not n:
        return None
    for unit, div in (("T", 1e12), ("B", 1e9), ("M", 1e6)):
        if n >= div:
            v = n / div
            return f"{v:.0f}{unit}" if v >= 100 else f"{v:.1f}{unit}".replace(".0" + unit, unit)
    return str(n)
