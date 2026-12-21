"""Config files: where they live, loading, saving and validation."""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path

from . import gguf

APP_NAME = "llama-launcher"
PACKAGE_DIR = Path(__file__).resolve().parent
EXAMPLES_DIR = PACKAGE_DIR / "examples"

SERVER_BINARY_DEFAULT = "build/bin/llama-server" + (".exe" if os.name == "nt" else "")


PROJECT_DIR = PACKAGE_DIR.parent
APP_TITLE = "Llama Launcher"


def build_info() -> dict:
    """How this copy was packaged: {"kind": "appimage"|"exe"|"macapp"|"deb"} or {} when run from source.

    The release builds write llama_launcher/_build.json; a git checkout or ZIP has none.
    """
    try:
        return json.loads((PACKAGE_DIR / "_build.json").read_text())
    except (OSError, ValueError):
        return {}


def installed() -> bool:
    """Packaged builds keep settings in the usual per-user folders; source copies use the project folder."""
    import sys
    return bool(getattr(sys, "frozen", False) or build_info().get("kind"))


def _user_dirs() -> tuple[Path, Path]:
    """(config folder, data folder) in the classic place for each OS."""
    import sys
    home = Path.home()
    if os.name == "nt":
        roaming = Path(os.environ.get("APPDATA") or home / "AppData" / "Roaming")
        local = Path(os.environ.get("LOCALAPPDATA") or home / "AppData" / "Local")
        return roaming / APP_TITLE, local / APP_TITLE
    if sys.platform == "darwin":
        d = home / "Library" / "Application Support" / APP_TITLE
        return d, d
    cfg = Path(os.environ.get("XDG_CONFIG_HOME") or home / ".config") / APP_NAME
    data = Path(os.environ.get("XDG_DATA_HOME") or home / ".local" / "share") / APP_NAME
    return cfg, data


def config_dir() -> Path:
    """Settings: config/ in the project folder, or the OS's config folder for installed builds."""
    override = os.environ.get("LLAMA_LAUNCHER_CONFIG_DIR")
    if override:
        return Path(override).expanduser()
    return _user_dirs()[0] if installed() else PROJECT_DIR / "config"


def data_dir() -> Path:
    """Downloaded programs (engines/): the project folder, or the OS's data folder for installed builds."""
    override = os.environ.get("LLAMA_LAUNCHER_DATA_DIR")
    if override:
        return Path(override).expanduser()
    return _user_dirs()[1] if installed() else PROJECT_DIR


def models_file() -> Path:
    return config_dir() / "models.json"


def configs_file() -> Path:
    return config_dir() / "configurations.json"


def state_file() -> Path:
    return config_dir() / "state.json"


def logs_dir() -> Path:
    return config_dir() / "logs"


_meta_cache: gguf.MetaCache | None = None


def model_meta(path: str) -> dict | None:
    """Details read from the GGUF header, cached in config/gguf-cache.json."""
    global _meta_cache
    if _meta_cache is None or _meta_cache.cache_file.parent != config_dir():
        _meta_cache = gguf.MetaCache(config_dir() / "gguf-cache.json")
    return _meta_cache.get(path)


def expand(path: str | os.PathLike, base: Path | None = None) -> Path:
    """Expand ~ and env vars; resolve relative paths against base."""
    p = Path(os.path.expandvars(os.path.expanduser(str(path))))
    if not p.is_absolute() and base is not None:
        p = base / p
    return p


def read_json(path: Path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return default


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)


# --------------------------------------------------------------------- models

def setup_needed() -> bool:
    return not models_file().exists()


def guess_paths() -> dict:
    """Sensible defaults for the first-run setup screen."""
    home = Path.home()
    llama = home / "llama.cpp"
    which = shutil.which("llama-server")
    if not (llama / SERVER_BINARY_DEFAULT).exists() and which:
        # llama-server installed system-wide (brew, package manager...)
        return {"llama_cpp_dir": str(Path(which).parent),
                "server_binary": Path(which).name,
                "models_dir": str(home / "llm-models")}
    return {"llama_cpp_dir": str(llama),
            "server_binary": SERVER_BINARY_DEFAULT,
            "models_dir": str(home / "llm-models")}


def create_config(llama_cpp_dir: str, server_binary: str, models_dir: str) -> None:
    """First run: write models.json (empty model list) and an empty configurations.json."""
    data = read_json(models_file(), None) or {"models": []}
    data["llama_cpp_dir"] = llama_cpp_dir
    data["server_binary"] = server_binary or SERVER_BINARY_DEFAULT
    data["models_dir"] = models_dir
    # keep the paths at the top of the file for readability
    ordered = {k: data[k] for k in ("llama_cpp_dir", "server_binary", "models_dir")}
    ordered.update({k: v for k, v in data.items() if k not in ordered})
    write_json(models_file(), ordered)
    if not configs_file().exists():
        write_json(configs_file(), [])
    expand(models_dir).mkdir(parents=True, exist_ok=True)


def load_models() -> dict:
    """Load models.json and annotate each entry with file info and problems.

    Never raises for bad content: problems are returned so the UI can show them.
    """
    path = models_file()
    result = {"path": str(path), "error": None, "llama_cpp_dir": "", "server_binary": "",
              "server_path": "", "server_found": False, "models_dir": "", "models": []}
    try:
        data = read_json(path, None)
    except json.JSONDecodeError as e:
        result["error"] = f"models.json is not valid JSON (line {e.lineno}, column {e.colno}): {e.msg}"
        return result
    if data is None:
        result["error"] = "models.json not found"
        return result
    if not isinstance(data, dict):
        result["error"] = "models.json must contain a JSON object"
        return result

    llama_dir = expand(data.get("llama_cpp_dir", ""))
    server_binary = data.get("server_binary") or SERVER_BINARY_DEFAULT
    server_path = expand(server_binary, llama_dir)
    models_dir = expand(data.get("models_dir", ""))
    result.update(llama_cpp_dir=str(llama_dir), server_binary=server_binary,
                  server_path=str(server_path), server_found=server_path.is_file(),
                  models_dir=str(models_dir))

    entries = data.get("models", [])
    if not isinstance(entries, list):
        result["error"] = '"models" must be a list'
        return result

    seen = set()
    for i, raw in enumerate(entries):
        if not isinstance(raw, dict):
            result["models"].append({"id": f"#{i}", "name": f"Entry {i + 1}",
                                     "problems": ["entry is not a JSON object"], "role": "model"})
            continue
        m = dict(raw)
        problems = []
        m.setdefault("id", m.get("name") or m.get("file") or f"model-{i}")
        m["id"] = str(m["id"])
        if m["id"] in seen:
            problems.append(f'duplicate id "{m["id"]}"')
        seen.add(m["id"])
        m.setdefault("name", m["id"])
        m.setdefault("description", "")
        m.setdefault("role", "model")
        if m["role"] not in ("model", "assistant"):
            problems.append('role must be "model" or "assistant"')
        if not isinstance(m.get("defaults", {}), dict):
            problems.append('"defaults" must be an object')
            m["defaults"] = {}
        m.setdefault("defaults", {})

        folder = expand(m.get("folder", ""), models_dir)
        if not m.get("file"):
            problems.append('missing "file"')
            m["path"] = ""
            m["size"] = 0
        else:
            fpath = expand(m["file"], folder)
            m["path"] = str(fpath)
            if fpath.is_file():
                meta = model_meta(str(fpath))
                if meta and not meta.get("error"):
                    meta["params_label"] = gguf.human_params(meta.get("params")) or meta.get("size_label")
                    m["meta"] = meta
                elif meta:
                    problems.append(f"can't read GGUF header: {meta['error']}")
                m["size"] = fpath.stat().st_size
                # split GGUFs: count every shard
                if "-00001-of-" in fpath.name:
                    m["size"] = sum(p.stat().st_size for p in
                                    fpath.parent.glob(fpath.name.split("-00001-of-")[0] + "-0*-of-*.gguf"))
            else:
                m["size"] = 0
                problems.append(f"file not found: {fpath}")

        m["image_path"] = str(expand(m["image"], folder)) if m.get("image") else ""
        m["mmproj_path"] = ""
        if m.get("mmproj"):
            mp = expand(m["mmproj"], folder)
            m["mmproj_path"] = str(mp)
            m["mmproj_size"] = mp.stat().st_size if mp.is_file() else 0
            if not mp.is_file():
                problems.append(f"vision projector not found: {mp}")
        m["problems"] = problems
        result["models"].append(m)

    ids = {m["id"]: m for m in result["models"]}
    for m in result["models"]:
        a = m.get("assistant")
        if a and a not in ids:
            m["problems"].append(f'assistant "{a}" is not defined in models.json')
        elif a and ids[a].get("role") != "assistant":
            m["problems"].append(f'"{a}" is not marked "role": "assistant"')
    return result


# ---------------------------------------------------------- editing models.json

def _raw_models() -> dict:
    data = read_json(models_file(), None)
    if not isinstance(data, dict) or not isinstance(data.get("models", []), list):
        raise ValueError("models.json is missing or broken; fix it by hand first")
    data.setdefault("models", [])
    return data


KNOWN_KEYS = ("id", "name", "description", "folder", "file", "mmproj", "image", "role",
              "assistant", "spec_type", "defaults")


def save_model(entry: dict, original_id: str | None = None) -> str:
    """Add a model, or replace the one with original_id. Returns the saved id.

    entry may carry "path" (absolute .gguf path) in place of folder/file, and an
    absolute "image"; both are stored relative to models_dir / the model folder
    when they are inside it. Fields this app doesn't know about are kept when editing.
    """
    data = _raw_models()
    models_dir = expand(data.get("models_dir", ""))
    entry = dict(entry)

    if entry.get("path"):
        p = expand(entry.pop("path"))
        try:
            rel = p.relative_to(models_dir)
            entry["folder"] = "" if str(rel.parent) == "." else rel.parent.as_posix()
        except ValueError:
            entry["folder"] = str(p.parent)
        entry["file"] = p.name
    folder = expand(entry.get("folder", ""), models_dir)
    for key in ("image", "mmproj"):
        if entry.get(key):
            f = expand(entry[key])
            try:
                f.relative_to(models_dir)
                entry[key] = os.path.relpath(f, folder).replace(os.sep, "/")
            except ValueError:
                entry[key] = str(f)

    if not entry.get("name") or not entry.get("file"):
        raise ValueError("A model needs at least a name and a file")
    models = data["models"]
    target = original_id or entry.get("id")
    idx = next((i for i, m in enumerate(models)
                if target and isinstance(m, dict) and m.get("id") == target), None)

    if not entry.get("id"):
        base = re.sub(r"[^a-z0-9]+", "-", entry["name"].lower()).strip("-") or "model"
        taken = {m.get("id") for m in models if isinstance(m, dict)}
        new_id, n = base, 2
        while new_id in taken:
            new_id, n = f"{base}-{n}", n + 1
        entry["id"] = new_id

    merged = dict(models[idx]) if idx is not None else {}
    for k in KNOWN_KEYS:
        v = entry.get(k)
        if v in (None, "", {}) or (k == "role" and v == "model"):
            merged.pop(k, None)
        else:
            merged[k] = v
    ordered = {k: merged[k] for k in KNOWN_KEYS if k in merged}
    ordered.update({k: v for k, v in merged.items() if k not in ordered})

    if idx is None:
        if any(isinstance(m, dict) and m.get("id") == ordered["id"] for m in models):
            raise ValueError(f'A model with id "{ordered["id"]}" already exists')
        models.append(ordered)
    else:
        models[idx] = ordered
    write_json(models_file(), data)
    return ordered["id"]


def find_mmproj(model_path: str) -> str | None:
    """A vision projector (*mmproj*.gguf) in the same folder as the model, if there is one."""
    folder = expand(model_path).parent
    if not folder.is_dir():
        return None
    candidates = sorted(p for p in folder.glob("*.gguf") if "mmproj" in p.name.lower())
    if not candidates:
        return None
    # prefer F16/BF16 projectors, the usual recommendation
    for pref in ("f16", "bf16"):
        for c in candidates:
            if pref in c.name.lower():
                return str(c)
    return str(candidates[0])


def delete_model(model_id: str) -> None:
    """Remove a model from models.json. The .gguf file itself is never touched."""
    data = _raw_models()
    data["models"] = [m for m in data["models"] if not (isinstance(m, dict) and m.get("id") == model_id)]
    write_json(models_file(), data)


# ------------------------------------------------------------- configurations

def load_configs() -> tuple[list, str | None]:
    """Return (configurations, error message)."""
    try:
        data = read_json(configs_file(), [])
    except json.JSONDecodeError as e:
        return [], f"configurations.json is not valid JSON (line {e.lineno}): {e.msg}"
    if not isinstance(data, list):
        return [], "configurations.json must contain a list"
    return [c for c in data if isinstance(c, dict) and c.get("name")], None


def save_config(cfg: dict, original_name: str | None = None) -> None:
    configs, err = load_configs()
    if err:
        raise ValueError(err)
    name = (cfg.get("name") or "").strip()
    if not name:
        raise ValueError("A configuration needs a name")
    cfg = {"name": name, "description": cfg.get("description", ""), "model": cfg.get("model"),
           "assistant": cfg.get("assistant") or None, "settings": cfg.get("settings", {})}
    if not cfg["description"]:
        del cfg["description"]
    if name != original_name and any(c["name"] == name for c in configs):
        raise ValueError(f'A configuration called "{name}" already exists')
    idx = next((i for i, c in enumerate(configs) if original_name and c["name"] == original_name), None)
    if idx is None:
        configs.append(cfg)
    else:
        configs[idx] = cfg
    write_json(configs_file(), configs)


def delete_config(name: str) -> None:
    configs, err = load_configs()
    if err:
        raise ValueError(err)
    write_json(configs_file(), [c for c in configs if c["name"] != name])


# ---------------------------------------------------------------------- state

def load_state() -> dict:
    try:
        data = read_json(state_file(), {})
    except json.JSONDecodeError:
        data = {}
    return data if isinstance(data, dict) else {}


def save_state(state: dict) -> None:
    write_json(state_file(), state)
