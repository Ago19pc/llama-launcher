"""Llama Launcher: the window and the API the web interface calls."""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import webview

from . import config, metrics, server, terminal, theme

WEB_DIR = Path(__file__).resolve().parent / "web"
MAX_IMAGE_BYTES = 8 * 1024 * 1024


def _ok(**data):
    return {"ok": True, **data}


def _err(e):
    return {"ok": False, "error": str(e)}


class Api:
    def __init__(self):
        self._window: webview.Window | None = None
        self._manager = server.ServerManager(config.logs_dir() / "server.log")
        self._vram = server.detect_vram_mib()
        self._theme = theme.detect()
        self._monitor = metrics.Monitor(self._server_info)
        self._manager.on_line = self._monitor.tokens.feed

    def _server_info(self):
        st = self._manager.status()
        running = st.get("state") not in ("stopped", "crashed")
        models_dir = None
        try:
            models_dir = config.load_models().get("models_dir")
        except Exception:
            pass
        return (st.get("pid") if running else None, st.get("port") if running else None, models_dir)

    def metrics(self):
        return self._monitor.latest

    # ------------------------------------------------------------------ state
    def get_state(self):
        configs, configs_error = config.load_configs()
        st = config.load_state()
        return {
            "setup_needed": config.setup_needed(),
            "guess": config.guess_paths(),
            "config_dir": str(config.config_dir()),
            "models": config.load_models(),
            "configs": configs,
            "configs_error": configs_error,
            "defaults": server.DEFAULT_SETTINGS,
            "status": self._manager.status(),
            "vram_mib": self._vram,
            "theme": self._theme,
            "opencode": terminal.find_opencode(),
            "recent_folders": [f for f in st.get("recent_folders", []) if Path(f).is_dir()],
            "last": st.get("last", {}),
            "platform": sys.platform,
        }

    def remember(self, last):
        st = config.load_state()
        st["last"] = last
        config.save_state(st)
        return _ok()

    def get_image(self, path):
        """Return an image file as a data: URL."""
        try:
            p = Path(path)
            if not p.is_file() or p.stat().st_size > MAX_IMAGE_BYTES:
                return None
            mime = mimetypes.guess_type(p.name)[0] or "image/png"
            if not mime.startswith("image/"):
                return None
            return f"data:{mime};base64,{base64.b64encode(p.read_bytes()).decode()}"
        except OSError:
            return None

    # ------------------------------------------------------------------ setup
    def complete_setup(self, llama_cpp_dir, server_binary, models_dir):
        try:
            config.create_config(llama_cpp_dir.strip(), server_binary.strip(), models_dir.strip())
            return _ok()
        except Exception as e:
            return _err(e)

    def browse(self, kind, start=""):
        """kind: folder | gguf | image | any"""
        if not self._window:
            return None
        start = start if start and Path(start).expanduser().exists() else str(Path.home())
        start = str(Path(start).expanduser())
        if Path(start).is_file():
            start = str(Path(start).parent)
        if kind == "folder":
            res = self._window.create_file_dialog(webview.FileDialog.FOLDER, directory=start)
        else:
            types = {"gguf": ("GGUF models (*.gguf)", "All files (*.*)"),
                     "image": ("Images (*.png;*.jpg;*.jpeg;*.webp;*.gif;*.svg)", "All files (*.*)"),
                     }.get(kind, ("All files (*.*)",))
            res = self._window.create_file_dialog(webview.FileDialog.OPEN, directory=start, file_types=types)
        if not res:
            return None
        return res[0] if isinstance(res, (list, tuple)) else res

    def open_config_folder(self):
        return self._open_path(config.config_dir())

    def open_models_folder(self):
        m = config.load_models()
        return self._open_path(Path(m["models_dir"]) if m.get("models_dir") else config.config_dir())

    def _open_path(self, path: Path):
        try:
            path.mkdir(parents=True, exist_ok=True)
            if sys.platform == "win32":
                os.startfile(path)  # noqa: S606
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(path)])
            else:
                subprocess.Popen(["xdg-open", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return _ok()
        except Exception as e:
            return _err(e)

    # ----------------------------------------------------------------- models
    def save_model(self, entry, original_id=None):
        try:
            return _ok(id=config.save_model(entry, original_id))
        except Exception as e:
            return _err(e)

    def delete_model(self, model_id):
        try:
            config.delete_model(model_id)
            return _ok()
        except Exception as e:
            return _err(e)

    # --------------------------------------------------------- configurations
    def save_config(self, cfg, original_name=None):
        try:
            config.save_config(cfg, original_name)
            return _ok()
        except Exception as e:
            return _err(e)

    def delete_config(self, name):
        try:
            config.delete_config(name)
            return _ok()
        except Exception as e:
            return _err(e)

    # ----------------------------------------------------------------- server
    def _resolve(self, model_id, assistant_id):
        models = config.load_models()
        if models["error"]:
            raise RuntimeError(models["error"])
        by_id = {m["id"]: m for m in models["models"]}
        model = by_id.get(model_id)
        if not model:
            raise RuntimeError("Pick a model first")
        if not model.get("path") or not Path(model["path"]).is_file():
            raise RuntimeError(f"Model file not found: {model.get('path')}")
        assistant = by_id.get(assistant_id) if assistant_id else None
        if assistant_id and (not assistant or not Path(assistant.get("path", "")).is_file()):
            raise RuntimeError(f'Assistant model "{assistant_id}" not found')
        return models, model, assistant

    def preview_command(self, model_id, assistant_id, settings):
        try:
            models, model, assistant = self._resolve(model_id, assistant_id)
            cmd = server.build_command(models["server_path"], model, assistant, settings)
            return _ok(command=server.format_command(cmd))
        except Exception as e:
            return _err(e)

    def start(self, model_id, assistant_id, settings, config_name=None):
        try:
            models, model, assistant = self._resolve(model_id, assistant_id)
            if not models["server_found"]:
                raise RuntimeError(f"llama-server not found at {models['server_path']}. "
                                   "Check llama_cpp_dir and server_binary in models.json.")
            s = server.merged_settings(settings)
            cmd = server.build_command(models["server_path"], model, assistant, s)
            self._manager.reset_log_file()
            self._monitor.tokens.reset()
            self._manager.start(cmd, models["llama_cpp_dir"], {
                "model": model["name"], "model_id": model["id"],
                "assistant": assistant["name"] if assistant and s["use_assistant"] else None,
                "config": config_name, "port": int(s["port"]), "host": s["host"],
                "alias": s["alias"], "command": server.format_command(cmd)})
            return _ok(status=self._manager.status())
        except Exception as e:
            return _err(e)

    def stop(self):
        try:
            self._manager.stop()
            return _ok(status=self._manager.status())
        except Exception as e:
            return _err(e)

    def poll(self, offset=0):
        text, new_offset = self._manager.log_since(int(offset or 0))
        return {"status": self._manager.status(), "log": text, "offset": new_offset}

    def pop_out_log(self):
        try:
            log = self._manager.log_file
            log.parent.mkdir(parents=True, exist_ok=True)
            log.touch(exist_ok=True)
            terminal.open_in_terminal(terminal.follow_file_command(str(log)), str(log.parent))
            return _ok()
        except Exception as e:
            return _err(e)

    # --------------------------------------------------------------- opencode
    def opencode_check(self):
        st = self._manager.status()
        port = st.get("port")
        return {"path": terminal.find_opencode(),
                "port": port,
                "config_matches": terminal.opencode_config_mentions_port(port) if port else None}

    def launch_opencode(self, folder):
        try:
            exe = terminal.find_opencode()
            if not exe:
                raise RuntimeError("OpenCode is not installed (opencode not found on PATH)")
            folder = str(Path(folder).expanduser())
            if not Path(folder).is_dir():
                raise RuntimeError(f"Folder not found: {folder}")
            terminal.open_in_terminal([exe], folder)
            st = config.load_state()
            recent = [folder] + [f for f in st.get("recent_folders", []) if f != folder]
            st["recent_folders"] = recent[:8]
            config.save_state(st)
            return _ok()
        except Exception as e:
            return _err(e)

    # ------------------------------------------------------------------ theme
    def _watch_theme(self):
        while True:
            time.sleep(2.5)
            t = theme.detect()
            if t != self._theme:
                self._theme = t
                if self._window:
                    try:
                        self._window.evaluate_js(f"window.applyTheme && applyTheme({json.dumps(t)})")
                    except Exception:
                        pass


def main():
    api = Api()
    t = api._theme
    bg = "#1c1c20" if t.get("dark") else "#f6f6f8"
    window = webview.create_window(
        "Llama Launcher", url=str(WEB_DIR / "index.html"), js_api=api,
        width=1280, height=840, min_size=(900, 600), background_color=bg,
        text_select=True)
    api._window = window

    def on_closing():
        api._manager.stop()

    window.events.closing += on_closing
    threading.Thread(target=api._watch_theme, daemon=True).start()
    webview.start(debug=bool(os.environ.get("LLAMA_LAUNCHER_DEBUG")),
                  icon=str(Path(__file__).resolve().parent / "icon.svg"))


if __name__ == "__main__":
    main()
