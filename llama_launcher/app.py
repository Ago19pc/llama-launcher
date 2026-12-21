"""Llama Launcher: the window and the API the web interface calls."""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import webview

from . import __version__, chat, config, control, hf, installer, memory, metrics, server, terminal, theme, updater, voice

WEB_DIR = Path(__file__).resolve().parent / "web"
MAX_IMAGE_BYTES = 8 * 1024 * 1024


def suggest_name(filename: str) -> str:
    """'SmolLM2-135M-Instruct-IQ3_XS.gguf' -> 'SmolLM2 135M Instruct'."""
    from .gguf import QUANT_IN_NAME
    stem = filename.rsplit(".gguf", 1)[0]
    stem = re.sub(r"-\d{5}-of-\d{5}$", "", stem)
    m = QUANT_IN_NAME.search(stem)
    if m and m.start(1) > 0:
        stem = stem[:m.start(1)]
    stem = re.sub(r"[-_.]+", " ", stem).strip()
    return stem or filename


def _ok(**data):
    return {"ok": True, **data}


def _err(e):
    return {"ok": False, "error": str(e)}


class Api:
    def __init__(self):
        self._window: webview.Window | None = None
        self._manager = server.ServerManager(config.logs_dir() / "server.log")
        self._gpu = server.detect_gpu()
        self._vram = self._gpu["mem_mib"] if self._gpu else None
        self._theme = theme.detect()
        self._monitor = metrics.Monitor(self._server_info)
        self._manager.on_line = self._monitor.tokens.feed
        self._downloads = hf.DownloadManager(on_complete=self._download_finished)
        self._chat = chat.ChatManager()
        self._voice = voice.VoiceRunner()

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
            "gpu": self._gpu,
            "theme": self._theme,
            "opencode": terminal.find_opencode() or (terminal.find_opencode_desktop() or [None])[0],
            "recent_folders": [f for f in st.get("recent_folders", []) if Path(f).is_dir()],
            "last": st.get("last", {}),
            "ui": st.get("ui", {}),
            "platform": sys.platform,
        }

    def set_gpu_limit(self, mib, persist=False):
        """Apple Silicon: change how much of the RAM the GPU may use (0 = macOS default)."""
        try:
            server.set_mac_gpu_limit(int(mib), bool(persist))
        except Exception as e:
            return _err(e)
        self._gpu = server.detect_gpu()
        self._vram = self._gpu["mem_mib"] if self._gpu else None
        if isinstance(self._monitor.gpu, metrics.AppleGpu):
            self._monitor.gpu.info = self._gpu
        return _ok(gpu=self._gpu)

    def remember(self, last):
        st = config.load_state()
        st["last"] = last
        config.save_state(st)
        return _ok()

    def ui_pref(self, key, value=None):
        """Small interface preferences (panel width...), kept in state.json across restarts."""
        st = config.load_state()
        prefs = st.setdefault("ui", {})
        if value is not None:
            if value == "":
                prefs.pop(key, None)
            else:
                prefs[key] = value
            config.save_state(st)
        return _ok(value=prefs.get(key))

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
    def gguf_info(self, path):
        """Details of a .gguf file plus a suggested display name and role, for the Add model dialog."""
        meta = config.model_meta(path)
        if not meta or meta.get("error"):
            return {"ok": False, "error": (meta or {}).get("error", "file not found")}
        name = suggest_name(Path(path).name)
        arch = meta.get("arch") or ""
        role = "assistant" if (arch.endswith("-assistant") or "draft" in Path(path).name.lower()
                               or "mtp" in Path(path).name.lower() or "eagle" in arch) else "model"
        return {"ok": True, "meta": meta, "name": name, "role": role, "projector": meta.get("projector")}

    # --------------------------------------------------------------- chat
    def chat_send(self, messages, options=None):
        st = self._manager.status()
        if st.get("state") != "ready":
            return _err("Start a model first, and wait until it's ready")
        try:
            return _ok(id=self._chat.start(st["port"], messages, options or {}))
        except Exception as e:
            return _err(e)

    def chat_poll(self, sid, content_from=0, reasoning_from=0):
        return self._chat.poll(sid, int(content_from), int(reasoning_from))

    def chat_stop(self, sid):
        self._chat.stop(sid)
        return _ok()

    # ------------------------------------------------------- hugging face
    def hf_search(self, query):
        try:
            return _ok(results=hf.search(query))
        except Exception as e:
            return _err(e)

    def hf_files(self, repo):
        try:
            return _ok(**hf.list_files(repo))
        except Exception as e:
            return _err(e)

    def hf_download(self, repo, files, projector=None, assistant_files=None, is_assistant=False):
        """files: the model's file(s) (split parts); projector / assistant_files optional extras."""
        try:
            models = config.load_models()
            if not models.get("models_dir"):
                raise RuntimeError("Set models_dir in models.json first")
            dest = Path(models["models_dir"]) / repo.split("/")[-1]
            all_files = list(files) + ([projector] if projector else []) + list(assistant_files or [])
            job = self._downloads.start(repo, all_files, dest, extra={
                "model_file": files[0].rsplit("/", 1)[-1],
                "projector": projector.rsplit("/", 1)[-1] if projector else None,
                "assistant_file": assistant_files[0].rsplit("/", 1)[-1] if assistant_files else None,
                "is_assistant": bool(is_assistant)})
            return _ok(id=job)
        except Exception as e:
            return _err(e)

    def hf_cancel(self, job_id):
        self._downloads.cancel(job_id)
        return _ok()

    def hf_dismiss(self, job_id):
        self._downloads.dismiss(job_id)
        return _ok()

    def _download_finished(self, job):
        kind = job["extra"].get("kind", "hf")
        if kind == "llama":
            return self._finish_llama(job)
        if kind == "opencode":
            return self._finish_opencode(job)
        if kind == "launcher":
            return self._finish_launcher(job)
        if kind == "voice":
            return self._finish_voice(job)
        return self._register_download(job)

    # ------------------------------------------------------ tools: llama.cpp
    ENGINES = config.data_dir() / "engines"

    def tools_state(self):
        models = config.load_models() if not config.setup_needed() else {}
        server_path = models.get("server_path") or ""
        found = bool(models.get("server_found"))
        st = config.load_state()
        engine = st.get("engine") or {}
        ours = bool(server_path) and str(Path(server_path).resolve()).startswith(str(self.ENGINES.resolve()))
        oc = terminal.find_opencode()
        return {
            "llama": {"path": server_path, "found": found,
                      "version": installer.server_version(server_path) if found else None,
                      "managed": ours, "engine": engine if ours else None},
            "opencode": {"path": oc, "version": installer.opencode_version(oc) if oc else None,
                         "desktop": " ".join(terminal.find_opencode_desktop() or []) or None,
                         "config": str(installer.opencode_config_path()),
                         "config_exists": installer.opencode_config_path().exists()},
        }

    def check_updates(self):
        """Newer llama.cpp / OpenCode releases than the installed ones, if any."""
        out = {"llama": None, "opencode": None, "launcher": None, "whisper": None, "kokoro": None}
        try:
            u = updater.check()
            if u["newer"]:
                out["launcher"] = u["latest"]
        except Exception:
            pass
        try:
            vu = voice.check_updates()
            out["whisper"], out["kokoro"] = vu["whisper"], vu["kokoro"]
        except Exception:
            pass
        try:
            t = self.tools_state()
            if t["llama"]["managed"] and t["llama"]["engine"]:
                latest = installer.latest_llama_release()["tag"]
                cur = t["llama"]["engine"].get("tag", "")
                num = lambda tag: int(re.sub(r"\D", "", tag) or 0)  # noqa: E731
                if num(latest) > num(cur):
                    out["llama"] = latest
            if t["opencode"]["path"] and t["opencode"]["version"]:
                latest = installer.opencode_release()["tag"].lstrip("v")
                if latest not in t["opencode"]["version"]:
                    out["opencode"] = latest
        except Exception:
            pass
        return out

    # ------------------------------------------------- tools: Llama Launcher
    def launcher_info(self):
        info = {"current": __version__, "kind": updater.install_kind(),
                "config_dir": str(config.config_dir()), "data_dir": str(config.data_dir())}
        try:
            info.update(updater.check())
            info["ok"] = True
        except Exception as e:
            info.update(ok=False, error=str(e), page=updater.RELEASES_PAGE)
        return info

    def update_launcher(self):
        """Download and install the newest release (git copies just pull)."""
        try:
            u = updater.check()
            if not u["newer"]:
                raise RuntimeError("Already up to date")
            if u["kind"] == "git":
                updater.git_pull()
                return _ok(done=True, restart=True)
            if not u["can_update"]:
                raise RuntimeError("This copy can't update itself; download the new version from GitHub")
            a = u["asset"]
            label = f"Llama Launcher {u['latest']}"
            job = self._downloads.start_urls(
                [a], config.data_dir() / "updates" / u["latest"],
                extra={"kind": "launcher", "file": a["name"], "update_kind": u["kind"],
                       "version": u["latest"], "label": label}, label=label)
            return _ok(id=job)
        except Exception as e:
            return _err(e)

    def _finish_launcher(self, job):
        x = job["extra"]
        f = Path(job["dest"]) / x["file"]
        if not updater.bundled_extract_ok(f):
            f.unlink(missing_ok=True)
            raise RuntimeError("The downloaded file looks damaged; try again")
        path = updater.apply(x["update_kind"], f)
        shutil.rmtree(Path(job["dest"]), ignore_errors=True)
        return {"path": path, "version": x["version"], "restart": True}

    def restart_app(self):
        """Start the new version and close this window (stops a running model)."""
        try:
            updater.restart()
        except Exception as e:
            return _err(e)
        threading.Timer(0.3, lambda: self._window and self._window.destroy()).start()
        return _ok()

    def open_url(self, url):
        import webbrowser
        if str(url).startswith("https://github.com/"):
            webbrowser.open(url)
        return _ok()

    def llama_options(self):
        try:
            return _ok(**installer.llama_options())
        except Exception as e:
            return _err(e)

    def install_llama(self, option_id):
        try:
            opts = installer.llama_options()
            opt = next((o for o in opts["options"] if o["id"] == option_id), None)
            if not opt:
                raise RuntimeError("That build isn't available for this computer")
            name = f"llama.cpp-{opts['tag']}-{opt['id']}"
            job = self._downloads.start_urls(
                opt["urls"], self.ENGINES / "_downloads",
                extra={"kind": "llama", "files": [u["name"] for u in opt["urls"]], "engine_name": name,
                       "tag": opts["tag"], "backend": opt["id"], "label": f"llama.cpp {opts['tag']} · {opt['label']}"},
                label=f"llama.cpp {opts['tag']}")
            return _ok(id=job)
        except Exception as e:
            return _err(e)

    def _finish_llama(self, job):
        x = job["extra"]
        final = installer.install_llama(Path(job["dest"]), x["files"], self.ENGINES, x["engine_name"])
        binary = "llama-server" + installer.EXE
        if not installer.server_version(str(final / binary)):
            raise RuntimeError("llama-server was installed but doesn't start; try the Vulkan or CPU build")
        if config.setup_needed():
            guess = config.guess_paths()
            config.create_config(str(final), binary, guess["models_dir"])
        else:
            data = config.read_json(config.models_file(), {})
            data["llama_cpp_dir"] = str(final)
            data["server_binary"] = binary
            config.write_json(config.models_file(), data)
        st = config.load_state()
        st["engine"] = {"tag": x["tag"], "backend": x["backend"], "path": str(final)}
        config.save_state(st)
        # remove older engines we installed, unless a server is running from one
        running = self._manager.running()
        for d in self.ENGINES.iterdir():
            if d.is_dir() and d.name.startswith("llama.cpp-") and d != final and not running:
                shutil.rmtree(d, ignore_errors=True)
        return {"path": str(final)}

    # ---------------------------------------------------------- tools: voice
    def voice_state(self):
        try:
            return _ok(**voice.state())
        except Exception as e:
            return _err(e)

    def whisper_options(self):
        try:
            return _ok(**voice.whisper_options())
        except Exception as e:
            return _err(e)

    def _voice_download(self, items, dest, extra, label):
        job = self._downloads.start_urls(items, dest, extra={"kind": "voice", "label": label, **extra}, label=label)
        return _ok(id=job)

    def install_whisper(self, option_id):
        try:
            o = voice.whisper_options()
            opt = next((x for x in o["options"] if x["id"] == option_id), None)
            if not opt:
                raise RuntimeError(o["note"] or "That build isn't available for this computer")
            return self._voice_download(opt["urls"], voice.engines_dir() / "_downloads",
                                        {"what": "whisper", "file": opt["urls"][0]["name"], "items": opt["urls"],
                                         "name": f"whisper.cpp-{o['tag']}-{opt['id']}", "tag": o["tag"],
                                         "backend": opt["id"]}, f"whisper.cpp {o['tag']} · {opt['label']}")
        except Exception as e:
            return _err(e)

    def install_kokoro(self):
        try:
            r = voice.kokoro_release()
            return self._voice_download([r["file"]], voice.engines_dir() / "_downloads",
                                        {"what": "kokoro", "file": r["file"]["name"], "items": [r["file"]],
                                         "name": f"kokoro-engine-{r['version']}", "version": r["version"]},
                                        f"Kokoro voice engine {r['version']}")
        except Exception as e:
            return _err(e)

    def install_voice_models(self, whisper_model=None):
        try:
            wm = whisper_model or voice.settings()["whisper_model"]
            items = voice.model_items(wm)
            voice.save_settings({"whisper_model": wm})
            if not items:
                return _ok(done=True)
            return self._voice_download(items, voice.models_dir(), {"what": "models", "items": items},
                                        f"Voice models ({wm})")
        except Exception as e:
            return _err(e)

    def _finish_voice(self, job):
        x = job["extra"]
        dest = Path(job["dest"])
        voice.verify(dest, x["items"])
        if x["what"] == "whisper":
            path = voice.install_whisper(dest, x["file"], x["name"])
            voice._save_engine("whisper", {"tag": x["tag"], "backend": x["backend"], "path": str(path)})
            voice.remove_old("whisper", path.parent)
            return {"path": str(path)}
        if x["what"] == "kokoro":
            path = voice.install_kokoro(dest, x["file"], x["name"])
            voice._save_engine("kokoro", {"version": x["version"], "path": str(path)})
            voice.remove_old("kokoro", path.parent)
            return {"path": str(path)}
        return {"path": str(dest)}

    def voice_settings(self, changes):
        try:
            changes = dict(changes or {})
            if "languages" in changes:
                langs = [l for l in changes["languages"] if l in voice.LANGUAGES]
                changes["languages"] = langs or ["en"]
            return _ok(settings=voice.save_settings(changes))
        except Exception as e:
            return _err(e)

    def voice_sessions(self):
        """OpenCode sessions to talk to, most recently looked at first."""
        from .voice_loop import OpenCode, service_info
        try:
            info = service_info()
            if not info:
                return _ok(sessions=[], note="OpenCode's service isn't running: open OpenCode once")
            return _ok(sessions=OpenCode(info).sessions())
        except Exception as e:
            return _err(e)

    def voice_start(self, session="auto", language=None):
        try:
            self._voice.start(session, language)
            return _ok(**self._voice.status())
        except Exception as e:
            return _err(e)

    def voice_stop(self):
        try:
            self._voice.stop()
            return _ok(**self._voice.status())
        except Exception as e:
            return _err(e)

    def voice_hush(self):
        self._voice.send("hush")
        return _ok()

    def voice_ptt(self, action="toggle"):
        """Push-to-talk from the panel button or a key: down, up or toggle."""
        if not self._voice.running():
            return _err("Voice isn't on")
        self._voice.send(f"ptt-{action}")
        return _ok()

    def voice_mode(self, mode):
        if mode not in ("auto", "ptt"):
            return _err("Unknown mode")
        voice.save_settings({"mode": mode})
        self._voice.send(f"mode {mode}")
        return _ok(mode=mode)

    def voice_barge(self, on):
        voice.save_settings({"barge_in": bool(on)})
        self._voice.send("barge " + ("on" if on else "off"))
        return _ok(on=bool(on))

    def voice_shortcut(self):
        """The command a system keyboard shortcut should run, and whether GNOME can be set up for it."""
        import shutil
        gnome = sys.platform.startswith("linux") and bool(shutil.which("gsettings")) and \
            "gnome" in (os.environ.get("XDG_CURRENT_DESKTOP", "") + os.environ.get("DESKTOP_SESSION", "")).lower()
        return _ok(command=control.command_line(), gnome=gnome,
                   shortcut=control.gnome_shortcut_state() if gnome else None)

    def voice_gnome_shortcut(self, on=True):
        try:
            st = control.set_gnome_shortcut() if on else control.remove_gnome_shortcut()
            return _ok(shortcut=st)
        except Exception as e:
            return _err(e)

    def _control(self, cmd):
        """Commands from `llama-launcher --ptt` (a system keyboard shortcut)."""
        if cmd == "voice-stop":
            self._voice.stop()
            return "ok"
        if not self._voice.running():
            if cmd in ("ptt-up",):
                return "ok"
            try:
                self._voice.start("auto", None)
                return "starting"
            except Exception as e:
                return str(e)
        if cmd.startswith("ptt-"):
            if voice.settings()["mode"] != "ptt":
                self.voice_mode("ptt")
            self._voice.send(cmd)
        return "ok"

    def voice_status(self):
        return _ok(**self._voice.status())

    def voice_test(self, language="en"):
        """Kokoro says a sentence and Whisper writes it back; returns the audio to play."""
        try:
            r = voice.round_trip(language)
            r["wav"] = "data:audio/wav;base64," + base64.b64encode(r["wav"]).decode()
            return _ok(**r)
        except Exception as e:
            return _err(e)

    # ------------------------------------------------------- tools: OpenCode
    def install_opencode(self, variant="cli"):
        try:
            desktop = variant == "desktop"
            rel = installer.opencode_release(desktop=desktop)
            label = f"OpenCode {'desktop app' if desktop else 'terminal'} {rel['tag']}"
            job = self._downloads.start_urls(
                [{"url": rel["url"], "name": rel["name"], "size": rel["size"]}], self.ENGINES / "_downloads",
                extra={"kind": "opencode", "variant": variant, "archive": rel["name"], "label": label}, label=label)
            return _ok(id=job)
        except Exception as e:
            return _err(e)

    def _finish_opencode(self, job):
        x = job["extra"]
        if x.get("variant") == "desktop":
            return {"path": installer.install_opencode_desktop(Path(job["dest"]), x["archive"])}
        return {"path": str(installer.install_opencode(Path(job["dest"]), x["archive"]))}

    def connect_opencode(self, port, alias):
        try:
            return _ok(message=installer.connect_opencode(int(port), str(alias or "local")))
        except Exception as e:
            return _err(e)

    def setup_with_download(self, models_dir, option_id):
        """First run without llama.cpp: write the config, then install the chosen build."""
        try:
            guess = config.guess_paths()
            config.create_config(str(self.ENGINES / "pending"), "llama-server" + installer.EXE,
                                 models_dir.strip() or guess["models_dir"])
            return self.install_llama(option_id)
        except Exception as e:
            return _err(e)

    def _register_download(self, job):
        """Add a finished download to models.json (unless that file is already listed)."""
        dest = Path(job["dest"])
        x = job["extra"]
        existing = {m.get("path"): m["id"] for m in config.load_models()["models"]}

        def add(path: Path, role: str, extra: dict) -> str:
            if str(path) in existing:
                return existing[str(path)]
            info = self.gguf_info(str(path))
            name = info.get("name") or path.stem
            quant = (info.get("meta") or {}).get("quant")
            if quant and role == "model":
                name = f"{name} ({quant})"
            entry = {"name": name, "path": str(path), "role": role,
                     "description": f"Downloaded from {job['repo']}", **extra}
            if role == "assistant":
                entry["spec_type"] = "draft-mtp" if "mtp" in path.name.lower() else "draft-simple"
            new_id = config.save_model(entry)
            existing[str(path)] = new_id
            return new_id

        if x.get("is_assistant"):
            return {"id": add(dest / x["model_file"], "assistant", {})}
        assistant_id = add(dest / x["assistant_file"], "assistant", {}) if x.get("assistant_file") else None
        extra = {}
        if assistant_id:
            extra["assistant"] = assistant_id
        if x.get("projector"):
            extra["mmproj"] = str(dest / x["projector"])
        return {"id": add(dest / x["model_file"], "model", extra)}

    def find_mmproj(self, model_path):
        return config.find_mmproj(model_path)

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

    def memory_estimate(self, model_id, assistant_id, settings):
        """RAM/VRAM each component of this run will take (see memory.py)."""
        try:
            models, model, assistant = self._resolve(model_id, assistant_id)
            est = memory.estimate(models["server_path"], model, assistant, settings, self._gpu)
            return _ok(**est)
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
                "alias": s["alias"], "command": server.format_command(cmd),
                "vision": bool(model.get("mmproj_path") and s["use_vision"])})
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
        return {"status": self._manager.status(), "log": text, "offset": new_offset,
                "downloads": self._downloads.status()}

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
        cli, desktop = terminal.find_opencode(), terminal.find_opencode_desktop()
        mode = config.load_state().get("opencode_mode")
        if mode not in ("desktop", "terminal") or (mode == "desktop" and not desktop) or (mode == "terminal" and not cli):
            mode = "desktop" if desktop else "terminal"
        return {"path": cli, "desktop": bool(desktop), "mode": mode, "port": port,
                "config_matches": terminal.opencode_config_mentions_port(port) if port else None}

    def launch_opencode(self, folder, mode="terminal"):
        try:
            if folder:
                folder = str(Path(folder).expanduser())
                if not Path(folder).is_dir():
                    raise RuntimeError(f"Folder not found: {folder}")
            if mode == "desktop":
                terminal.launch_opencode_desktop(folder)
            else:
                exe = terminal.find_opencode()
                if not exe:
                    raise RuntimeError("The terminal version of OpenCode is not installed (see 🧰 Tools)")
                if not folder:
                    raise RuntimeError("Choose a project folder")
                terminal.open_in_terminal([exe], folder)
            st = config.load_state()
            st["opencode_mode"] = mode
            if folder:
                st["recent_folders"] = ([folder] + [f for f in st.get("recent_folders", []) if f != folder])[:8]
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


def _userns_restricted() -> bool:
    try:
        return Path("/proc/sys/kernel/apparmor_restrict_unprivileged_userns").read_text().strip() == "1"
    except OSError:
        return False


def _use_certifi_on_mac():
    """Give Python's HTTPS a list of trusted certificates on macOS.

    The Python inside the packaged app (and python.org's, until "Install Certificates" is run)
    looks for them in a folder that doesn't exist on the user's Mac, so every download from
    GitHub or Hugging Face fails with CERTIFICATE_VERIFY_FAILED. certifi ships its own list.
    """
    if sys.platform != "darwin" or os.environ.get("SSL_CERT_FILE"):
        return
    import ssl
    paths = ssl.get_default_verify_paths()
    if (paths.cafile and os.path.isfile(paths.cafile)) or (paths.capath and os.path.isdir(paths.capath)
                                                           and any(os.scandir(paths.capath))):
        return
    try:
        import certifi
    except ImportError:
        return
    os.environ["SSL_CERT_FILE"] = certifi.where()


def main():
    updater.patch_subprocess()
    updater.cleanup_old()
    frozen_linux = getattr(sys, "frozen", False) and sys.platform.startswith("linux")
    if frozen_linux and _userns_restricted():
        # The AppImage ships Qt's web engine. Ubuntu 23.10+ blocks the user namespaces its
        # sandbox needs for apps without an AppArmor profile, and it would not start at all.
        # The page it shows is this app's own local interface.
        os.environ.setdefault("QTWEBENGINE_DISABLE_SANDBOX", "1")
    _use_certifi_on_mac()
    api = Api()
    t = api._theme
    bg = "#1c1c20" if t.get("dark") else "#f6f6f8"
    window = webview.create_window(
        "Llama Launcher", url=str(WEB_DIR / "index.html"), js_api=api,
        width=1280, height=840, min_size=(900, 600), background_color=bg,
        text_select=True)
    api._window = window

    try:
        api._control_srv = control.serve(api._control)
    except OSError:
        api._control_srv = None

    def on_closing():
        if api._control_srv:
            control.close(api._control_srv)
        api._voice.stop()
        api._manager.stop()

    window.events.closing += on_closing
    threading.Thread(target=api._watch_theme, daemon=True).start()
    webview.start(debug=bool(os.environ.get("LLAMA_LAUNCHER_DEBUG")),
                  gui="qt" if frozen_linux else None,
                  icon=str(Path(__file__).resolve().parent / "icon.svg"))


if __name__ == "__main__":
    main()
