# 🦙 Llama Launcher

A friendly desktop launcher for [llama.cpp](https://github.com/ggml-org/llama.cpp)'s `llama-server`.
Pick a model from a gallery, choose or tweak a configuration, press **Start**, and optionally open
[OpenCode](https://opencode.ai) connected to it. No terminal needed.

- **Ready-to-run downloads** for Windows, macOS and Linux (.deb and AppImage), no Python needed, and **self-updating** from 🧰 Tools
- **Native desktop app**, not a browser tab: model gallery with cover images, file size and a "fits in VRAM" hint
- **Memory bars before you start**: RAM and VRAM split by component (weights, KV cache, compute buffers, vision projector, assistant), estimated by llama.cpp itself; move each part between GPU and RAM with one click, and see the real use while the model runs
- **Voice (optional)**: talk to OpenCode and hear the answers, all on your computer. Install whisper.cpp, the Kokoro voice engine and the voice models from 🧰 Tools → Voice (English by default, Italian optional), then press 🎙: say what you want, pause, and OpenCode gets it in the session you looked at last (terminal or desktop app); the answer is read aloud in short, without code, diffs or paths. Choose "Always listening" or "Push to talk": hold the button in the voice panel, or press Ctrl+Alt+Space to start and again to send (one click sets it up as a GNOME shortcut that works in every app; elsewhere bind a system shortcut to `llama-launcher --ptt`). Talk over the answer to stop it; while OpenCode works, say "stop" to stop the agent or anything else to add to its task
- Saved **configurations** (model + assistant + settings), one click to load
- **First-class assistant models** for speculative decoding (MTP, EAGLE3, simple draft): link a draft model
  to its main model once and it's paired automatically; the monitor shows the **draft acceptance rate**
- **Token speed with no extra setup**: live tokens/s while the model writes, plus prompt and generation speed
  of every reply, read from llama-server's own log and `/slots` endpoint (no `--metrics` flag needed)
- **Monitor**: CPU, per-core load, RAM, GPU utilization, VRAM, temperature and power, disk and network,
  context usage, and the llama-server process itself, with live charts
- **Built-in chat**: streaming answers, collapsible thinking, system prompt, image input for vision models,
  and the speed of every reply
- **Hugging Face downloads**: search GGUF models, pick a quantization (with a VRAM fit hint), optionally
  grab the vision projector and MTP assistant too; resumable, and added to the gallery when done
- **Vision models**: link an `mmproj` projector to a model (found automatically next to it)
- **Model details read from the GGUF file**: architecture, parameters, quantization, maximum context
- **Auto-fit**: let llama-server size GPU layers and context to your memory (`-fit`)
- **One-click setup**: download a prebuilt llama.cpp for your hardware (CUDA, Vulkan, ROCm, Metal or CPU,
  picked for you) and install OpenCode (terminal version, desktop app, or both), from the 🧰 Tools window or the first-run screen
- **OpenCode** launcher (desktop app or terminal, your choice) connected to the running server, and a button that adds the server to OpenCode's config
- Live server log in the app, or popped out to a terminal
- Light/dark mode and accent color follow your system, live (Linux, Windows, macOS)
- Everything is plain JSON you can edit by hand, or with the **＋** buttons in the app

## Install

### Easiest: download the ready-to-run app

Get the file for your computer from the [**latest release**](https://github.com/Ago19pc/llama-launcher/releases/latest).
No Python needed; the app downloads everything else for you (llama.cpp, OpenCode and the models).

| Your computer | File | How to start it |
|---|---|---|
| **Windows 10/11** | `LlamaLauncher-…-windows-x64.exe` | Double-click it. If Windows says "Windows protected your PC", click **More info → Run anyway** (the app isn't signed with a paid certificate). |
| **Mac (Apple Silicon)** | `LlamaLauncher-…-macos-arm64.zip` | Unzip it and move **Llama Launcher** to Applications. The first time macOS blocks it (it isn't notarized by Apple): open **System Settings → Privacy & Security**, scroll down and click **Open Anyway**. (On macOS 14 and older, **right-click → Open** also works.) If it says the app "is damaged", run `xattr -dr com.apple.quarantine "/Applications/Llama Launcher.app"` in Terminal. |
| **Ubuntu / Debian / Mint** | `llama-launcher_…_all.deb` | Double-click it to install, or `sudo apt install ./llama-launcher_…_all.deb`. It appears in the app grid. |
| **Any other Linux** | `LlamaLauncher-…-x86_64.AppImage` | Make it executable (right-click → Properties → "Executable as program", or `chmod +x`), then double-click it. |

The app checks for new versions: a red dot on **🧰 Tools** means one is out, and **Update** there installs it
(the .deb asks for your password).

**For GPU speed:** NVIDIA cards need the normal NVIDIA driver (nothing else: the CUDA libraries come with
the llama.cpp build the app downloads). AMD and Intel GPUs work through Vulkan with their usual drivers.

**On a Mac with Apple Silicon** (M1 and later) the GPU is part of the chip and shares the Mac's memory with the
CPU ("unified memory"), so there's no separate VRAM. llama.cpp uses it through Metal, nothing to install.
macOS lets the GPU use about two thirds of the RAM (three quarters above 36 GB): the app shows that budget
instead of VRAM, ignores the options that only move data between RAM and VRAM ("Keep KV cache in RAM",
"Run projector on GPU") and reads GPU load and memory without needing your password. Intel Macs aren't supported.

**Give the GPU more memory on a Mac.** By default macOS lets the GPU use only about **two thirds of the RAM**
(three quarters above 36 GB): on a 16 GB Mac that's about 10.7 GB, on 24 GB about 16 GB. You can raise it so
bigger models or longer contexts fit. In the app: **Context & memory → GPU memory limit**, type the GB and
click **Apply** (macOS asks for your password). Turn on **Keep after a restart** to make it permanent; **Back to
macOS default** undoes it. Or in Terminal (the number is in MB, here 12 GB):

```sh
sudo sysctl iogpu.wired_limit_mb=12288   # until the next restart
sudo sysctl iogpu.wired_limit_mb=0       # back to the default
```

Leave macOS at least 4 GB (about 20% of the RAM on bigger Macs), or it may slow down or freeze when memory runs
out. The app suggests a safe value and won't go past RAM minus 2 GB. Restart the model after changing it:
llama-server reads the limit when it starts. It needs macOS 14 Sonoma or later. "Keep after a restart" installs
a small system job (`/Library/LaunchDaemons/io.github.ago19pc.llamalauncher.gpu-memory.plist`) that sets the
same value at every boot.

### Or run it from source

You install Python and Llama Launcher yourself. Settings then stay inside the project folder, and
**🧰 Tools → Update** runs `git pull` for you if you cloned it with git.

### 1. Install Python 3.10 or newer (and, on Linux, the window libraries)

| System | What to do |
|---|---|
| **Ubuntu / Debian / Mint** | `sudo apt install python3 python3-venv python3-gi gir1.2-webkit2-4.1` |
| **Fedora** | `sudo dnf install python3 python3-gobject webkit2gtk4.1` |
| **Arch / Manjaro** | `sudo pacman -S python python-gobject webkit2gtk-4.1` |
| **macOS** | Python 3 comes with the Xcode command line tools (`xcode-select --install`), or install it from [python.org](https://www.python.org/downloads/) |
| **Windows 10/11** | Install Python from [python.org](https://www.python.org/downloads/) and tick **"Add python.exe to PATH"** in the installer |

### 2. Download Llama Launcher

Either click **Code → Download ZIP** on GitHub and unzip it, or:

```sh
git clone https://github.com/Ago19pc/llama-launcher.git
```

### 3. Start it

| System | How |
|---|---|
| Linux / macOS | in the folder, run `./llama-launcher` |
| Windows | double-click `llama-launcher.bat` |

The first start takes a minute: it creates its own Python environment in `.venv` and installs
[pywebview](https://pywebview.flowrl.com) and psutil. On Linux, run `./install-desktop-entry.sh` once to add
Llama Launcher to your app menu, so you can start it like any other app.

## First-time setup in the app

1. **llama.cpp**: on the welcome screen, choose the models folder, then press **⬇ Download for me**.
   The app checks your hardware and picks the right build (NVIDIA CUDA matched to your driver, Vulkan for
   AMD/Intel, Metal on Apple Silicon, or CPU). It goes into `engines/` inside the Llama Launcher folder,
   and nothing is installed system-wide. Already have llama.cpp? Point the app at it instead.
   Later, a red dot on the **🧰** button tells you when a newer llama.cpp is out; update from there.
2. **Models**: press **⬇ Download from Hugging Face**, search a model, pick a size that fits (the app shows
   which ones fit your GPU), and optionally tick its vision projector and assistant model. Downloads resume
   if interrupted and appear in the gallery when done.
3. **OpenCode** (optional, a coding agent): open **🧰 Tools** and install the **desktop app**, the
   **terminal version**, or both. Then press **Connect OpenCode to Llama Launcher** so OpenCode uses your
   local model. Don't need it? The app has its own **Chat** tab.
4. Pick a model, press **▶ Start**, and chat in the **Chat** tab or press **OpenCode**. When you open OpenCode
   you choose **🖥 App** or **⌨ Terminal**.

## Recommended setup for low-VRAM GPUs: Gemma 4 12B with token prediction and vision

I suggest this configuration for systems with little video memory (8 GB of VRAM). It keeps the whole model on
the GPU and moves everything else (the context and the vision projector) to system RAM, so it fits in 8 GB and
still answers fast, with image understanding and a long context.

**Download** (all three files are in one repo): in **⬇ Download from Hugging Face**, search
`unsloth/gemma-4-12b-it-qat-GGUF` and pick:

| File | What it is | Size |
|---|---|---|
| `gemma-4-12B-it-qat-UD-Q4_K_XL.gguf` | the model | 6.7 GB |
| `mmproj-F16.gguf` (Vision projector) | lets Gemma see images you attach in Chat | 175 MB |
| `MTP/mtp-gemma-4-12B-it-Q8_0.gguf` (Assistant) | small helper that predicts the next tokens, so answers come out faster | 465 MB |

The app links all three together automatically. (The same Q8_0 MTP head is also in
`Janvitos/gemma-4-12B-it-qat-assistant-MTP-Q8_0-GGUF`; either one works.) **Settings**: select the model and set
these, then **＋ Save configuration** so it's one click next time:

| Setting | Value | Why |
|---|---|---|
| Assistant (speculative decoding) | **on**, type `draft-mtp`, draft tokens **4**, min prob **0.75** | Gemma's MTP head guesses tokens ahead; about 70% are accepted, which gives a big speed-up |
| Vision | **on**, projector **on CPU** (Run projector on GPU: off) | image input in Chat without taking VRAM away from the model; long OpenCode prompts can run out of GPU memory with the projector on the GPU |
| Keep KV cache in RAM | **on** | the context lives in system RAM instead of VRAM, so the whole model fits on the GPU |
| Context size | **65536 or more** | because the context is in RAM, it costs RAM, not VRAM: I usually set it bigger (128K) for long chats and coding sessions. With q8_0 cache, 64K takes about 0.8 GB of RAM and 128K about 1.4 GB |
| GPU layers | **all** | auto-fit is cautious when an assistant model is loaded and keeps layers on the CPU (about 25% slower). If the server stops with `CUDA error: out of memory`, go back to **auto** |
| KV cache K / V | **q8_0 / q8_0** | halves the memory of the context with no visible quality loss |
| Flash attention | **on** | |
| Sampling | temp **1.0**, top-p **0.95**, top-k **64** | Google's recommended values for Gemma |
| Port / alias | **8080** / `gemma` | what OpenCode connects to |

With these settings the GPU holds about **7.4 of 8 GB** and the rest goes to RAM: check the **Memory** bars
before pressing Start, they show both. On a card with less memory, pick a smaller quantization, leave GPU
layers on **auto**, or turn vision off when you don't need it. With more VRAM (12 GB+), you can turn off "Keep
KV cache in RAM" and put the projector back on the GPU for faster long prompts. The voice engines (whisper.cpp
and Kokoro) run on the CPU and take no VRAM.

## Config files

Where your settings live:

| Copy | Settings | Downloaded llama.cpp builds (`engines/`) |
|---|---|---|
| Run from source | `config/` in the project folder (git-ignored, so they stay yours) | `engines/` in the project folder |
| Linux (.deb, AppImage) | `~/.config/llama-launcher/` | `~/.local/share/llama-launcher/` |
| Windows (.exe) | `%APPDATA%\Llama Launcher\` | `%LOCALAPPDATA%\Llama Launcher\` |
| macOS (.app) | `~/Library/Application Support/Llama Launcher/` | same folder |

The table below uses the source layout; in the installed apps, `config/` means the settings folder above.

| File | What |
| --- | --- |
| `config/models.json` | paths to llama.cpp and the models folder, and your models |
| `config/configurations.json` | saved configurations |
| `config/state.json` | last selection, recent OpenCode folders (managed by the app) |
| `config/logs/server.log` | log of the last server run |

Set `LLAMA_LAUNCHER_CONFIG_DIR` (settings) or `LLAMA_LAUNCHER_DATA_DIR` (engines) to keep them somewhere else.
Press **⟳** in the app after editing a file by hand.

### `models.json`

```json
{
  "llama_cpp_dir": "~/llama.cpp",
  "server_binary": "build/bin/llama-server",
  "models_dir": "~/llm-models",
  "models": [
    {
      "id": "my-model",
      "name": "My Model 8B",
      "description": "Shown on the card.",
      "folder": "my-model",
      "file": "my-model-Q4_K_M.gguf",
      "image": "cover.png",
      "assistant": "my-draft",
      "defaults": { "ctx": 32768, "temp": 0.7 }
    },
    {
      "id": "my-draft",
      "name": "My Model draft",
      "folder": "my-model",
      "file": "my-model-draft-Q8_0.gguf",
      "role": "assistant",
      "spec_type": "draft-simple"
    }
  ]
}
```

| Field | |
| --- | --- |
| `name`, `file` | required |
| `folder` | relative to `models_dir`, or an absolute path |
| `image` | relative to `folder`, or absolute; optional, a colorful placeholder is used otherwise |
| `mmproj` | vision projector file, relative to `folder` or absolute; optional |
| `role` | `"assistant"` for draft/MTP models: they don't get a card, they appear in the assistant picker |
| `assistant` | id of the assistant model used by default with this model |
| `spec_type` | for assistants: `draft-mtp` (default), `draft-simple`, `draft-eagle3`, ... |
| `defaults` | run settings applied when you pick this model |

### `configurations.json`

```json
[
  {
    "name": "Everyday",
    "description": "optional",
    "model": "my-model",
    "assistant": "my-draft",
    "settings": { "ctx": 32768, "cache_type_k": "q8_0", "cache_type_v": "q8_0" }
  }
]
```

`assistant` is `null` to run without one. `settings` only needs the values that differ from the defaults.

### Settings keys

`ctx` (`0` = Auto: let `-fit` choose), `fit` (`on`/`off`), `fit_target` (MiB to keep free), `fit_ctx`
(smallest Auto context), `use_vision`, `mmproj_offload`, `ngl`, `flash_attn` (`auto`/`on`/`off`), `cache_type_k`, `cache_type_v`, `no_kv_offload`,
`parallel`, `temp`, `top_p`, `top_k`, `min_p`, `jinja`, `host`, `port`, `alias`,
`draft_n_max`, `draft_p_min`, `ngld`, `extra_args` (any other llama-server flags, as one string).

## Hugging Face

Downloads go to `models_dir/<repository name>/`. Gated models (Llama, some Gemma releases) need you to accept
the license on huggingface.co and a token: set `HF_TOKEN`, or log in once with `hf auth login`.

## OpenCode

The **OpenCode** button appears when `opencode` is installed and lights up once the server is ready.
It opens OpenCode in a new terminal in the project folder you choose. Llama Launcher does not edit your OpenCode
config; if it doesn't point at the server yet, the app shows the snippet to add to
`~/.config/opencode/opencode.json`.

## Terminal

On Linux the first terminal found is used: Ptyxis, GNOME Terminal, Console, Konsole, xfce4-terminal,
Tilix, WezTerm, kitty, Alacritty, foot, xterm. Set `LLAMA_LAUNCHER_TERMINAL` to pick one.
macOS uses Terminal.app; Windows uses Windows Terminal, or a new console window.

## License

MIT
