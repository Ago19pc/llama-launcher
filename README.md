# 🦙 Llama Launcher

A friendly desktop launcher for [llama.cpp](https://github.com/ggml-org/llama.cpp)'s `llama-server`.
Pick a model from a gallery, choose or tweak a configuration, press **Start**, and optionally open
[OpenCode](https://opencode.ai) connected to it. No terminal needed.

- **Native desktop app**, not a browser tab: model gallery with cover images, file size and a "fits in VRAM" hint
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

## Requirements

- Python 3.10+
- A built llama.cpp (`llama-server`)
- Linux: GTK + WebKit Python bindings (`sudo apt install python3-gi gir1.2-webkit2-4.1` on Ubuntu/Debian)
- Windows/macOS: nothing extra (uses Edge WebView2 / WebKit)

## Run

```sh
git clone <this repo> llama-launcher
cd llama-launcher
./llama-launcher              # Linux/macOS; Windows: llama-launcher.bat
```

The first run creates a `.venv` and installs [pywebview](https://pywebview.flowrl.com).
On Linux, `./install-desktop-entry.sh` adds Llama Launcher to your applications menu.

On first launch you're asked where llama.cpp and your models folder are, or Llama Launcher downloads a
ready-made llama.cpp build for you (into `engines/` inside the project folder). Then download models from
Hugging Face in the app, and press Start. Nothing else to install.

## Config files

All settings live in `config/` inside the project folder (git-ignored, so they stay yours):

| File | What |
| --- | --- |
| `config/models.json` | paths to llama.cpp and the models folder, and your models |
| `config/configurations.json` | saved configurations |
| `config/state.json` | last selection, recent OpenCode folders (managed by the app) |
| `config/logs/server.log` | log of the last server run |

Set `LLAMA_LAUNCHER_CONFIG_DIR` to keep them somewhere else.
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
