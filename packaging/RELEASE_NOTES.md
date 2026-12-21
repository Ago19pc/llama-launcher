## Download

| Your computer | File | How to start it |
|---|---|---|
| **Windows 10/11** | `LlamaLauncher-…-windows-x64.exe` | Double-click. Windows may say "Windows protected your PC": click **More info → Run anyway** (the app isn't signed with a paid certificate). |
| **Mac (Apple Silicon)** | `LlamaLauncher-…-macos-arm64.zip` | Unzip, move **Llama Launcher** to Applications. The first time macOS blocks it (the app isn't notarized by Apple): **System Settings → Privacy & Security → Open Anyway** (on macOS 14 and older, right-click → Open also works). |
| **Ubuntu / Debian** | `llama-launcher_…_all.deb` | Double-click to install, or `sudo apt install ./llama-launcher_…_all.deb`. It appears in the app grid. |
| **Any other Linux** | `LlamaLauncher-…-x86_64.AppImage` | Make it executable (right-click → Properties → "Executable as program", or `chmod +x`), then double-click. |

No Python needed. Then open **🧰 Tools** in the app to download llama.cpp and OpenCode. From now on the app tells you (red dot on 🧰) when a new version is out and can update itself.

`SHA256SUMS.txt` has the checksums of every file.

## What's new in 0.3.0

- **Voice for OpenCode, all on your computer.** Press 🎙, say what you want, and it goes to the OpenCode session you looked at last (terminal or desktop app); the answer is read aloud in short, without code, diffs or paths. English by default, Italian optional.
  - Set it up once in **🧰 Tools → Voice**: whisper.cpp (speech to text), the Kokoro voice engine (text to speech) and the voice models, each checked against its published checksum. **Try it** says a sentence and writes it back.
  - **Always listening** or **Push to talk**: hold the button, or press Ctrl+Alt+Space to start and again to send. On GNOME one click makes that shortcut work in every app; elsewhere bind any system shortcut to `llama-launcher --ptt`.
  - **Talk over it** to stop the answer. While OpenCode works, say "stop" to stop the agent, or anything else to add to its task.
- **Memory bars before you start**: RAM and VRAM split into model weights, KV cache, compute buffers, vision projector and assistant, estimated by llama.cpp itself. Move each part between GPU and RAM with one click; a warning says what to change when something doesn't fit. While the model runs, they show what it really uses.
- **Recommended setup for low-VRAM GPUs** in the [README](https://github.com/Ago19pc/llama-launcher#recommended-setup-for-low-vram-gpus-gemma-4-12b-with-token-prediction-and-vision): Gemma 4 12B with token prediction and vision on 8 GB of VRAM. The whole model stays on the GPU; the context and the vision projector go to system RAM, so you can give it a big context (128K costs about 1.4 GB of RAM and no VRAM).
- The settings panel is wider and you can drag its edge to resize it.
- Fewer requests to GitHub (answers are cached), so its hourly limit isn't reached; if it is, the app says when to try again.
- CUDA builds your driver can't run no longer look like a request to update it.

## What's new in 0.2.2

- **Mac: downloads work again.** The app couldn't verify GitHub's and Hugging Face's certificates, so it couldn't download llama.cpp, models or updates (the "Download for me" button stayed grey). It now ships its own list of trusted certificates.
- If the list of llama.cpp builds can't be loaded, the first-run screen says why and offers **Try again**.
- **🧰 Tools → Folders → Change folders…** reopens the first-run screen to change where llama.cpp and your models are. Your models and configurations are kept.

## What's new in 0.2.1

- **Macs with Apple Silicon**: the app knows the GPU shares the Mac's memory. It shows the chip and how much of the RAM the GPU may use instead of VRAM, hides the RAM/VRAM options that don't apply there, and shows GPU load and memory in the monitor.
- **More GPU memory on a Mac**: macOS lets the GPU use only about two thirds of the RAM. Context & memory → GPU memory limit raises it (asks for your password), optionally for good; the README has the Terminal command too.
- The "Use all layers" tip counts the vision projector and leaves a safety margin, so it no longer suggests settings that run out of GPU memory.
- Clearer steps to open the Mac app the first time on macOS 15.

## What's new in 0.2.0

- Ready-to-run downloads for Windows, macOS and Linux (.deb and AppImage).
- Llama Launcher checks for its own updates and installs them from 🧰 Tools.
- Installed copies keep settings in the usual place for each OS (Linux `~/.config/llama-launcher` and `~/.local/share/llama-launcher`, Windows `%APPDATA%` / `%LOCALAPPDATA%`, macOS `~/Library/Application Support`). A copy run from source still uses its own folder.
- One-click llama.cpp install with the right build for your graphics card, and the OpenCode app or terminal version.
