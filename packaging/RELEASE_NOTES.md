## Download

| Your computer | File | How to start it |
|---|---|---|
| **Windows 10/11** | `LlamaLauncher-…-windows-x64.exe` | Double-click. Windows may say "Windows protected your PC": click **More info → Run anyway** (the app isn't signed with a paid certificate). |
| **Mac (Apple Silicon)** | `LlamaLauncher-…-macos-arm64.zip` | Unzip, move **Llama Launcher** to Applications. The first time macOS blocks it (the app isn't notarized by Apple): **System Settings → Privacy & Security → Open Anyway** (on macOS 14 and older, right-click → Open also works). |
| **Ubuntu / Debian** | `llama-launcher_…_all.deb` | Double-click to install, or `sudo apt install ./llama-launcher_…_all.deb`. It appears in the app grid. |
| **Any other Linux** | `LlamaLauncher-…-x86_64.AppImage` | Make it executable (right-click → Properties → "Executable as program", or `chmod +x`), then double-click. |

No Python needed. Then open **🧰 Tools** in the app to download llama.cpp and OpenCode. From now on the app tells you (red dot on 🧰) when a new version is out and can update itself.

`SHA256SUMS.txt` has the checksums of every file.

## What's new in 0.2.0

- Ready-to-run downloads for Windows, macOS and Linux (.deb and AppImage).
- Llama Launcher checks for its own updates and installs them from 🧰 Tools.
- Installed copies keep settings in the usual place for each OS (Linux `~/.config/llama-launcher` and `~/.local/share/llama-launcher`, Windows `%APPDATA%` / `%LOCALAPPDATA%`, macOS `~/Library/Application Support`). A copy run from source still uses its own folder.
- One-click llama.cpp install with the right build for your graphics card, and the OpenCode app or terminal version.
