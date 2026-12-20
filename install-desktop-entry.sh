#!/bin/sh
# Linux: add Llama GUI to your applications menu (GNOME, KDE, ...).
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
APPS="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
mkdir -p "$APPS"
cat > "$APPS/llama-gui.desktop" <<DESKTOP
[Desktop Entry]
Type=Application
Name=Llama GUI
Comment=Launch local models with llama.cpp
Exec="$DIR/llama-gui"
Icon=$DIR/llama_gui/icon.svg
Terminal=false
Categories=Development;
Keywords=llama;llm;ai;gguf;
DESKTOP
update-desktop-database "$APPS" 2>/dev/null || true
echo "Installed: $APPS/llama-gui.desktop"
