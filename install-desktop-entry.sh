#!/bin/sh
# Linux: add Llama Launcher to your applications menu (GNOME, KDE, ...).
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
APPS="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
mkdir -p "$APPS"
cat > "$APPS/llama-launcher.desktop" <<DESKTOP
[Desktop Entry]
Type=Application
Name=Llama Launcher
Comment=Launch local models with llama.cpp
Exec="$DIR/llama-launcher"
Icon=$DIR/llama_launcher/icon.svg
Terminal=false
Categories=Development;
Keywords=llama;llm;ai;gguf;
DESKTOP
update-desktop-database "$APPS" 2>/dev/null || true
echo "Installed: $APPS/llama-launcher.desktop"
