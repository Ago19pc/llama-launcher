#!/bin/bash
# Build the .deb for Ubuntu/Debian. It uses the system's Python and GTK/WebKit (apt installs them),
# with pywebview bundled inside, so the package is small and works on any CPU.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
VERSION=$(python3 -c "exec(open('llama_launcher/__init__.py').read()); print(__version__)")
PKG="$ROOT/build/deb/llama-launcher_${VERSION}_all"
rm -rf "$PKG"
LIB="$PKG/usr/lib/llama-launcher"
mkdir -p "$LIB" "$PKG/DEBIAN" "$PKG/usr/bin" "$PKG/usr/share/applications" \
         "$PKG/usr/share/icons/hicolor/scalable/apps" "$PKG/usr/share/doc/llama-launcher"

# the app, without caches
cp -a llama_launcher "$LIB/"
find "$LIB" -name __pycache__ -prune -exec rm -rf {} +
echo "{\"kind\": \"deb\", \"version\": \"$VERSION\"}" > "$LIB/llama_launcher/_build.json"
# pywebview and its small pure-Python helpers
python3 -m pip install -q --no-compile --no-deps --target "$LIB/vendor" \
    pywebview==6.2.1 proxy_tools==0.1.0 bottle==0.13.4 typing_extensions==4.15.0 sounddevice==0.5.6
rm -rf "$LIB"/vendor/*.dist-info/RECORD "$LIB/vendor/bin"

cat > "$PKG/usr/bin/llama-launcher" <<'RUN'
#!/usr/bin/python3
import sys
sys.path.insert(0, "/usr/lib/llama-launcher/vendor")
sys.path.insert(0, "/usr/lib/llama-launcher")
from llama_launcher.app import main
main()
RUN
chmod 755 "$PKG/usr/bin/llama-launcher"
cp packaging/llama-launcher.desktop "$PKG/usr/share/applications/llama-launcher.desktop"
cp llama_launcher/icon.svg "$PKG/usr/share/icons/hicolor/scalable/apps/llama-launcher.svg"
cp LICENSE "$PKG/usr/share/doc/llama-launcher/copyright"

SIZE=$(du -sk "$PKG/usr" | cut -f1)
cat > "$PKG/DEBIAN/control" <<CTRL
Package: llama-launcher
Version: $VERSION
Architecture: all
Maintainer: Ago19pc <https://github.com/Ago19pc/llama-launcher>
Installed-Size: $SIZE
Depends: python3 (>= 3.10), python3-gi, gir1.2-gtk-3.0, gir1.2-webkit2-4.1 | gir1.2-webkit2-4.0
Recommends: python3-psutil, python3-cffi, libportaudio2
Section: devel
Priority: optional
Homepage: https://github.com/Ago19pc/llama-launcher
Description: Friendly desktop launcher for llama.cpp's llama-server
 Pick a model, choose settings, press Start. Installs llama.cpp and OpenCode,
 downloads models from Hugging Face, chats, and shows live speed and memory.
CTRL
cat > "$PKG/DEBIAN/postinst" <<'POST'
#!/bin/sh
set -e
command -v update-desktop-database >/dev/null && update-desktop-database -q /usr/share/applications || true
command -v gtk-update-icon-cache >/dev/null && gtk-update-icon-cache -q /usr/share/icons/hicolor || true
POST
chmod 755 "$PKG/DEBIAN/postinst"
mkdir -p dist/release
dpkg-deb --root-owner-group -Zxz --build "$PKG" "dist/release/llama-launcher_${VERSION}_all.deb"
echo "Built dist/release/llama-launcher_${VERSION}_all.deb"
