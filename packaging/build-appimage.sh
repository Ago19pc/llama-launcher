#!/bin/bash
# Build the Linux AppImage. Meant for an Ubuntu 22.04 machine or container (older glibc = runs on more distros):
#   docker run --rm -v "$PWD":/src -w /src ubuntu:22.04 packaging/build-appimage.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ "$(id -u)" = 0 ] && command -v apt-get >/dev/null; then
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -q
    # Python, plus the system libraries Qt's web engine links to (PyInstaller copies them into the bundle)
    apt-get install -y -q --no-install-recommends python3 python3-venv python3-pip libpython3-dev \
        ca-certificates curl file binutils desktop-file-utils \
        libgl1 libegl1 libopengl0 libglib2.0-0 libfontconfig1 libfreetype6 libdbus-1-3 libnss3 libnspr4 \
        libxkbcommon0 libxkbcommon-x11-0 libxcomposite1 libxdamage1 libxrandr2 libxtst6 libxi6 libxshmfence1 \
        libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-randr0 libxcb-render-util0 \
        libxcb-shape0 libxcb-xinerama0 libxcb-xkb1 libxkbfile1 libasound2 libportaudio2 libwayland-client0 \
        libwayland-cursor0 libwayland-egl1 libdrm2 libgbm1 libxrender1 libx11-xcb1
fi
VERSION=$(python3 -c "exec(open('llama_launcher/__init__.py').read()); print(__version__)")

VENV="$ROOT/build/venv-appimage"
python3 -m venv "$VENV"
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -q -r packaging/requirements-build.txt -r packaging/requirements-qt.txt
"$VENV/bin/python" packaging/build.py appimage

APPDIR="$ROOT/build/AppDir"
rm -rf "$APPDIR"
mkdir -p "$APPDIR/usr/lib" "$APPDIR/usr/share/icons/hicolor/256x256/apps"
cp -a dist/llama-launcher "$APPDIR/usr/lib/llama-launcher"
cp packaging/llama-launcher.desktop "$APPDIR/llama-launcher.desktop"
cp packaging/icon.png "$APPDIR/llama-launcher.png"
cp packaging/icon.png "$APPDIR/usr/share/icons/hicolor/256x256/apps/llama-launcher.png"
ln -sf llama-launcher.png "$APPDIR/.DirIcon"
cat > "$APPDIR/AppRun" <<'RUN'
#!/bin/sh
HERE="$(dirname "$(readlink -f "$0")")"
exec "$HERE/usr/lib/llama-launcher/llama-launcher" "$@"
RUN
chmod 755 "$APPDIR/AppRun"

TOOL="$ROOT/build/appimagetool"
if [ ! -x "$TOOL" ]; then
    curl -fsSL -o "$TOOL" https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage
    chmod 755 "$TOOL"
fi
mkdir -p dist/release
OUT="dist/release/LlamaLauncher-$VERSION-x86_64.AppImage"
ARCH=x86_64 APPIMAGE_EXTRACT_AND_RUN=1 "$TOOL" --no-appstream "$APPDIR" "$OUT"
chmod 755 "$OUT"
echo "Built $OUT"
# in a container, give the files back to the user who started it
if [ -n "${HOST_UID:-}" ]; then chown -R "$HOST_UID:${HOST_GID:-$HOST_UID}" "$ROOT/build" "$ROOT/dist"; fi
