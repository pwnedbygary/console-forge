#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
UV="${UV:-/home/garyb/Mounts/Hot Stick/.mcp-scratch/bin/uv}"
if [ ! -x "$UV" ]; then UV="$(command -v uv)"; fi
PY_SRC="${PY_SRC:-/home/garyb/Mounts/Hot Stick/.mcp-scratch/3d-pipeline/uv-python/cpython-3.11.18-linux-x86_64-gnu}"
APPIMAGETOOL="${APPIMAGETOOL:-/home/garyb/Mounts/Hot Stick/.mcp-scratch/bin/appimagetool-x86_64.AppImage}"
if [ -z "${UV_CACHE_DIR:-}" ]; then
  if [ -d "/home/garyb/Mounts/Hot Stick/.mcp-scratch/3d-pipeline" ]; then
    UV_CACHE_DIR="/home/garyb/Mounts/Hot Stick/.mcp-scratch/3d-pipeline/uv-cache"
  else
    UV_CACHE_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/uv"
  fi
fi
export UV_CACHE_DIR

APPDIR="$ROOT/build/AppDir"
rm -rf "$APPDIR"
mkdir -p "$APPDIR/usr/bin" "$APPDIR/usr/lib/console-forge" "$ROOT/dist"

# Bundle console_forge package (excluding __pycache__)
rsync -a --exclude='__pycache__' --exclude='*.pyc' "$ROOT/console_forge/" "$APPDIR/usr/lib/console-forge/console_forge/"

# Bundle uv binary for upgradable external tool/venv management
cp "$UV" "$APPDIR/usr/bin/uv"
chmod +x "$APPDIR/usr/bin/uv"

# Bundle relocatable CPython 3.11 + PySide6-Essentials (no external symlinks)
cp -a "$PY_SRC" "$APPDIR/usr/venv"
"$UV" pip install --break-system-packages --python "$APPDIR/usr/venv/bin/python" PySide6-Essentials

# Copy AppImage metadata
cp "$ROOT/packaging/AppRun" "$APPDIR/AppRun"
cp "$ROOT/packaging/ConsoleForge.desktop" "$APPDIR/ConsoleForge.desktop"
cp "$ROOT/packaging/console-forge.svg" "$APPDIR/console-forge.svg"
# appimagetool wants a real 256x256 PNG icon named .DirIcon in the AppImage root
cp "$ROOT/packaging/console-forge.png" "$APPDIR/console-forge.png"
ln -sf console-forge.png "$APPDIR/.DirIcon"
chmod +x "$APPDIR/AppRun"

ARCH=x86_64 "$APPIMAGETOOL" --appimage-extract-and-run "$APPDIR" "$ROOT/dist/ConsoleForge-x86_64.AppImage"
chmod +x "$ROOT/dist/ConsoleForge-x86_64.AppImage"
ls -lh "$ROOT/dist/ConsoleForge-x86_64.AppImage"
"$ROOT/dist/ConsoleForge-x86_64.AppImage" --appimage-extract-and-run --help
