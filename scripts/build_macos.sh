#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BACKEND_DIR="$ROOT_DIR/backend"
FRONTEND_DIR="$ROOT_DIR/frontend"
RES_DIR="$FRONTEND_DIR/src-tauri/resources"
BACKEND_RES="$RES_DIR/backend"
BIN_RES="$RES_DIR/bin"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "Error: build_macos.sh must run on macOS." >&2
  exit 1
fi

VENV_PY="$BACKEND_DIR/.venv/bin/python"
if [[ ! -x "$VENV_PY" ]]; then
  echo "Missing backend/.venv. Run ./scripts/setup_macos.sh first." >&2
  exit 1
fi

PYINSTALLER_WORK="${VOXFORGE_PYINSTALLER_WORK:-/tmp/voxforge-pyinstaller-build}"

echo "==> Cleaning previous bundle resources..."
rm -rf "$BACKEND_RES" "$BIN_RES" "$PYINSTALLER_WORK"
mkdir -p "$BACKEND_RES" "$BIN_RES" "$PYINSTALLER_WORK"

echo "==> Building standalone PyInstaller --onedir backend..."
cd "$BACKEND_DIR"
PYINSTALLER_EXTRA=()
if [[ -d "$BACKEND_DIR/vendor/bandit_v2" ]]; then
  PYINSTALLER_EXTRA+=(--add-data "$BACKEND_DIR/vendor/bandit_v2:vendor/bandit_v2")
fi
if [[ -d "$BACKEND_DIR/vendor/deformer" ]]; then
  PYINSTALLER_EXTRA+=(--add-data "$BACKEND_DIR/vendor/deformer:vendor/deformer")
fi

"$BACKEND_DIR/.venv/bin/pyinstaller" \
  --noconfirm \
  --clean \
  --onedir \
  --name voxforge-backend \
  --distpath "$BACKEND_RES" \
  --workpath "$PYINSTALLER_WORK/work" \
  --specpath "$PYINSTALLER_WORK/spec" \
  --collect-all clearvoice \
  --collect-all faster_whisper \
  --collect-all ctranslate2 \
  --collect-all resemble_enhance \
  --collect-all silero_vad \
  --hidden-import uvicorn.logging \
  --hidden-import uvicorn.loops.auto \
  --hidden-import uvicorn.protocols.http.auto \
  --hidden-import uvicorn.lifespan.on \
  --add-data "$BACKEND_DIR/tts/worker.py:tts" \
  ${PYINSTALLER_EXTRA[@]+"${PYINSTALLER_EXTRA[@]}"} \
  "$BACKEND_DIR/entry.py"

# Flatten --onedir output so binary lives at resources/backend/voxforge-backend
if [[ -d "$BACKEND_RES/voxforge-backend" ]]; then
  TMP_DIR="$RES_DIR/backend_tmp"
  mv "$BACKEND_RES/voxforge-backend" "$TMP_DIR"
  rm -rf "$BACKEND_RES"
  mv "$TMP_DIR" "$BACKEND_RES"
fi
chmod 755 "$BACKEND_RES/voxforge-backend"

# Fix macOS OpenSSL dylib mismatch where another wheel overrides Python's libcrypto.3/libssl.3
echo "==> Ensuring matching OpenSSL dylibs for _ssl..."
SSL_SO="$("$VENV_PY" -c "import _ssl; print(_ssl.__file__)")"
for lib in libssl.3.dylib libcrypto.3.dylib; do
  REAL_LIB="$(otool -L "$SSL_SO" | awk -v l="$lib" '$1 ~ l {print $1; exit}')"
  if [[ -n "$REAL_LIB" && -f "$REAL_LIB" && -d "$BACKEND_RES/_internal" ]]; then
    cp -fL "$REAL_LIB" "$BACKEND_RES/_internal/$lib"
    chmod 755 "$BACKEND_RES/_internal/$lib"
  fi
done

echo "==> Bundling ffmpeg and ffprobe..."
FFMPEG_BIN="${FFMPEG_STATIC_PATH:-$(command -v ffmpeg || true)}"
FFPROBE_BIN="${FFPROBE_STATIC_PATH:-$(command -v ffprobe || true)}"
if [[ -z "$FFMPEG_BIN" || -z "$FFPROBE_BIN" ]]; then
  echo "Error: ffmpeg/ffprobe not found. Set FFMPEG_STATIC_PATH & FFPROBE_STATIC_PATH or install via brew." >&2
  exit 1
fi
cp -L "$FFMPEG_BIN" "$BIN_RES/ffmpeg"
cp -L "$FFPROBE_BIN" "$BIN_RES/ffprobe"
chmod 755 "$BIN_RES/ffmpeg" "$BIN_RES/ffprobe"

echo "==> Building Tauri macOS .app and .dmg..."
cd "$FRONTEND_DIR"
TAURI_BIN="$FRONTEND_DIR/node_modules/.bin/tauri"
if [[ ! -x "$TAURI_BIN" ]]; then
  echo "==> Installing missing Frontend/Tauri CLI dependencies..."
  npm install
fi
if [[ -f "$FRONTEND_DIR/src-tauri/icons/app-icon.png" && ! -f "$FRONTEND_DIR/src-tauri/icons/icon.icns" ]]; then
  "$TAURI_BIN" icon src-tauri/icons/app-icon.png
fi
"$TAURI_BIN" build --target aarch64-apple-darwin || "$TAURI_BIN" build

echo "==> Cleaning intermediate PyInstaller work directories..."
rm -rf "$PYINSTALLER_WORK"

if [[ "${1:-}" == "--clean-deps" ]]; then
  DMG_OUT="$(find "$FRONTEND_DIR/src-tauri/target" -name "*.dmg" -type f 2>/dev/null | head -n 1 || true)"
  if [[ -n "$DMG_OUT" && -f "$DMG_OUT" ]]; then
    cp -f "$DMG_OUT" "$ROOT_DIR/"
    echo "==> Copied DMG to $ROOT_DIR/$(basename "$DMG_OUT")"
  fi
  echo "==> Removing compilation dependencies and caches..."
  rm -rf \
    "$BACKEND_DIR/.venv" \
    "$BACKEND_DIR/__pycache__" \
    "$BACKEND_DIR/stages/__pycache__" \
    "$FRONTEND_DIR/node_modules" \
    "$FRONTEND_DIR/dist" \
    "$FRONTEND_DIR/src-tauri/target" \
    "$BACKEND_RES" \
    "$BIN_RES"
  find "$FRONTEND_DIR/src-tauri/icons" -type f ! -name "app-icon.png" -delete 2>/dev/null || true
else
  echo "==> Build artifacts:"
  find "$FRONTEND_DIR/src-tauri/target" -maxdepth 4 \( -name "*.dmg" -o -name "*.app" \) 2>/dev/null || true
fi
