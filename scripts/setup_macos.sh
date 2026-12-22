#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BACKEND_DIR="$ROOT_DIR/backend"
FRONTEND_DIR="$ROOT_DIR/frontend"
PYTHON_BIN="${PYTHON_BIN:-python3.11}"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  PYTHON_BIN="python3"
fi

echo "==> Checking system prerequisites (macOS arm64)..."
command -v "$PYTHON_BIN" >/dev/null 2>&1 || { echo "Python 3.11+ required"; exit 1; }
command -v node >/dev/null 2>&1 || { echo "Node.js 22+ required"; exit 1; }
command -v cargo >/dev/null 2>&1 || { echo "Rust/Cargo required (https://rustup.rs)"; exit 1; }

if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
  if command -v brew >/dev/null 2>&1; then
    echo "==> Installing ffmpeg via Homebrew..."
    brew install ffmpeg
  else
    echo "ffmpeg and ffprobe not found. Install via Homebrew or place static arm64 binaries in frontend/src-tauri/resources/bin/"
  fi
fi

echo "==> Creating Python virtual environment in backend/.venv..."
"$PYTHON_BIN" -m venv "$BACKEND_DIR/.venv"
source "$BACKEND_DIR/.venv/bin/activate"
python -m pip install --no-cache-dir --upgrade pip wheel setuptools

echo "==> Installing Python dependencies..."
pip install --no-cache-dir -r "$BACKEND_DIR/requirements.txt"

echo "==> Installing resemble-enhance without deepspeed (macOS arm64 safe)..."
pip install --no-cache-dir --no-deps resemble-enhance==0.0.1

echo "==> Installing PyInstaller..."
pip install --no-cache-dir pyinstaller

if [[ ! -d "$BACKEND_DIR/vendor/bandit_v2" ]]; then
  echo "==> Cloning kwatcharasupat/bandit-v2 into backend/vendor/bandit_v2..."
  mkdir -p "$BACKEND_DIR/vendor"
  git clone --depth 1 https://github.com/kwatcharasupat/bandit-v2.git "$BACKEND_DIR/vendor/bandit_v2"
fi
if [[ ! -d "$BACKEND_DIR/vendor/deformer" ]]; then
  echo "==> Cloning facebookresearch/DeFormer into backend/vendor/deformer..."
  mkdir -p "$BACKEND_DIR/vendor"
  git clone --depth 1 https://github.com/facebookresearch/DeFormer.git "$BACKEND_DIR/vendor/deformer"
fi

echo "==> Setting up isolated TTS Studio virtual environment in backend/.venv-tts (mlx-audio)..."
if [[ ! -x "$BACKEND_DIR/.venv-tts/bin/python" ]]; then
  "$PYTHON_BIN" -m venv "$BACKEND_DIR/.venv-tts"
fi
"$BACKEND_DIR/.venv-tts/bin/python" -m pip install --no-cache-dir --upgrade pip wheel setuptools
"$BACKEND_DIR/.venv-tts/bin/python" -m pip install --no-cache-dir mlx-audio "mlx-audio-separator[convert]" soundfile

echo "==> Installing Frontend dependencies..."
cd "$FRONTEND_DIR"
npm install

if [[ -f "$FRONTEND_DIR/src-tauri/icons/app-icon.png" && ! -f "$FRONTEND_DIR/src-tauri/icons/icon.icns" ]]; then
  echo "==> Generating Tauri app icons..."
  "$FRONTEND_DIR/node_modules/.bin/tauri" icon src-tauri/icons/app-icon.png
fi

echo "==> Setup complete."
