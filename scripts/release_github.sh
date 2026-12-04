#!/usr/bin/env bash
set -euo pipefail

TAG="${1:-v0.1.0}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FRONTEND_DIR="$ROOT_DIR/frontend"

DMG_PATH="$(find "$FRONTEND_DIR/src-tauri/target" -name "*.dmg" -type f 2>/dev/null | head -n 1 || true)"
if [[ -z "$DMG_PATH" ]]; then
  echo "==> No .dmg found, running build_macos.sh..."
  "$ROOT_DIR/scripts/build_macos.sh"
  DMG_PATH="$(find "$FRONTEND_DIR/src-tauri/target" -name "*.dmg" -type f 2>/dev/null | head -n 1 || true)"
fi

if [[ -z "$DMG_PATH" || ! -f "$DMG_PATH" ]]; then
  echo "Error: .dmg artifact not found after build." >&2
  exit 1
fi

SHA_PATH="${DMG_PATH}.sha256"
shasum -a 256 "$DMG_PATH" > "$SHA_PATH"
echo "==> Generated checksum: $SHA_PATH"

cd "$ROOT_DIR"
if ! git rev-parse "$TAG" >/dev/null 2>&1; then
  git tag -a "$TAG" -m "Release $TAG"
fi
git push origin "$TAG" || true

if gh release view "$TAG" >/dev/null 2>&1; then
  echo "==> Updating existing GitHub release $TAG..."
  gh release upload "$TAG" "$DMG_PATH" "$SHA_PATH" --clobber
  gh release edit "$TAG" --draft=false --title "VoxForge Studio $TAG"
else
  echo "==> Creating GitHub release $TAG..."
  gh release create "$TAG" "$DMG_PATH" "$SHA_PATH" \
    --title "VoxForge Studio $TAG" \
    --notes "Standalone macOS Apple Silicon build ($TAG). Se macOS segnala app non firmata: \`xattr -cr /Applications/VoxForge\\ Studio.app\`."
fi

echo "==> Release $TAG published."
