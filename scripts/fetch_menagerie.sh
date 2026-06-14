#!/usr/bin/env bash
# Pull a pinned snapshot of mujoco_menagerie into models/menagerie.
# We only need a few robots; menagerie is large and not worth vendoring in full.
set -euo pipefail

# Pin to a known-good commit so future runs don't drift.
MENAGERIE_REF="${MENAGERIE_REF:-main}"
DEST="${DEST:-$(cd "$(dirname "$0")/.." && pwd)/models/menagerie}"

if [ -d "$DEST/.git" ]; then
    echo "Updating existing menagerie checkout at $DEST"
    git -C "$DEST" fetch --depth 1 origin "$MENAGERIE_REF"
    git -C "$DEST" checkout FETCH_HEAD
else
    echo "Cloning google-deepmind/mujoco_menagerie at $MENAGERIE_REF -> $DEST"
    git clone --depth 1 --branch "$MENAGERIE_REF" \
        https://github.com/google-deepmind/mujoco_menagerie.git "$DEST"
fi

echo
echo "Available robots (excerpt):"
ls "$DEST" | grep -E '^(franka_|universal_robots_|ufactory_)' || true

# When our scene XMLs <include> the Panda from menagerie, the included
# <compiler meshdir="assets"> resolves relative to *our* scene file, not the
# vendored one. Create a sibling 'assets' symlink so meshes are findable.
ROOT="$(dirname "$DEST")"
LINK="$ROOT/assets"
TARGET="menagerie/franka_emika_panda/assets"
if [ ! -e "$LINK" ]; then
    echo "Creating symlink: $LINK -> $TARGET"
    ln -s "$TARGET" "$LINK"
fi
