#!/usr/bin/env bash
# Clone or update IndicIFEval at the pinned Indic-IFEval-1.5 commit with verification mode patch applied.
set -euo pipefail

PINNED_COMMIT="c8afd8ee6d8f260628554d5d5b5284a2a9ab83e8"
TARGET_DIR="IndicIFEval"
PATCH_FILE="scripts/patches/indicifeval_verification_mode.patch"

if [ -d "$TARGET_DIR" ]; then
    CURRENT_COMMIT="$(git -C "$TARGET_DIR" rev-parse HEAD)"
    if [ "$CURRENT_COMMIT" != "$PINNED_COMMIT" ]; then
        echo "[$TARGET_DIR] Updating from $CURRENT_COMMIT to Indic-IFEval-1.5 ($PINNED_COMMIT)..."
        git -C "$TARGET_DIR" checkout -- .
        git -C "$TARGET_DIR" fetch --depth 1 origin "$PINNED_COMMIT"
        git -C "$TARGET_DIR" checkout "$PINNED_COMMIT"
        git -C "$TARGET_DIR" apply "$(pwd)/$PATCH_FILE"
        echo "IndicIFEval updated and patched at commit $PINNED_COMMIT"
    else
        echo "[$TARGET_DIR] Already at pinned Indic-IFEval-1.5 commit $PINNED_COMMIT"
    fi
else
    echo "Cloning ai4bharat/IndicIFEval..."
    git clone --depth 1 https://github.com/ai4bharat/IndicIFEval "$TARGET_DIR"
    git -C "$TARGET_DIR" fetch --depth 1 origin "$PINNED_COMMIT"
    git -C "$TARGET_DIR" checkout "$PINNED_COMMIT"
    echo "Applying verification mode patch..."
    git -C "$TARGET_DIR" apply "$(pwd)/$PATCH_FILE"
    echo "IndicIFEval successfully configured at commit $PINNED_COMMIT"
fi
