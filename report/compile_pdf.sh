#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="$SCRIPT_DIR/build"
MAIN_TEX="main.tex"
OUTPUT_PDF="main.pdf"

if ! command -v latexmk >/dev/null 2>&1; then
    printf 'Error: latexmk is not installed or not on PATH.\n' >&2
    exit 1
fi

cd "$SCRIPT_DIR"

mkdir -p "$BUILD_DIR"

latexmk \
    -pdf \
    -interaction=nonstopmode \
    -halt-on-error \
    -outdir="$BUILD_DIR" \
    "$MAIN_TEX"

cp "$BUILD_DIR/$OUTPUT_PDF" "$SCRIPT_DIR/$OUTPUT_PDF"
rm -rf "$BUILD_DIR"

printf 'Wrote %s\n' "$SCRIPT_DIR/$OUTPUT_PDF"
