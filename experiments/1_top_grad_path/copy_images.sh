#!/bin/bash
set -euo pipefail

SRC="$(dirname "$0")/results"
DST="$(dirname "$0")/../../report/images"

cp "$SRC/training.png"             "$DST/exp1_training.png"
cp "$SRC/zero_one_training.png"    "$DST/exp1_zero_one_training.png"
cp "$SRC/plus_half_training.png"   "$DST/exp1_plus_half_training.png"
cp "$SRC/minus_half_training.png"  "$DST/exp1_minus_half_training.png"
cp "$SRC/centered_training.png"    "$DST/exp1_centered_training.png"

echo "Copied 5 images from $SRC to $DST"
