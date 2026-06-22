#!/bin/bash
set -euo pipefail

SRC="$(dirname "$0")/results"
DST="$(dirname "$0")/../../report/images"

cp "$SRC/zero_one/top_pos_by_parameter_element.png" "$DST/exp2_zero_one_toppos.png"
cp "$SRC/plus_half/top_pos_by_parameter_element.png" "$DST/exp2_plus_half_toppos.png"
cp "$SRC/minus_half/top_pos_by_parameter_element.png" "$DST/exp2_minus_half_toppos.png"
cp "$SRC/centered/top_pos_by_parameter_element.png" "$DST/exp2_centered_toppos.png"

# Main report figure uses the plus_half variant; the remaining variants are appendix figures.
cp "$SRC/plus_half/top_pos_by_parameter_element.png" "$DST/exp2_toppos.png"

echo "Copied 5 seaborn Experiment 2 images from $SRC to $DST"
