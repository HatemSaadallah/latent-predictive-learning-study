#!/usr/bin/env bash
# Regenerate every figure crop and digitized reading in this evidence folder from the stored PDF.
# Run from the project root: bash research/papers/halvagal-zenke-2023-sources/tools/rebuild_evidence.sh
# Needs poppler-utils (pdftoppm) and the project's uv environment (numpy, pillow).
set -euo pipefail

src=research/papers/halvagal-zenke-2023-sources
pdf=$src/pdf/nature-neuroscience-2023.pdf
fig=$src/figures
out=$src/digitized
digitize="uv run python $src/tools/digitize_panel.py"

sha256sum --check --quiet "$src/MANIFEST.sha256" --ignore-missing

# Full pages for context (bar charts and gray ablation curves are read visually from these).
for page in 3 4 24 25; do
    pdftoppm -r 150 -png -f "$page" -l "$page" "$pdf" "$fig/page"
done

# Crops: pdftoppm -x/-y/-W/-H are in 600 dpi pixels of the given page.
pdftoppm -r 600 -png -f 3 -l 3 -x 1500 -y 450 -W 4500 -H 1050 "$pdf" "$fig/fig2bc-600dpi"
pdftoppm -r 600 -png -f 4 -l 4 -x 3050 -y 420 -W 1450 -H 1000 "$pdf" "$fig/fig3c-600dpi"
pdftoppm -r 600 -png -f 4 -l 4 -x 3050 -y 1440 -W 1450 -H 1000 "$pdf" "$fig/fig3e-600dpi"
pdftoppm -r 600 -png -f 24 -l 24 -x 1320 -y 540 -W 3400 -H 720 "$pdf" "$fig/edfig8ab-600dpi"
pdftoppm -r 600 -png -f 25 -l 25 -x 2450 -y 450 -W 1325 -H 1080 "$pdf" "$fig/edfig9b-600dpi"
pdftoppm -r 600 -png -f 25 -l 25 -x 2450 -y 1570 -W 1325 -H 1080 "$pdf" "$fig/edfig9d-600dpi"

log_sigma=(--x-ticks 0.01 0.1 1 10 100 --y-ticks 0 0.5 1.0 --x-log --grid logspace:-2:2:50)
layers=(--x-ticks 1 2 3 4 5 6 7 8 --grid linspace:1:8:8)

$digitize "$fig/fig2bc-600dpi-03.png" --x-range 420 1440 "${log_sigma[@]}" >"$out/fig2b-lpl.json"
$digitize "$fig/fig2bc-600dpi-03.png" --x-range 420 1440 "${log_sigma[@]}" \
    --colour gray --ignore-above 0.95 >"$out/fig2b-predoff-gray.json"
$digitize "$fig/fig2bc-600dpi-03.png" --x-range 1500 2500 --x-ticks 0 5000 10000 \
    --y-ticks 0 2.0 --grid linspace:0:10000:101 >"$out/fig2c-lpl.json"
$digitize "$fig/edfig8ab-600dpi-24.png" --x-range 0 1250 "${log_sigma[@]}" >"$out/edfig8a-lpl.json"
$digitize "$fig/edfig8ab-600dpi-24.png" --x-range 0 1250 "${log_sigma[@]}" \
    --colour gray >"$out/edfig8a-predoff-gray.json"
$digitize "$fig/edfig8ab-600dpi-24.png" --x-range 1250 2550 --x-ticks 0 0.5 1.0 \
    --y-ticks 0 0.5 1.0 --grid linspace:0:1:50 --ignore-above 0.9 >"$out/edfig8b-lpl.json"
$digitize "$fig/edfig9b-600dpi-25.png" --x-range 0 1325 "${layers[@]}" \
    --y-ticks 0 0.2 0.4 0.6 >"$out/edfig9b-lpl.json"
$digitize "$fig/edfig9d-600dpi-25.png" --x-range 0 1325 "${layers[@]}" \
    --y-ticks 0 1 2 3 >"$out/edfig9d-lpl.json"
$digitize "$fig/fig3c-600dpi-04.png" --x-range 100 1450 "${layers[@]}" \
    --y-ticks 0 0.2 0.4 0.6 >"$out/fig3c-lpl.json"
$digitize "$fig/fig3e-600dpi-04.png" --x-range 100 1450 "${layers[@]}" \
    --y-ticks 0 1 2 3 4 >"$out/fig3e-lpl.json"
echo "rebuilt $(ls "$out" | wc -l) readings in $out"
