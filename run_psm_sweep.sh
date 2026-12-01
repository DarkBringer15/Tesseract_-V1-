#!/usr/bin/env bash
# PSM sweep for one dataset. Usage:
#   ./run_psm_sweep.sh out_all/manifest.csv out_all
set -euo pipefail

MANIFEST="${1:?manifest required}"
OUTDIR="${2:?outdir required}"
TESSDATA="${TESSDATA:-/usr/share/tesseract-ocr/5/tessdata_best}"

mkdir -p "$OUTDIR"
for PSM in 3 4 6; do
    echo "=============================================="
    echo "PSM $PSM"
    echo "=============================================="
    python eval_tesseract_reading_v3.py \
        --manifest "$MANIFEST" \
        --tessdata "$TESSDATA" \
        --psm "$PSM" --oem 1 \
        --out "$OUTDIR/reading_psm${PSM}.csv" \
        --progress-every 100 --flush-every 50
done

# Also run entity-ablation for PSM 3 (entity vs line comparison for paper)
echo "=============================================="
echo "PSM 3 | --no-group-entities (ablation)"
echo "=============================================="
python eval_tesseract_reading_v3.py \
    --manifest "$MANIFEST" \
    --tessdata "$TESSDATA" \
    --psm 3 --oem 1 --no-group-entities \
    --out "$OUTDIR/reading_psm3_nogroup.csv" \
    --progress-every 100 --flush-every 50