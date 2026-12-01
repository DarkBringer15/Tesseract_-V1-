# Handoff: Tesseract Reading-Order Evaluation (`v3.1`)

Hey Nick,

We audited the mini-run results (`mini_run_result.txt`, `out_all/mini_psm{3,4,6}.csv`) and `out_all/mini_grouping_validation.txt`, found a few ground-truth ordering/grouping bugs in `eval_tesseract_reading_v3.py`, and updated the script. Since the dataset images (`data/`) and perturbed outputs (`out_cord/`, `out_funsd/`, `out_sroie/`) live on your machine (`/home/Nick15/Documents/College/DDA4220/pilotProject_1`), could you pull these changes and run the verification on the mini manifest before we launch the full sweep?

---

## 1. What Changed (TL;DR)

Full details are in `READING_EVAL_CHANGELOG.md`. The key fixes in `eval_tesseract_reading_v3.py` are:

1. **CORD v2 sorted into visual reading order:** `valid_line` word `quad` boxes are now extracted, merged across same-row semantic fields (`x_gap_frac=None`), and sorted top-to-bottom / left-to-right. *(Previously `valid_line` stayed in raw JSON annotation order, which kept CORD `BaseCER ≈ 70.5%` and gave negative `clean_kendall_tau`.)*
2. **FUNSD word-level y-band grouping:** Grouping now uses `item["words"]` and clusters into horizontal y-bands **before** sorting left-to-right by `x0`, with a `max_height_ratio=2.5` guard. *(Fixes 1px `yc` column interleaving like `FAX NUMBER:` / `PHONE NUMBER:`, splits multi-line paragraphs into visual lines, and stops vertical Bates stamps from merging into text lines.)*
3. **SROIE visual-line merging:** Same-row SROIE boxes are grouped into full receipt lines (`x_gap_frac=None`) to match Tesseract's line-by-line output. *(Previously split item/price boxes capped 1-to-1 coverage at `0.42–0.44`.)*
4. **Normalized line matching & survivorship-bias-free RO deltas:**
   - Case- and punctuation-spacing-normalized matching in `_line_similarity`.
   - `lcs` now returns `NaN` (instead of `0.0`) when `< 2` lines match.
   - Added `d_ro_ed_common`, `d_kendall_tau_common`, and `d_lcs_ratio_common` (`ΔRO*`, `Δτ*`, `ΔLCS*` in the summary table) computed strictly on `clean_matches ∩ pert_matches`, plus `nRO` and `Δcov`.
5. **Order-insensitive metric + metadata:** Added Bag-of-Words F1 (`BoWF1` / `ΔBoW`), `fsim` passthrough to CSV, and dynamic perturbation-grid completeness checking (works for S1–S7).

---

## 2. Step-by-Step Verification on Your Machine

From your project root (`~/Documents/College/DDA4220/pilotProject_1`):

### Step 1: Validate GT grouping across all 3 datasets
```bash
python eval_tesseract_reading_v3.py \
  --manifest out_all/manifest_mini.csv \
  --tessdata /usr/share/tesseract-ocr/5/tessdata_best \
  --validate-grouping 9 \
  --validate-dataset ALL \
  --out out_all/mini_grouping_validation_v31.txt
```
Quickly check `out_all/mini_grouping_validation_v31.txt` to confirm:
- **FUNSD:** Columns are no longer interleaved (`FAX NUMBER:` pairs with `(336) 335- 7392`), multi-line blocks are split by visual line, and vertical IDs (`82092117`) stay separate.
- **CORD & SROIE:** Items and prices on the same row are merged left-to-right and ordered top-to-bottom.

### Step 2: Re-run the mini PSM sweep (`PSM 3, 4, 6`)
```bash
for PSM in 3 4 6; do
  echo "=== PSM $PSM ==="
  python eval_tesseract_reading_v3.py \
    --manifest out_all/manifest_mini.csv \
    --tessdata /usr/share/tesseract-ocr/5/tessdata_best \
    --psm $PSM --oem 1 \
    --out out_all/mini_psm${PSM}_v31.csv \
    --progress-every 10 --flush-every 10
done
```

### What to look for in the mini output
- **CORD `BaseCER`** should drop sharply from ~70.5%, and `clean_kendall_tau` on `receipt_00000` should no longer be negative just from annotation ordering.
- **SROIE `cov`** should rise above `0.50` now that same-row boxes are merged.
- **`ΔRO*` / `Δτ*`** should no longer look artificially improved when a perturbation drops hard lines.
- **`BoWF1`** lets us compare pure token recognition vs. order-sensitive `CER`/`WER`.

---

## 3. Full Run (Once Mini Looks Good)

All existing CLI flags are unchanged, so `run_psm_sweep.sh` works as-is:
```bash
chmod +x run_psm_sweep.sh
./run_psm_sweep.sh out_all/manifest.csv out_all
```

*(Note for the final report: let's also make sure PP-OCR and GLM-OCR are scored against the exact same reading-order GT strings/lines so the cross-parser table is apples-to-apples.)*

Send back the terminal summary from Step 2 (and `out_all/mini_grouping_validation_v31.txt` if anything looks off) so we can double-check before running the full 497-image sweep!
