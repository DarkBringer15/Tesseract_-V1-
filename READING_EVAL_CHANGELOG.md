# Reading-Order Evaluation Changelog (`eval_tesseract_reading_v3.py`)

This document logs the fixes and methodological improvements applied to `eval_tesseract_reading_v3.py` after auditing the mini benchmark run (`mini_run_result.txt`, `out_all/mini_psm{3,4,6}.csv`), the grouping validation report (`out_all/mini_grouping_validation.txt`), and the project midterm report (`DDA4020_Project_Midterm Report.pdf`).

---

## Summary of Changes

| # | Area | What Changed | Why |
|---|---|---|---|
| 1 | **CORD v2 Ground Truth** | Extract word boxes (`quad`) from `valid_line`, cluster into horizontal visual lines (`x_gap_frac=None`), and sort top-to-bottom / left-to-right. Fallback ungrouped path also sorts by `(yc, x0)`. | Previously, `load_gt_blocks` iterated `valid_line` in raw JSON semantic-field order and never sorted or merged same-row fields (`menu.nm` + `menu.price`). This left CORD effectively in annotation order (`BaseCER ≈ 70.5%`, `receipt_00000` had `clean_kendall_tau = -0.0714` despite `72.7%` coverage). |
| 2 | **FUNSD Grouping (`group_blocks_to_lines`)** | Switch from sequential `(yc, x0)` sweep to **y-band clustering first** (using running-mean band bounds and a `max_height_ratio=2.5` guard), then sort each band by `x0`, then split wide horizontal gaps (`x_gap_frac`). Extract **word-level boxes** (`item["words"]`) when grouping is enabled. | Previously, sorting strictly by exact `(yc, x0)` before grouping caused 1px vertical jitter to interleave columns (e.g., in `82092117.png`, `PHONE NUMBER:` jumped between `FAX NUMBER:` and `(336) 335- 7392`, and in `82200067_0069.png`, `DIVISION:` labels landed after their values). Multi-line paragraph entities also absorbed rotated vertical Bates stamps (`82092117`, 99px tall) and couldn't match Tesseract's single-line outputs. |
| 3 | **SROIE Ground Truth** | Group SROIE `.txt` boxes into visual lines (`x_gap_frac=None`) in reading order when grouping is enabled. | SROIE box files often split a single receipt row (e.g., left item + right price) into separate boxes while Tesseract outputs one line. Under 1-to-1 line matching, this capped SROIE coverage at `0.42–0.44` across all PSMs. |
| 4 | **Line Matching (`_line_similarity`)** | Added `_norm_for_match` (lowercase + normalize whitespace around `/ - : , .`) and proportional bidirectional substring scoring (`0.5 + 0.5 * len_ratio`). | Previously, matching was case-sensitive and sensitive to FUNSD punctuation spacing (e.g., `'12 /10 /98'` vs `'12/10/98'`), and raw `gt in pred` gave `1.0` even for short substrings, potentially outranking exact full-line matches. |
| 5 | **RO Survivorship Bias & NaN Consistency** | (a) Return `lcs = NaN` (not `0.0`) when `< 2` lines match. (b) Added `common_ro_deltas` (`d_ro_ed_common`, `d_kendall_tau_common`, `d_lcs_ratio_common`) computed strictly on `clean_matches ∩ pert_matches`. (c) Added `nRO` and `Δcov` columns to the summary table. | Previously, when perturbations dropped hard lines, fewer remaining matched lines appeared better ordered (e.g., `X00016469671` under `line_compression 0.05` had CER worsen by `+13.37%` and coverage drop by `-12.2%`, yet `RO-ED` improved by `-0.2083`). Also, `LCS` averaged `0.0` over all `n` rows while `RO-ED` and `τ` silently dropped empty rows without showing `nRO`, and `d_cov` was collected but never printed. |
| 6 | **Order-Insensitive Metric (`bow_f1`)** | Added Bag-of-Words F1 (`clean_bow_f1`, `pert_bow_f1`, `d_bow_f1`) to both CSV output and terminal summary (`BoWF1`, `ΔBoW`). | Directly implements the midterm report plan (p. 13) to complement order-sensitive CER/WER with an order-insensitive metric, cleanly separating recognition errors from reading-order errors. |
| 7 | **Pipeline Metadata & Validation** | (a) Added `fsim` to CSV `FIELDNAMES`. (b) Replaced hardcoded S1 `expected` perturbation grid with dynamic grid discovery from the manifest. (c) Added `--validate-dataset` (`FUNSD`, `CORD`, `SROIE`, or `ALL`) to `--validate-grouping`. | `fsim` was present in `manifest_mini.csv` and Table 5/8 of the midterm report but dropped on output. Dynamic grid discovery ensures the script works cleanly for S2 (visual), S3 (glyph), and S4–S7 (combined) manifests. |

---

## Backwards Compatibility

- All existing CLI flags (`--manifest`, `--tessdata`, `--psm`, `--oem`, `--out`, `--no-group-entities`, `--group-y-overlap`, `--group-x-gap-frac`, `--validate-grouping`, etc.) remain unchanged, so `run_psm_sweep.sh` works without modification.
- `group_entities_to_lines` is preserved as an alias to `group_blocks_to_lines`.
- Existing CSV columns (`clean_ro_ed`, `pert_ro_ed`, `d_ro_ed`, etc.) are retained alongside the new `*_common`, `*_bow_f1`, and `fsim` columns.

---

## Recommended Next Steps

1. **Re-run grouping validation** across FUNSD, CORD, and SROIE to visually confirm line ordering:
   ```bash
   python eval_tesseract_reading_v3.py \
       --manifest out_all/manifest_mini.csv \
       --tessdata /usr/share/tesseract-ocr/5/tessdata_best \
       --validate-grouping 9 \
       --validate-dataset ALL \
       --out out_all/mini_grouping_validation_v31.txt
   ```
2. **Re-run the mini PSM sweep** (`PSM 3, 4, 6`) and compare `BaseCER`, `BoWF1`, `cov`, and `ΔRO*` against the previous `mini_run_result.txt`—CORD `BaseCER` should drop substantially and SROIE `cov` should rise.
3. **Align GT across all three parsers (Tesseract, PP-OCR, GLM-OCR):** Use the exact same reading-order GT builder (e.g., exporting `gt_str` / `gt_lines` from one shared module) so the final cross-parser comparison in the report is strictly apples-to-apples.
